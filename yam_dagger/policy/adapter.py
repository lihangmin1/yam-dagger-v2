"""OpenPI pi0.5 RTC input/output adapter and JAX policy runner."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import MethodType

import numpy as np
import sentencepiece

from yam_dagger.paths import OPENPI, POLICY_RUNTIME

os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
sys.path[:0] = [str(OPENPI / 'src'), str(OPENPI / 'packages/openpi-client/src')]
from openpi_client.image_tools import resize_with_pad

CAMERAS = {'cam_high': 'base_0_rgb', 'cam_left_wrist': 'left_wrist_0_rgb', 'cam_right_wrist': 'right_wrist_0_rgb'}
JOINTS = np.r_[0:6, 7:13]
DELAY, HORIZON, EXECUTE = 4, 50, 15


def restore_local_cpu_params(path):
    """Read local Orbax Zarr/OCDBT arrays synchronously for offline CPU tests."""
    import jax.numpy as jnp
    import tensorstore as ts
    from flax.traverse_util import unflatten_dict
    path = Path(path).resolve(strict=True)
    metadata = json.loads((path / '_METADATA').read_text(encoding='utf-8'))
    if metadata.get('use_zarr3', False):
        raise ValueError("Offline CPU loader expects this checkpoint's Zarr v2 format")
    flat = {}
    for entry in metadata['tree_metadata'].values():
        keys = tuple(k['key'] for k in entry['key_metadata'])
        if keys[0] != 'params' or keys[-1] != 'value' or entry['value_metadata']['skip_deserialize']:
            raise ValueError(f'Unexpected checkpoint leaf: {keys}')
        array = ts.open({'driver': 'zarr', 'kvstore': {
            'driver': 'ocdbt', 'base': {'driver': 'file', 'path': str(path) + '/'},
            'path': '.'.join(keys) + '/'}}, open=True).result().read().result()
        flat[keys[1:-1]] = jnp.asarray(array, dtype=jnp.bfloat16)
    return unflatten_dict(flat)


class RtcInputAdapter:
    def __init__(self, path, *, norm_sha256=None, prompt=''):
        path = Path(path)
        self.norm_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        if norm_sha256 is not None and self.norm_sha256 != norm_sha256:
            raise ValueError(f'Unexpected normalization statistics: {path}')
        self.prompt = prompt.strip().replace('_', ' ').replace('\n', ' ')
        self.stats = {k: {f: np.asarray(v, dtype=np.float64) for f, v in s.items()}
                      for k, s in json.loads(path.read_text(encoding='utf-8'))['norm_stats'].items()}
        self.tokenizer = sentencepiece.SentencePieceProcessor(
            model_file=str(POLICY_RUNTIME / 'paligemma_tokenizer.model'))

    def normalize(self, x, key):
        s = self.stats[key]
        return (x - s['q01']) / (s['q99'] - s['q01'] + 1e-6) * 2.0 - 1.0

    def pack(self, state, images):
        state = np.asarray(state, dtype=np.float32)
        if state.shape != (14,) or not np.isfinite(state).all() or set(images) != set(CAMERAS):
            raise ValueError('RTC expects one current 14-D state and all three RGB cameras')
        normalized = self.normalize(state, 'state')
        bins = np.digitize(normalized, bins=np.linspace(-1, 1, 257)[:-1]) - 1
        text = f'Task: {self.prompt}, State: {" ".join(map(str, bins))};\nAction: '
        tokens = self.tokenizer.encode(text, add_bos=True)
        assert len(tokens) <= 200
        resized = {}
        for source, dest in CAMERAS.items():
            rgb = np.asarray(images[source])
            if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
                raise ValueError(f'Invalid RGB: {source}')
            resized[dest] = resize_with_pad(rgb, 224, 224)
        return {'state': np.pad(normalized, (0, 18)).astype(np.float32), 'image': resized,
                'image_mask': {k: np.bool_(True) for k in resized},
                'tokenized_prompt': np.pad(np.asarray(tokens, np.int32), (0, 200 - len(tokens))),
                'tokenized_prompt_mask': np.arange(200) < len(tokens)}

    def encode_prefix(self, absolute, state):
        delta = np.asarray(absolute, np.float32).copy()
        if delta.shape != (DELAY, 14) or not np.isfinite(delta).all():
            raise ValueError('RTC prefix must contain four actual pending commands')
        delta[:, JOINTS] -= np.asarray(state, np.float32)[JOINTS]
        return np.pad(self.normalize(delta, 'actions'), ((0, 0), (0, 18))).astype(np.float32)

    def decode(self, normalized, state):
        s = self.stats['actions']
        actions = (np.asarray(normalized)[:, :14] + 1.0) / 2.0 * (s['q99'] - s['q01'] + 1e-6) + s['q01']
        actions[:, JOINTS] += np.asarray(state)[JOINTS]
        return actions.astype(np.float32)


class RtcPolicy:
    def __init__(self, checkpoint, adapter, *, seed=42, platform='gpu'):
        import jax
        import jax.numpy as jnp
        from openpi.models import model as base_model
        from openpi.models.pi0_config import Pi0Config
        from openpi.shared.nnx_utils import module_jit
        from yam_dagger.policy import sampler

        self.jax, self.base_model = jax, base_model
        if platform not in ('gpu', 'cpu'):
            raise ValueError('Expected explicit gpu or cpu platform')
        assert any(d.platform == platform for d in jax.devices()), f'{platform} required'
        jax.config.update('jax_compilation_cache_dir', str(POLICY_RUNTIME / 'jax-cache'))
        self.adapter = adapter
        self.rng = jax.random.key(seed)
        checkpoint = Path(checkpoint)
        print(f'LOADING RTC checkpoint {checkpoint}', flush=True)
        started = time.monotonic()
        params = (restore_local_cpu_params(checkpoint / 'params') if platform == 'cpu'
                  else base_model.restore_params(checkpoint / 'params', dtype=jnp.bfloat16))
        model = Pi0Config(pi05=True, action_dim=32, action_horizon=HORIZON).load(params, remove_extra_params=False)
        self.sample = module_jit(MethodType(sampler.train_rtc_sample_actions, model),
                                 static_argnames=('num_steps', 'inference_delay'))
        self.metadata = {
            'checkpoint': str(checkpoint),
            'checkpoint_step': int(checkpoint.name),
            'prompt': self.adapter.prompt,
            'policy': 'pi05_train_rtc',
            'platform': platform,
            'state_shape': [14],
            'action_shape': [HORIZON, 14],
            'quantile_normalization': True,
            'joint_delta_actions': True,
            'gripper_absolute': True,
            'adapt_to_pi': False,
            'rtc_delay': DELAY,
            'execute_per_chunk': EXECUTE,
            'control_hz': 30,
            'norm_sha256': self.adapter.norm_sha256,
            'sampler_sha256': hashlib.sha256(Path(sampler.__file__).read_bytes()).hexdigest(),
            'parameter_count': sum(int(x.size) for x in jax.tree.leaves(params)),
            'load_seconds': time.monotonic() - started,
        }
        print('RTC_LOADED', json.dumps(self.metadata), flush=True)

    def infer(self, state, images, prefix=None):
        started = time.monotonic()
        packed = self.adapter.pack(state, images)
        obs = self.base_model.Observation.from_dict(self.jax.tree.map(lambda x: np.asarray(x)[None], packed))
        self.rng, key = self.jax.random.split(self.rng)
        kwargs = {'num_steps': 10, 'inference_delay': DELAY}
        if prefix is not None:
            kwargs['prev_chunk_left_over'] = self.adapter.encode_prefix(prefix, state)
        normalized = np.asarray(self.sample(key, obs, **kwargs))[0]
        assert normalized.shape == (HORIZON, 32) and np.isfinite(normalized).all()
        actions = self.adapter.decode(normalized, state)
        prefix_error = 0.0 if prefix is None else float(np.max(np.abs(actions[:DELAY] - prefix)))
        if prefix_error > 5e-5:
            raise RuntimeError(f'RTC hard prefix not preserved: {prefix_error}')
        return {'actions': actions, 'inference_seconds': time.monotonic() - started,
                'prefix_error': prefix_error, 'packed': packed}
