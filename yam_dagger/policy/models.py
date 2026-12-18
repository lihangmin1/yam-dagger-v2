"""Checkpoint selection, normalization verification, and startup chunk safety checks."""
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from yam_dagger.hardware.trajectory import ARM, DT, limits_from_config, vector
from yam_dagger.paths import CHECKPOINTS, env_path

RTC_PORT = 8877
PLUG_PORT = 8875
PLUG_DIR = CHECKPOINTS / 'pi05_yam_plug/rtc_d4_mix345'
PLUG_DEFAULT_STEP = 49999
PLUG_NORM_RELATIVE = Path('assets/yam_plug_dec08_30hz/norm_stats.json')
PLUG_NORM_SHA256 = 'ab4a6cd4b37a6edcb31298be486d156bf81edba6f4d91a88beb08a3ee7f9f9b8'
PLUG_PROMPT = 'insert plug into socket'

TASK4 = env_path('YAM_TASK4_CHECKPOINT', CHECKPOINTS / 'pi05-task4-rtc/pi05_yam_task_0004/rtc_task4_bs16_2000/4999')
TASK4_SHA256 = '91e5fb311447b6ed155bfc5de48713a87e2e62f570a0a948c80b17607c941ee2'
MODELS = {'task4-4999': TASK4, **{f'plug-{s}': PLUG_DIR / str(s) for s in (10000, 29999, 49999)}}


def resolve_model(model, norm_stats=None):
    """Accept a registered name, an explicit Orbax step directory, or its params/ directory."""
    root = MODELS.get(str(model), Path(model).expanduser()).resolve()
    if root.name == 'params':
        root = root.parent
    if not root.name.isdecimal() or not all((root / 'params' / f).is_file() for f in ('_METADATA', 'manifest.ocdbt')):
        raise ValueError(f'Expected an OpenPI Orbax step directory with params/ (e.g. 49999): {root}')
    if norm_stats is not None:
        return root, (root / Path(norm_stats).expanduser()).resolve()
    paths = sorted((root / 'assets').rglob('norm_stats.json'))
    if len(paths) != 1:
        raise ValueError(f'Found {len(paths)} normalization files in {root}. Select one with --norm-stats')
    return root, paths[0]


def normalization_hash(root, norm, expected_sha256=None):
    raw = norm.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    expected = expected_sha256
    if expected is None:
        if root == TASK4.resolve():
            expected = TASK4_SHA256
        elif root.parent == PLUG_DIR.resolve():
            expected = PLUG_NORM_SHA256
    if expected and digest != expected:
        raise ValueError(f'Wrong normalization SHA-256 for {root}: {norm}')
    for manifest in (root / 'SHA256SUMS', root.parent / 'SHA256SUMS'):
        if not manifest.is_file() or not norm.is_relative_to(root):
            continue
        names = {str(norm.relative_to(root)), str(norm.relative_to(root.parent))}
        for line in manifest.read_text(encoding='utf-8').splitlines():
            parts = line.split(maxsplit=1)
            if len(parts) == 2 and parts[1].lstrip('*').removeprefix('./') in names and parts[0] != digest:
                raise ValueError(f'Normalization checksum mismatch in {manifest}')
    stats = json.loads(raw)['norm_stats']
    for name in ('state', 'actions'):
        for field in ('mean', 'q01', 'q99'):
            v = np.asarray(stats[name][field], dtype=float)
            if v.shape != (14,) or not np.isfinite(v).all():
                raise ValueError(f'{norm}: expected 14 finite values in {name}.{field}')
        if np.any(np.asarray(stats[name]['q01'], float) > np.asarray(stats[name]['q99'], float)):
            raise ValueError(f'{norm}: inverted quantiles in {name}')
    return digest


def read_adapter(model, norm_stats=None, prompt=None):
    from yam_dagger.policy.adapter import RtcInputAdapter
    root, norm = resolve_model(model, norm_stats)
    digest = normalization_hash(root, norm)
    if prompt is None:
        prompt = PLUG_PROMPT if root.parent == PLUG_DIR.resolve() else ''
    return root, norm, RtcInputAdapter(norm, norm_sha256=digest, prompt=prompt)


def validate_rtc_service(meta):
    """Reject a wrong endpoint or incompatible layout before opening hardware."""
    expected = dict(service='yam-pi05-rtc', ready=True, policy='pi05_train_rtc',
                    state_shape=[14], action_shape=[50, 14], rtc_delay=4, control_hz=30,
                    quantile_normalization=True, joint_delta_actions=True, gripper_absolute=True,
                    adapt_to_pi=False)
    if (any(meta.get(k) != v for k, v in expected.items()) or meta.get('rtc_overlap')
            or not re.fullmatch('[0-9a-f]{32}', str(meta.get('rtc_session', '')))
            or not re.fullmatch('[0-9a-f]{64}', str(meta.get('norm_sha256', '')))
            or not meta.get('checkpoint') or meta.get('platform') not in ('cpu', 'gpu')):
        raise ValueError('Expected a ready 30 Hz dual-arm RTC server started with server MODEL')
    state = np.asarray(meta.get('state_mean'), dtype=np.float32)
    if state.shape != (14,) or not np.isfinite(state).all():
        raise ValueError('Invalid state_mean from RTC server')


def check_startup_chunk(targets, measured, config):
    """Verify every joint step in the initial chunk (including entry from feedback) respects max_velocity."""
    targets = np.asarray(targets, dtype=float)
    if targets.ndim != 2 or targets.shape[1] != 14 or not len(targets) or not np.isfinite(targets).all():
        raise ValueError('Expected a nonempty chunk of finite 14-dimensional targets')
    measured = vector(measured, 'startup feedback')
    delta = np.diff(targets[:, ARM], axis=0, prepend=measured[None, ARM]).reshape(-1, 2, 6)
    limit = DT * np.asarray(limits_from_config(config)['max_velocity'])
    exceeded = np.abs(delta) > limit
    failed_steps = np.flatnonzero(exceeded.any(axis=(1, 2)))
    if failed_steps.size:
        step = failed_steps[0]
        details = []
        for side, joint in np.argwhere(exceeded[step]):
            arm = ('left', 'right')[side]
            details.append(f'{arm} J{joint + 1} {np.degrees(delta[step, side, joint]):+.4f} deg '
                           f'(limit {np.degrees(limit[joint]):.4f} deg)')
        reason = 'FIRST_TARGET_REJECTED' if step == 0 else f'STARTUP_CHUNK_REJECTED at point {step + 1}'
        raise RuntimeError(reason + ': ' + ', '.join(details))
