"""Standalone GPU/CPU RTC model HTTP server. Never imports robot or camera SDKs."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
import secrets
import threading
import time

import numpy as np

from yam_dagger.paths import CONFIG_PATH, load_config, project_path
from yam_dagger.policy import models
from yam_dagger.policy.wire import MAX_MESSAGE, read_message, write_message


def make_server(host, port, model, metadata):
    inference_lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(10)

        def do_GET(self):
            if self.path != '/health':
                self.send_error(404)
                return
            self._reply(json.dumps(metadata).encode(), 'application/json')

        def do_POST(self):
            if self.path != '/infer':
                self.send_error(404)
                return
            output = io.BytesIO()
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= MAX_MESSAGE + 4:
                    raise ValueError('Invalid request length')
                request = self.rfile.read(length)
                if len(request) != length:
                    raise ValueError('Incomplete request body')
                meta, arrays = read_message(io.BytesIO(request))
                if meta.get('op') != 'infer':
                    raise ValueError('Expected infer operation')
                if meta.get('rtc_session') != metadata.get('rtc_session'):
                    raise ValueError('RTC service changed. Recheck model and restart client.')
                images = {k: arrays[k] for k in ('cam_high', 'cam_left_wrist', 'cam_right_wrist')}
                if not inference_lock.acquire(blocking=False):
                    raise RuntimeError('Model is busy with another inference request')
                try:
                    result = model.infer(arrays['state'], images, arrays.get('prefix'))
                finally:
                    inference_lock.release()
                reply = {'model_seconds': result['inference_seconds'], 'prefix_error': result['prefix_error']}
                if 'rtc_session' in metadata:
                    reply['rtc_session'] = metadata['rtc_session']
                write_message(output, reply, actions=result['actions'])
            except Exception as exc:
                write_message(output, {'error': repr(exc)})
            self._reply(output.getvalue(), 'application/octet-stream')

        def _reply(self, payload, kind):
            self.send_response(200)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            try:
                self.wfile.write(payload)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *_):
            pass

    return ThreadingHTTPServer((host, port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=None)
    parser.add_argument('--config', default=str(CONFIG_PATH))
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument('model', nargs='?', default=argparse.SUPPRESS, metavar='MODEL',
                         help='Registered RTC model name or Orbax step directory')
    variant.add_argument('--model', '--checkpoint', help='Same as positional MODEL')
    variant.add_argument('--list-models', action='store_true', help='List registered RTC models')
    variant.add_argument('--plug', action='store_true', help='Serve the configured DAgger task model')
    parser.add_argument('--plug-step', type=int, metavar='STEP', help='Override step for --plug')
    parser.add_argument('--norm-stats', help='Normalization file relative to checkpoint or absolute path')
    parser.add_argument('--prompt', help='Task instruction prompt')
    parser.add_argument('--device', choices=['gpu', 'cpu'], default='gpu')
    parser.add_argument('--check-only', action='store_true', help='Warm up and verify without binding a port')
    args = parser.parse_args()
    if args.list_models:
        for name, path in models.MODELS.items():
            print(f'{name:<12}  {path.resolve()}')
        return
    selected_model = getattr(args, 'model', None)
    if selected_model is not None and not selected_model.strip():
        parser.error('Provide a nonempty model name or checkpoint path')
    if not selected_model and not args.plug:
        parser.error('Specify a MODEL path/name or --plug (see --list-models)')
    if args.plug_step is not None and not args.plug:
        parser.error('--plug-step requires --plug')
    if args.device == 'cpu':
        os.environ['JAX_PLATFORMS'] = 'cpu'
        os.environ['JAX_ENABLE_COMPILATION_CACHE'] = 'false'

    from yam_dagger.policy.adapter import CAMERAS, RtcInputAdapter, RtcPolicy

    if selected_model:
        try:
            checkpoint, norm, adapter = models.read_adapter(selected_model, args.norm_stats, args.prompt)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            parser.error(str(exc))
        model = RtcPolicy(checkpoint, adapter, platform=args.device)
        port = args.port if args.port is not None else models.RTC_PORT
    else:
        cfg = load_config(args.config).get('dagger', {})
        checkpoint = project_path(cfg.get('model_checkpoint', models.PLUG_DIR / str(models.PLUG_DEFAULT_STEP)))
        if args.plug_step is not None:
            checkpoint = checkpoint.with_name(str(args.plug_step))
        norm = checkpoint / cfg.get('model_norm_relative', str(models.PLUG_NORM_RELATIVE))
        if not (checkpoint / 'params').is_dir() or not norm.is_file():
            parser.error(f'Missing checkpoint params or normalization file in {checkpoint}')
        expected_sha = cfg.get('model_norm_sha256')
        adapter = RtcInputAdapter(norm, norm_sha256=expected_sha, prompt=args.prompt or cfg.get('task', models.PLUG_PROMPT))
        model = RtcPolicy(checkpoint, adapter, platform=args.device)
        port = args.port if args.port is not None else int(cfg.get('model_port', models.PLUG_PORT))

    state = np.asarray(model.adapter.stats['state']['mean'], np.float32)
    images = {name: np.zeros((480, 640, 3), np.uint8) for name in CAMERAS}
    warm0 = model.infer(state, images)
    prefix = warm0['actions'][:4]
    warm1 = model.infer(state, images, prefix)
    if args.check_only:
        for result in (warm0, warm1):
            actions = result['actions']
            if actions.shape != (50, 14) or not np.isfinite(actions).all():
                raise ValueError('Invalid RTC output')
        np.testing.assert_allclose(warm1['actions'][:4], prefix, rtol=0, atol=5e-5)
        print(json.dumps(dict(event='RTC_CHECK_OK', checkpoint=str(checkpoint), norm=str(norm),
                              platform=args.device, shape=list(actions.shape), prefix_error=warm1['prefix_error'])))
        return
    timings = []
    for _ in range(3):
        started = time.monotonic()
        model.infer(state, images, prefix)
        timings.append(time.monotonic() - started)
    metadata = {
        **model.metadata,
        'ready': True,
        'service': 'yam-pi05-rtc',
        'execute_per_chunk': 'selected_by_client',
        'warmup_seconds': [warm0['inference_seconds'], warm1['inference_seconds']],
        'warm_inference_seconds': timings,
    }
    if selected_model:
        metadata.update(rtc_session=secrets.token_hex(16), state_mean=state.tolist(), norm_path=str(norm))
        models.validate_rtc_service(metadata)
    server = make_server(args.host, port, model, metadata)
    print(json.dumps({'event': 'SERVER_READY', 'host': args.host, 'port': port, **metadata}), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
