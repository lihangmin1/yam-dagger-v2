"""Standalone CLI client: check, probe, feedback, send, home, run (bimanual RTC), release."""
import argparse
from datetime import datetime
import importlib.util
import json
from pathlib import Path
import signal
import time

import numpy as np

from yam_dagger.cameras.v4l2 import recording_cameras
from yam_dagger.hardware.daemon import RemoteYamPair, ensure_daemon
from yam_dagger.hardware.session import HardwareSession
from yam_dagger.hardware.trajectory import DT, JointPlanner, limits_from_config
from yam_dagger.paths import CAMERAS_PRESET, CONFIG_PATH, RUNS_DIR, dump_json, encode_json, load_config, project_path
from yam_dagger.policy import models
from yam_dagger.policy.client import Policy
from yam_dagger.policy.execution import RtcExecution
from yam_dagger.web.protocol import emit_event


def _emit_jsonl(stream, value):
    stream.write(json.dumps(value, default=encode_json, allow_nan=False) + '\n')
    stream.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['check', 'probe', 'feedback', 'send', 'home', 'run', 'release'])
    parser.add_argument('--config', type=Path, default=CONFIG_PATH)
    model_mode = parser.add_mutually_exclusive_group()
    model_mode.add_argument('--rtc', action='store_true', help='Connect to standalone server MODEL (default port 8877)')
    model_mode.add_argument('--plug', action='store_true', help='Connect to configured DAgger task model (default port 8875)')
    parser.add_argument('--run-root', type=Path, default=RUNS_DIR)
    parser.add_argument('--server-url', help='Override model service URL')
    parser.add_argument('--samples', type=int, default=30)
    parser.add_argument('--chunks', type=int, default=10)
    parser.add_argument('--execute-points', type=int)
    parser.add_argument('--smoothing-alpha', type=float)
    parser.add_argument('--control-mode', choices=['position', 'planned'])
    parser.add_argument('--velocity-feedforward', type=float)
    parser.add_argument('--sim', action='store_true')
    parser.add_argument('--home', action='store_true')
    parser.add_argument('--home-seconds', type=float, default=5.0)
    parser.add_argument('--home-gripper', type=float, default=1.0)
    parser.add_argument('--target', help='Explicit JSON list of 14 absolute targets for send')
    args = parser.parse_args()

    if args.rtc and args.mode not in ('check', 'probe', 'run'):
        parser.error('--rtc is only for check, probe or run')
    config = load_config(args.config)
    dagger_cfg = config.get('dagger', {})
    policy_options = {}
    bimanual_rtc = args.rtc or args.plug
    if bimanual_rtc:
        port = models.RTC_PORT if args.rtc else int(dagger_cfg.get('model_port', models.PLUG_PORT))
        config.update(active_arms='both', server_url=f'http://127.0.0.1:{port}')
        cam_preset = project_path(dagger_cfg.get('cameras_preset', str(CAMERAS_PRESET)))
        if cam_preset.is_file():
            config['cameras'] = json.loads(cam_preset.read_text(encoding='utf-8'))
        if args.rtc:
            policy_options['rtc'] = True
        else:
            policy_options['expected_norm'] = dagger_cfg.get('model_norm_sha256')
    for option in ('server_url', 'execute_points', 'smoothing_alpha', 'control_mode', 'velocity_feedforward'):
        if getattr(args, option) is not None:
            config[option] = getattr(args, option)
    limits_from_config(config)

    session = HardwareSession(args.run_root, config, args.sim)
    if args.mode == 'release':
        if session.active_state() is None:
            print('机械臂后台未运行，无需释放。', flush=True)
        else:
            print('RELEASE_REQUESTED ' + json.dumps(session.request_release()), flush=True)
        return 0

    target = None
    if args.mode == 'send':
        if args.target is None:
            parser.error('send requires --target with 14 numbers')
        target = np.asarray(json.loads(args.target), dtype=float)
        if target.shape != (14,) or not np.isfinite(target).all():
            parser.error('target must contain 14 finite numbers')

    if args.mode == 'check':
        result = {
            'config': config,
            'hardware_service': session.active_state(),
            'dependencies': {m: importlib.util.find_spec(m) is not None for m in ('i2rt', 'numpy', 'PIL', 'ruckig')},
            'can_interfaces_visible': {side: Path('/sys/class/net', config[f'{side}_channel']).exists()
                                       for side in ('left', 'right')},
        }
        try:
            result['server'] = Policy(config['server_url'], config['request_timeout'], **policy_options).metadata
        except Exception as exc:
            result['server_error'] = str(exc)
        print(json.dumps(result, default=encode_json, indent=2))
        return 0 if all(result['dependencies'].values()) and 'server' in result else 2

    run = args.run_root / ('client_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    run.mkdir(parents=True)
    dump_json(run / 'config.json', config)
    print(f'RUN_DIRECTORY {run}', flush=True)

    robot = cameras = policy = executor = None
    stopped = False

    def stop(*_):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    outcome = {'status': 'starting', 'mode': args.mode, 'sim': args.sim, 'commands_sent': 0, 'feedback_samples': 0}
    err = None
    try:
        if args.mode in ('probe', 'run'):
            policy = Policy(config['server_url'], config['request_timeout'], **policy_options)
            if args.rtc:
                print(f"RTC model {policy.metadata['checkpoint']} · {policy.metadata['platform']}", flush=True)
                if args.mode == 'run' and policy.metadata['platform'] != 'gpu':
                    raise ValueError('Real-time robot control requires GPU service')
                if args.mode == 'probe' and policy.metadata['platform'] == 'cpu':
                    policy.timeout = 60
            dump_json(run / 'server.json', policy.metadata)

        if args.mode == 'probe':
            if 'state_mean' in policy.metadata:
                state = np.asarray(policy.metadata['state_mean'], np.float32)
            else:
                norm_path = project_path(dagger_cfg['model_checkpoint']) / dagger_cfg['model_norm_relative']
                state = np.asarray(json.loads(norm_path.read_text(encoding='utf-8'))['norm_stats']['state']['mean'], np.float32)
            images = {name: np.zeros((480, 640, 3), np.uint8) for name in config['cameras']}
            prefix = np.repeat(state[None], 4, axis=0)
            timings = []
            for _ in range(args.samples):
                if stopped:
                    break
                result = policy.infer(state, images, prefix)
                np.testing.assert_allclose(result['actions'][:4], prefix, atol=5e-5, rtol=0)
                timings.append(result['inference_seconds'])
            outcome.update(round_trip_seconds=timings, rtc_window_seconds=4 * DT,
                           within_window=bool(timings) and max(timings) < 4 * DT)
            if timings:
                print(f"RTC_PROBE samples={len(timings)} max_ms={max(timings) * 1000:.2f} "
                      f"window_ms={4000 * DT:.2f} within_window={outcome['within_window']}", flush=True)
        else:
            daemon = ensure_daemon(args.config, args.run_root, args.sim)
            outcome['hardware_daemon_pid'] = daemon['pid']
            if args.mode == 'run':
                cameras = recording_cameras(config['cameras'])
            if stopped:
                raise KeyboardInterrupt('Cancelled')
            robot = RemoteYamPair(config, args.run_root, sim=args.sim, control=args.mode != 'feedback')
            dump_json(run / 'sdk.json', robot.info)
            if args.home or args.mode == 'home':
                with (run / 'home.jsonl').open('w', encoding='utf-8') as home_log:
                    completed = robot.home(args.home_seconds, args.home_gripper,
                                           stop_requested=lambda: stopped,
                                           on_step=lambda row: _emit_jsonl(home_log, row))
                outcome['homing_completed'] = completed
                if not completed:
                    raise KeyboardInterrupt('Homing interrupted')
                pos = robot.feedback()['position']
                print('HOME_REACHED ' + json.dumps(pos, default=encode_json), flush=True)
                emit_event('outcome', outcome='home')
            if args.mode == 'run':
                initial = robot.feedback()
                images, camera_meta = cameras.snapshot()
                planner = (JointPlanner(limits_from_config(config), robot.joint_bounds())
                           if config.get('control_mode') == 'planned' else None)
                initial_vel = initial['velocity'].copy()
                initial_vel[[6, 13]] = 0.0
                executor = RtcExecution(policy, robot.prepare_targets, config['execute_points'],
                                        smoothing_alpha=config.get('smoothing_alpha', 1.0), planner=planner)
                executor.start(initial['position'], images, camera_meta, velocity=initial_vel, hold_prefix=True)
                models.check_startup_chunk(executor.unsmoothed_target, robot.feedback()['position'], config)
                if planner is not None:
                    robot.begin_trajectory(robot.prepare_targets(initial['position']), initial_vel,
                                           config['velocity_feedforward'])
            steps = args.chunks * config['execute_points'] if args.mode == 'run' else (0 if args.mode == 'home' else args.samples)
            start = time.monotonic()
            with (run / 'feedback.jsonl').open('w', encoding='utf-8') as log:
                for tick in range(steps):
                    if stopped:
                        break
                    due = start + tick * DT
                    time.sleep(max(0.0, due - time.monotonic()))
                    if stopped:
                        break
                    if args.mode == 'run' and time.monotonic() - due >= DT:
                        raise RuntimeError('30 Hz control missed a full tick')
                    fb = robot.feedback()
                    row = {'tick': tick, 'planned_monotonic': due, 'feedback': fb}
                    outcome['feedback_samples'] += 1
                    if args.mode == 'run':
                        images, camera_meta = cameras.snapshot()
                        raw, cmd, chunk, index = executor.command(
                            fb['position'], images, camera_meta,
                            request_next=tick // config['execute_points'] < args.chunks - 1,
                            observation_tick=tick,
                        )
                        if executor.planner is not None:
                            timings = robot.command_trajectory(cmd, executor.velocity[index], executor.acceleration[index])
                        else:
                            timings = robot.command(cmd)
                        row.update(sdk_input_target=cmd, raw_policy_target=raw, chunk=chunk,
                                   chunk_index=index, command_calls=timings)
                        executor.advance()
                        outcome['commands_sent'] += 1
                    elif args.mode == 'send':
                        row.update(sdk_input_target=target, command_calls=robot.command(target))
                        outcome['commands_sent'] += 1
                    _emit_jsonl(log, row)
                    if tick % 30 == 0:
                        if args.mode == 'feedback':
                            print(json.dumps({'tick': tick, 'position': fb['position']}, default=encode_json), flush=True)
                        else:
                            print(f'EXECUTING {tick + 1}/{steps}', flush=True)
            outcome['final_feedback'] = robot.feedback()
        outcome['status'] = 'interrupted' if stopped else 'finished'
    except BaseException as exc:
        err = exc
        outcome.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed', error=repr(exc))
        print('OPERATION_STOPPED ' + json.dumps(outcome, default=encode_json), flush=True)
    finally:
        if robot is not None:
            try:
                robot.close()
            except Exception as exc:
                err = err or exc
        if cameras is not None:
            cameras.close()
        if executor is not None:
            executor.close()
        if policy is not None:
            policy.close()
        dump_json(run / 'result.json', outcome)
    if err is not None:
        return 130 if isinstance(err, KeyboardInterrupt) else 2
    return 0 if args.mode != 'probe' or outcome.get('within_window') else 2


if __name__ == '__main__':
    raise SystemExit(main())
