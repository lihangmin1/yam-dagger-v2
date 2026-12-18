"""Bimanual DAgger capture CLI entrypoint supporting all 4 pedal modes."""
import argparse
from contextlib import ExitStack
from datetime import datetime
import json
import os
from pathlib import Path
import shlex
import signal

from yam_dagger.cameras.shared import CAMERA_ENV, SharedCameras
from yam_dagger.cameras.v4l2 import recording_cameras
from yam_dagger.capture import idle_trim
from yam_dagger.capture.controller import BimanualCapture, TRIGGER_DEADBAND
from yam_dagger.capture.input import dagger_keys
from yam_dagger.capture.recorder import McapRecorder
from yam_dagger.hardware.daemon import RemoteYamPair
from yam_dagger.hardware.trajectory import DT, limits_from_config
from yam_dagger.leaders.dynamixel import Calibration, LEFT_GRAVITY_GAIN, LeftLeader, calibration_path
from yam_dagger.leaders.feetech import DEFAULT_GRAVITY_GAINS, RightLeader, open_serial
from yam_dagger.leaders.handoff import PAUSE_ALIGN_DEG_S, SideRelease
from yam_dagger.leaders.pinocchio_worker import pinocchio_current, right_model_zero, right_pinocchio_torque
from yam_dagger.paths import (
    CAMERAS_PRESET,
    CONFIG_PATH,
    LAUNCH,
    LEFT_LEADER_SERIAL,
    RIGHT_LEADER_GRAVITY,
    RIGHT_LEADER_ZERO,
    RUNS_DIR,
    dump_json,
    load_config,
    project_path,
)
from yam_dagger.policy.client import Policy
from yam_dagger.web.protocol import ALIGN_ON_PAUSE, PAUSE_FIRST, PEDAL_MODES, emit_event


def parse_args(argv=None):
    config = load_config(CONFIG_PATH)
    dc = config.get('dagger', {})
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=CONFIG_PATH)
    parser.add_argument('--run-root', type=Path, default=RUNS_DIR)
    parser.add_argument('--output', type=Path, default=project_path(dc.get('output', 'data/plug_bimanual')))
    parser.add_argument('--server-url', default=dc.get('server_url', 'http://127.0.0.1:8875'))
    parser.add_argument('--task', default=dc.get('task', 'insert plug into socket'))
    parser.add_argument('--pedal-mode', choices=tuple(PEDAL_MODES), default=dc.get('pedal_mode', ALIGN_ON_PAUSE))
    parser.add_argument('--left-stiffness', type=float, default=float(dc.get('left_stiffness', 1.0)))
    parser.add_argument('--right-stiffness', type=float, default=float(dc.get('right_stiffness', 0.4)))
    parser.add_argument('--drag-threshold-deg', type=float, nargs=2, metavar=('LEFT', 'RIGHT'),
                        default=tuple(dc.get('drag_threshold_deg', [1.0, 1.0])))
    parser.add_argument('--drag-release-s', type=float, default=float(dc.get('drag_release_s', 0.5)))
    parser.add_argument('--after-push', choices=('off', 'gravity'), help='左主臂推动后卸力或渐入电流重力补偿')
    parser.add_argument('--no-right-gravity', action='store_true',
                        help='关闭右主臂对齐/保持重力偏置与推动负载扣减')
    return parser, parser.parse_args(argv)


def main(argv=None):
    parser, args = parse_args(argv)
    config = load_config(args.config)
    config['active_arms'] = 'both'
    dc = config.get('dagger', {})
    after_push = args.after_push or dc.get('after_push', 'off')
    try:
        push_pair = (
            SideRelease(0, args.drag_threshold_deg, args.drag_release_s, stiffness=args.left_stiffness,
                        after_push=after_push),
            SideRelease(1, args.drag_threshold_deg, args.drag_release_s, stiffness=args.right_stiffness),
        )
    except ValueError as exc:
        parser.error(str(exc))

    align_on_pause = args.pedal_mode == ALIGN_ON_PAUSE
    pedal_pause_first = args.pedal_mode in (ALIGN_ON_PAUSE, PAUSE_FIRST)
    trim_human_idle = args.pedal_mode in ('joints', 'joints_or_gripper')
    allow_gripper_trigger = args.pedal_mode == 'joints_or_gripper'

    cam_preset = project_path(dc.get('cameras_preset', str(CAMERAS_PRESET)))
    specs = json.loads(cam_preset.read_text(encoding='utf-8'))
    if set(specs) != {'cam_high', 'cam_left_wrist', 'cam_right_wrist'}:
        parser.error('三路相机配置须包含 cam_high, cam_left_wrist, cam_right_wrist')

    run = args.run_root / ('dagger_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    run.mkdir(parents=True)
    stopped = False

    def stop(*_):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    with ExitStack() as stack:
        expected_norm = dc.get('model_norm_sha256')
        default_url = str(dc.get('server_url', '')).rstrip('/')
        check_norm = expected_norm if args.server_url.rstrip('/') == default_url else None
        policy = Policy(args.server_url, config['request_timeout'], expected_norm=check_norm)
        stack.callback(policy.close)

        robot = RemoteYamPair(config, args.run_root, sim=False, control=True)
        stack.callback(robot.close)
        config['planned_limits'] = robot.planned_limits()

        right_preset = project_path(dc.get('right_leader_preset', str(RIGHT_LEADER_ZERO))).resolve()
        right_cfg = json.loads(right_preset.read_text(encoding='utf-8'))
        right_gravity = right_mzero = right_msigns = right_gains = None
        if dc.get('right_gravity_enabled', True) and not args.no_right_gravity:
            right_grav_path = project_path(dc.get('right_gravity_preset', str(RIGHT_LEADER_GRAVITY))).resolve()
            right_mzero, right_msigns = right_model_zero(right_grav_path)
            right_gains = dc.get('right_gravity_gains', DEFAULT_GRAVITY_GAINS.tolist())
            right_gravity = stack.enter_context(right_pinocchio_torque())
        right_fd = stack.enter_context(open_serial(right_cfg['port'], right_cfg['baud']))
        right_leader = RightLeader(
            right_fd, right_cfg, push_pair[1],
            gravity=right_gravity, model_zero=right_mzero, model_signs=right_msigns,
            gravity_joint_gains=right_gains,
        )
        stack.callback(right_leader.close)
        right_leader.start()

        left_serial = dc.get('left_leader_serial', LEFT_LEADER_SERIAL)
        left_preset = calibration_path(left_serial).resolve()
        left_cal = Calibration.load(left_serial, left_preset)
        left_gravity = stack.enter_context(
            pinocchio_current(left_serial, left_preset, left_cal.offsets, [LEFT_GRAVITY_GAIN] * 6))
        left_leader = LeftLeader(left_cal, run, robot.joint_bounds()[:6], left_gravity, push_pair[0])
        stack.callback(left_leader.close)
        left_leader.start()

        serial_label = f'left={left_serial},right=Feetech:{right_cfg["port"]}'
        if os.environ.get(CAMERA_ENV):
            cams = SharedCameras(os.environ[CAMERA_ENV], specs)
        else:
            cams = recording_cameras(specs)
        stack.callback(cams.close)

        calibration_files = {'left': str(left_preset), 'right': str(right_preset)}
        pedal_trigger_source = 'pedal' if pedal_pause_first else 'state'
        pedal_joint_threshold_deg = idle_trim.HumanMotionStart.JOINT_THRESHOLD_DEG if trim_human_idle else None
        pedal_idle_filter = idle_trim.filter_settings() if trim_human_idle else None

        handoff = dict(after_push=after_push, right_after_push='off')
        if after_push == 'gravity':
            handoff.update(gravity_ramp_s=args.drag_release_s, left_hand_guide_gravity_gain=LEFT_GRAVITY_GAIN)
        dump_json(run / 'plan.json', dict(
            **handoff,
            task=args.task, model=policy.metadata, control_mode='position', active_only=True,
            pedal_mode=args.pedal_mode, align_on_pause=align_on_pause, pedal_pause_first=pedal_pause_first,
            trim_human_idle=trim_human_idle, allow_gripper_trigger=allow_gripper_trigger,
            pause_align_deg_s=PAUSE_ALIGN_DEG_S if align_on_pause else None,
            pedal_trigger_source=pedal_trigger_source,
            pedal_joint_threshold_deg=pedal_joint_threshold_deg,
            pedal_idle_filter=pedal_idle_filter,
            configured_limits=limits_from_config(config), planned_limits=config['planned_limits'],
            right_gripper_ticks=right_cfg['gripper_ticks'], intervention_control_mode='planned',
            intervention_gripper_mode='relative', trigger_deadband=TRIGGER_DEADBAND,
            smoothing_alpha=1.0, log_effort_only=True, cameras=specs, serial=serial_label,
            calibration=calibration_files, active_arms='both',
            left_stiffness=args.left_stiffness, right_stiffness=args.right_stiffness,
            right_gravity_enabled=right_gravity is not None,
            feetech_gravity_joint_gains=right_leader.gravity_joint_gains.tolist(),
            drag_threshold_deg=list(args.drag_threshold_deg), drag_release_s=args.drag_release_s,
            velocity_feedforward=config['velocity_feedforward'],
        ))
        print(f'RUN_DIRECTORY {run}\nMODEL {policy.metadata.get("checkpoint")}\nTASK {args.task}', flush=True)
        print(f'踏板模式：{PEDAL_MODES[args.pedal_mode]}', flush=True)
        print(f'右主臂位置重力偏置：{"已启用 " + str(right_leader.gravity_joint_gains.tolist()) if right_gravity is not None else "已关闭"}', flush=True)
        print(f'手拖起始刚度 左 {args.left_stiffness:g} / 右 {args.right_stiffness:g}，'
              f'触发阈值 左 {args.drag_threshold_deg[0]:g}° / 右 {args.drag_threshold_deg[1]:g}°，'
              f'渐降 {args.drag_release_s:g} 秒。', flush=True)

        recorder = McapRecorder(
            args.output / f'{run.name}.mcap', specs, serial_label,
            trim_human_idle=trim_human_idle,
            allow_gripper_trigger=allow_gripper_trigger,
            metadata=dict(
                task=args.task, model=json.dumps(policy.metadata), policy_control_mode='position',
                active_only='true', align_on_pause=json.dumps(align_on_pause),
                pedal_pause_first=json.dumps(pedal_pause_first),
                trim_human_idle=json.dumps(trim_human_idle),
                allow_gripper_trigger=json.dumps(allow_gripper_trigger),
                pause_align_deg_s=json.dumps(PAUSE_ALIGN_DEG_S if align_on_pause else None),
                pedal_trigger_source=pedal_trigger_source,
                pedal_joint_threshold_deg=json.dumps(pedal_joint_threshold_deg),
                pedal_idle_filter=json.dumps(pedal_idle_filter),
                velocity_feedforward=str(config['velocity_feedforward']),
                intervention_gripper_mode='relative', trigger_deadband=str(TRIGGER_DEADBAND),
                feetech_gravity_joint_gains=json.dumps(right_leader.gravity_joint_gains.tolist()),
                log_effort_only='true', **{k: str(v) for k, v in handoff.items()},
                drag_release_s=str(args.drag_release_s), drag_stiffness=str(args.right_stiffness),
                left_takeover_stiffness=str(args.left_stiffness),
                drag_threshold_deg=json.dumps(list(args.drag_threshold_deg)),
                calibration=json.dumps(calibration_files), active_arms='both',
                control_source='0=policy,1=human,2=transition,3=paused',
            ),
        )
        try:
            with dagger_keys(pedal_pause_first=pedal_pause_first) as read_key:
                session = BimanualCapture(
                    robot, policy, config, left_leader, left_cal, right_leader,
                    cams, recorder, read_key, lambda: stopped, push_pair,
                    pedal_mode=args.pedal_mode,
                )
                decision = session.run()
        except BaseException as exc:
            try:
                recorder.close('failed', publish=False)
            finally:
                dump_json(run / 'result.json', dict(decision='failed', error=repr(exc),
                                                    frames=recorder.ticks, partial=str(recorder.partial)))
            raise

        if decision == 'discard' or not recorder.ticks:
            recorder.discard()
        else:
            recorder.close(decision, publish=decision == 'save')
        dump_json(run / 'result.json', dict(
            decision=decision, frames=recorder.ticks, human_frames=recorder.human_ticks,
            pedal_idle_cuts=recorder.idle_cuts if decision == 'save' else [],
        ))

    if decision == 'save' and recorder.ticks:
        print(f'MCAP_SAVED {recorder.path}', flush=True)
        emit_event('outcome', outcome='saved', path=str(recorder.path))
        print(f'策略 {recorder.ticks - recorder.human_ticks} 帧，人工 {recorder.human_ticks} 帧。', flush=True)
        if trim_human_idle:
            trimmed = sum(cut['frames'] for cut in recorder.idle_cuts)
            skipped = recorder.human_input_ticks - recorder.human_ticks - trimmed
            print(f'踏板接管达标前跳过 {skipped} 帧（{skipped * DT:.2f} 秒），'
                  f'达标后裁去等待 {trimmed} 帧（{trimmed * DT:.2f} 秒）。', flush=True)
        print('离线预览  ' + shlex.join(['bash', str(LAUNCH), 'followers', 'preview',
                                           str(recorder.path.resolve())]), flush=True)
    elif decision == 'unreviewed' and recorder.ticks:
        print(f'UNREVIEWED_RECORDING {recorder.partial}', flush=True)
        emit_event('outcome', outcome='stopped', path=str(recorder.partial))


if __name__ == '__main__':
    main()
