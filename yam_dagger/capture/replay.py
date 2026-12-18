"""Offline preview and bimanual follower replay for saved DAgger MCAP recordings."""
import argparse
from contextlib import closing
from dataclasses import dataclass
from itertools import groupby
import json
import os
from pathlib import Path
import signal
import time

from mcap.reader import make_reader
import numpy as np
from scipy.interpolate import BSpline

from yam_dagger.hardware.trajectory import ARM, DT, GRIPPER, TrajectoryStream, limits_from_config, vector
from yam_dagger.paths import CONFIG_PATH, FOLLOWER_EFFORT_LIMITS, RUNS_DIR, load_config
from yam_dagger.web.protocol import emit_event

ACTIVE = ('policy', 'human')
GRIP_STEP = 0.1
MAX_JOIN_DEG = 10.0
BRIDGE_LIMIT_DEG = 20.0
TRANSIT_LIMITS = {'max_velocity': 0.3, 'max_acceleration': 1.0, 'max_jerk': 10.0}
EFFORT_WARNING_NM = np.tile(np.asarray(FOLLOWER_EFFORT_LIMITS, dtype=float), 2)
STOP_FILE = RUNS_DIR / 'followers.stop'


@dataclass
class Segment:
    source: str
    targets: np.ndarray
    first: int
    velocity: np.ndarray | None = None
    acceleration: np.ndarray | None = None
    effort_peaks: np.ndarray | None = None
    velocity_gain: float | None = None
    effort_alert_frames: int = 0


@dataclass
class PathPart:
    name: str
    q: np.ndarray
    v: np.ndarray
    a: np.ndarray
    recorded: bool = False


def recording_path(value):
    path = Path(value).expanduser().resolve()
    if path.is_dir():
        files = list(path.glob('*.mcap'))
        if len(files) != 1 or any(path.glob('*.mcap.partial')):
            raise ValueError('目录应恰有一份已保存的 MCAP 且无未完成文件，或直接指定 MCAP 文件路径')
        path = files[0]
    if not path.is_file() or path.suffix != '.mcap':
        raise ValueError('请指定按 s 保存的 .mcap，不能直接回放 .partial')
    return path


def load_recording(path):
    groups = []
    previous_index, previous_time = -1, -np.inf
    count = 0
    with path.open('rb') as fh:
        reader = make_reader(fh, validate_crcs=True)
        metadata = {m.name: m.metadata for m in reader.iter_metadata()}
        result = metadata.get('result', {})
        settings = metadata.get('rtc_intervention', {})
        if (result.get('status') != 'save' or settings.get('active_arms') != 'both'
                or metadata.get('teleop', {}).get('control_hz') != '30'):
            raise ValueError('需要已保存的双臂 30 Hz DAgger MCAP')
        active_only = settings.get('active_only') == 'true'
        gain = settings.get('velocity_feedforward')
        if gain is not None:
            gain = float(gain)
            if not 0 <= gain <= 1:
                raise ValueError('录制的速度前馈系数无效')
        for _, _, msg in reader.iter_messages(topics=['/dual/trajectory'], log_time_order=False):
            row = json.loads(msg.data)
            if msg.sequence != count or row['tick'] != count or row['sent'] is not True:
                raise ValueError(f'文件帧号不连续或指令未下发，帧 {count}')
            tick = row['control_tick'] if active_only else row['tick']
            stamp = row['time']
            if type(tick) is not int or tick <= previous_index or not np.isfinite(stamp) or stamp <= previous_time:
                raise ValueError(f'控制顺序或时间异常，帧 {count}')
            if count and abs((stamp - previous_time) - (tick - previous_index) * DT) > 1.1 * DT:
                raise ValueError(f'时间与控制帧不符，帧 {count}')
            source = row['control_source']
            if source not in ACTIVE and (active_only or source not in ('transition', 'paused')):
                raise ValueError(f'未识别的控制来源，帧 {count}')
            if row['intervention'] is not (source == 'human'):
                raise ValueError(f'人工标签与控制来源不符，帧 {count}')
            if source in ACTIVE:
                q = vector(row['action'], 'action')
                vector(row['state'], 'state')
                if np.any((q[GRIPPER] < 0) | (q[GRIPPER] > 1)):
                    raise ValueError(f'夹爪目标超出范围，帧 {count}')
                if not groups or groups[-1][0] != source or tick != groups[-1][1] + len(groups[-1][2]):
                    groups.append([source, tick, [], [], [], np.zeros(12), 0])
                groups[-1][2].append(q)
                if row.get('effort') is not None:
                    np.maximum(groups[-1][5], abs(vector(row['effort'], 'effort')[ARM]), out=groups[-1][5])
                elif row.get('effort_limit_events'):
                    groups[-1][6] += 1
                direct = (source == 'policy' and settings.get('policy_control_mode', 'position') == 'position'
                          and 'command_velocity' not in row and 'command_acceleration' not in row)
                for idx, key in [(3, 'command_velocity'), (4, 'command_acceleration')]:
                    if direct:
                        groups[-1][idx].append(np.zeros(14))
                    elif key in row:
                        groups[-1][idx].append(vector(row[key], key))
            previous_index, previous_time = tick, stamp
            count += 1
    if count != int(result.get('ticks', -1)) or not groups:
        raise ValueError('轨迹帧缺失或没有策略、人工数据')
    return [Segment(name, np.asarray(q), index,
                    np.asarray(v) if len(v) == len(q) else None,
                    np.asarray(a) if len(a) == len(q) else None, peaks, gain, alert_frames)
            for name, index, q, v, a, peaks, alert_frames in groups]


def sdk_bounds():
    from i2rt.robots.get_robot import _load_joint_limits_from_xml
    from i2rt.robots.utils import ArmType
    return np.tile(_load_joint_limits_from_xml(ArmType.YAM_PRO.get_xml_path())[:6] + [-0.15, 0.15], (2, 1))


def connect(start, end, name, limits):
    delta = end - start
    distance = np.abs(delta[ARM])
    maximum = BRIDGE_LIMIT_DEG if name == 'approach' else MAX_JOIN_DEG
    if np.degrees(distance.max()) > maximum:
        joint = int(np.argmax(distance))
        side = '左' if joint < 6 else '右'
        raise ValueError(f'{name} {side}从臂 J{joint % 6 + 1} 关节偏差 {np.degrees(distance.max()):.2f}° '
                         f'超过 {maximum:g}°，拒绝跨越。请先核对录制起点并将从臂移近起点。')
    duration = max(0.3, 1.875 * np.max(abs(delta[GRIPPER])) * DT / 0.04)
    for order, (key, peak) in enumerate([('max_velocity', 1.875), ('max_acceleration', 10 / np.sqrt(3)),
                                         ('max_jerk', 60.0)], 1):
        cap = np.minimum(np.tile(limits[key], 2), TRANSIT_LIMITS[key])
        duration = max(duration, np.max(peak * distance / cap) ** (1 / order))
    n = int(np.ceil(duration / DT))
    t = np.arange(1, n + 1)[:, None] / n
    q = start + t**3 * (10 + t * (-15 + 6 * t)) * delta
    v = 30 * t**2 * (1 - t)**2 * delta / (n * DT)
    a = 60 * t * (1 - t) * (1 - 2 * t) * delta / (n * DT)**2
    q[-1] = end
    v[:, GRIPPER] = a[:, GRIPPER] = 0.0
    return PathPart(name, q, v, a)


def smooth(segment, limits, speed):
    targets = segment.targets
    if len(targets) == 1:
        return PathPart(segment.source, targets.copy(), np.zeros_like(targets), np.zeros_like(targets))
    if np.max(abs(np.diff(targets[:, ARM], axis=0))) > np.deg2rad(MAX_JOIN_DEG):
        raise ValueError(f'{segment.source} 段内存在超过 {MAX_JOIN_DEG:g}° 的单帧跳变')
    degree = 5
    control = np.pad(targets, ((degree - 1, degree - 1), (0, 0)), mode='edge')
    span = len(control) - degree
    curve = BSpline(np.arange(len(control) + degree + 1) - degree, control, degree, extrapolate=False)
    stretch = max(1.0 / speed, np.max(abs(np.diff(control[:, GRIPPER], axis=0))) / GRIP_STEP)
    for order, key in enumerate(('max_velocity', 'max_acceleration', 'max_jerk'), 1):
        derivative = np.diff(control[:, ARM], n=order, axis=0)
        stretch = max(stretch, np.max(abs(derivative) / np.tile(limits[key], 2)) ** (1 / order) / DT)
    steps = int(np.ceil(span * stretch))
    t = np.linspace(0.0, span, steps + 1)
    rate = span / (steps * DT)
    q, v, a = curve(t), curve(t, 1) * rate, curve(t, 2) * rate**2
    q[:, GRIPPER] = np.clip(q[:, GRIPPER], 0.0, 1.0)
    q[[0, -1]] = targets[[0, -1]]
    v[:, GRIPPER] = a[:, GRIPPER] = 0.0
    v[[0, -1]] = a[[0, -1]] = 0.0
    return PathPart(segment.source, q, v, a)


def build(segments, limits, bounds, speed):
    if not 0.1 <= speed <= 1.0:
        raise ValueError('速度倍率应在 0.1 到 1 之间')
    result = []
    for segment in segments:
        joints = segment.targets[:, ARM]
        if np.any(joints < bounds[:, 0]) or np.any(joints > bounds[:, 1]):
            raise ValueError(f'{segment.source} 录制值超出关节范围')
        if speed == 1.0:
            if result and np.max(abs(result[-1].q[-1, ARM] - joints[0])) > np.deg2rad(MAX_JOIN_DEG):
                raise ValueError(f'原速回放跨段关节跳变超过 {MAX_JOIN_DEG:g}°')
            if np.any(abs(np.diff(joints, axis=0)) > np.deg2rad(MAX_JOIN_DEG)):
                raise ValueError(f'{segment.source} 段内关节跳变超过 {MAX_JOIN_DEG:g}°')
            v, a = segment.velocity, segment.acceleration
            if v is None or a is None or v.shape != segment.targets.shape or a.shape != v.shape:
                raise ValueError(f'{segment.source} 段缺少录制的速度或加速度，无法原样下发')
            result.append(PathPart(segment.source, segment.targets, v, a, recorded=True))
            continue
        if result:
            result.append(connect(result[-1].q[-1], segment.targets[0], 'join', limits))
        result.append(smooth(segment, limits, speed))
    return result


def streams(start, parts):
    for recorded, group in groupby(parts, key=lambda p: p.recorded):
        batch = list(group)
        yield recorded, batch[0].q[0] if recorded else start, batch


def preflight(start, parts, limits, bounds):
    for recorded, initial, batch in streams(start, parts):
        check = TrajectoryStream(lambda *args: None, limits, bounds)
        check.begin(initial, np.zeros(14), 1.0, raw=recorded)
        for part in batch:
            for i, (q, v, a) in enumerate(zip(part.q, part.v, part.a, strict=True)):
                if not recorded or (part.name == 'human' and i):
                    if np.max(abs(q[GRIPPER] - check.state.position[GRIPPER])) > GRIP_STEP + 1e-8:
                        raise ValueError('夹爪指令跳变过大')
                check.submit(q, v, a, check.sequence, check.sequence * DT)


def check_feedback(fb, warned_joints=None):
    pose = vector(fb['position'], 'feedback')
    vector(fb['velocity'], 'velocity')
    effort = vector(fb['effort'], 'effort')
    if warned_joints is not None:
        for i in np.flatnonzero(abs(effort[ARM]) > EFFORT_WARNING_NM):
            if i in warned_joints:
                continue
            warned_joints.add(i)
            side = '左' if i < 6 else '右'
            print(f'力矩告警  {side}从臂 J{i % 6 + 1} 反馈力矩 {effort[ARM[i]]:.2f} N·m '
                  f'超过 ±{EFFORT_WARNING_NM[i]:g} N·m，继续回放。', flush=True)
    return pose


def start_pose(robot):
    fb = robot.feedback()
    q = check_feedback(fb)
    if np.max(abs(fb['velocity'][ARM])) > 0.05:
        raise ValueError('请等双从臂停稳后再回放')
    if np.min(q[GRIPPER]) < 0.95 or np.min(robot.last_target[GRIPPER]) < 0.95:
        raise ValueError(f'夹爪实测开度左 {q[6]:.1%}、右 {q[13]:.1%}，目标左 {robot.last_target[6]:.1%}、'
                         f'右 {robot.last_target[13]:.1%}。请确保双夹爪空载且已张开至 95% 以上。')
    q[GRIPPER] = np.clip(q[GRIPPER], 0.0, 1.0)
    return q


def play(robot, start, parts, gain, stop):
    warned_joints = set()
    for recorded, initial, batch in streams(start, parts):
        if stop():
            return False
        robot.begin_trajectory(initial, np.zeros(14), gain, raw=recorded)
        try:
            deadline = time.monotonic()
            for part in batch:
                print(f'REPLAY {part.name}  {len(part.q)} 帧  {len(part.q) * DT:.2f} s', flush=True)
                for q, v, a in zip(part.q, part.v, part.a, strict=True):
                    time.sleep(max(0.0, deadline - time.monotonic()))
                    if stop():
                        return False
                    check_feedback(robot.feedback(), warned_joints)
                    if time.monotonic() - deadline >= DT:
                        raise RuntimeError('回放超出一个控制周期，停止发送')
                    if stop():
                        return False
                    robot.command_trajectory(q, v, a)
                    deadline += DT
            time.sleep(max(0.0, deadline - time.monotonic()))
        finally:
            robot.stop_trajectory()
    return not stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['preview', 'run', 'stop'])
    parser.add_argument('recording', type=Path, nargs='?')
    parser.add_argument('--speed', type=float, default=1.0)
    args = parser.parse_args()
    if args.mode == 'stop':
        STOP_FILE.parent.mkdir(parents=True, exist_ok=True)
        STOP_FILE.touch()
        print('已写入双从臂回放停止请求')
        return 0
    if args.recording is None:
        parser.error('需要指定录制文件或目录')
    cancelled = False

    def cancel(*_):
        nonlocal cancelled
        cancelled = True

    signal.signal(signal.SIGINT, cancel)
    signal.signal(signal.SIGTERM, cancel)
    started = time.time_ns()

    def stop():
        return cancelled or (STOP_FILE.exists() and STOP_FILE.stat().st_mtime_ns >= started)

    path = recording_path(args.recording)
    segments = load_recording(path)
    config = load_config(CONFIG_PATH)
    config['active_arms'] = 'both'
    limits = limits_from_config(config)
    bounds = sdk_bounds()
    parts = build(segments, limits, bounds, args.speed)
    first = segments[0].targets[0]
    preflight(first, parts, limits, bounds)
    print(f'文件 {path}')
    skipped = sum(curr.first - (prev.first + len(prev.targets)) for prev, curr in zip(segments, segments[1:]))
    gap_note = f'段间跳过 {skipped} 帧（{skipped * DT:.2f} 秒）'
    for seg in segments:
        print(f'  {seg.source}  原控制帧 {seg.first}–{seg.first + len(seg.targets) - 1}  {len(seg.targets)} 帧')
    warnings = []
    if args.speed == 1.0 and len(parts) > 1:
        max_joint = max(np.degrees(abs(curr.q[0] - prev.q[-1])[ARM].max()) for prev, curr in zip(parts, parts[1:]))
        max_grip = max(100 * abs(curr.q[0] - prev.q[-1])[GRIPPER].max() for prev, curr in zip(parts, parts[1:]))
        warnings.append(f'交接处最大关节步长 {max_joint:.2f}°，夹爪最大变化 {max_grip:.2f} 个百分点。')
    alert_frames = sum(seg.effort_alert_frames for seg in segments)
    if alert_frames:
        warnings.append(f'录制时共 {alert_frames} 帧出现反馈力矩超限。')
    print(f'回放指令 {sum(len(p.q) for p in parts)} 帧，预计 {sum(len(p.q) for p in parts) * DT:.2f} 秒。')
    print('起点关节角（度）', np.degrees(first[ARM]).round(2).reshape(2, 6).tolist(),
          '起点夹爪开度', first[GRIPPER].round(3).tolist(), flush=True)
    if args.mode == 'preview':
        print('PREVIEW_OK  仅离线校验，未连接设备。')
        return 0
    if stop():
        return 130
    panel = os.environ.get('YAM_DAGGER_UI') == '1'
    if panel:
        counts = {s: sum(len(seg.targets) for seg in segments if seg.source == s) for s in ACTIVE}
        summary = (f"策略 {counts['policy']} 帧 · 人工 {counts['human']} 帧 · "
                   f"原速 30 Hz · 约 {sum(counts.values()) * DT:.1f} 秒")
        emit_event('replay_ready', summary='　'.join([summary, gap_note, *warnings]))
    if input('' if panel else '输入 PLAY 开始实机回放，其他输入取消  ').strip() != 'PLAY' or stop():
        return 130
    from yam_dagger.hardware.daemon import RemoteYamPair
    with closing(RemoteYamPair(config, RUNS_DIR, control=True, timeout=0.5)) as robot:
        bounds = robot.joint_bounds()
        if args.speed == 1.0 and 'trajectory_raw_v1' not in robot.capabilities:
            raise RuntimeError('机械臂后台不支持原始指令回放，已退出。')
        live_limits = robot.planned_limits()
        if live_limits != limits:
            limits = live_limits
            parts = build(segments, limits, bounds, args.speed)
        start = start_pose(robot)
        route = [connect(start, first, 'approach', limits), *parts]
        preflight(start, route, limits, bounds)
        actual = start_pose(robot)
        if np.max(abs(actual[ARM] - start[ARM])) > np.deg2rad(1.0) or np.max(abs(actual[GRIPPER] - start[GRIPPER])) > 0.02:
            raise RuntimeError('预检期间从臂姿态已变化，请重新检查起点')
        gain = config['velocity_feedforward']
        if args.speed == 1.0 and segments[0].velocity_gain is not None:
            gain = segments[0].velocity_gain
        done = play(robot, start, route, gain, stop)
        print('回放完成，双从臂保持。' if done else '回放已停止，双从臂保持。', flush=True)
        if panel and done:
            emit_event('outcome', outcome='replayed')
        return 0 if done else 130


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (KeyboardInterrupt, EOFError):
        raise SystemExit(130)
    except Exception as exc:
        raise SystemExit(f'双从臂回放失败  {exc}')
