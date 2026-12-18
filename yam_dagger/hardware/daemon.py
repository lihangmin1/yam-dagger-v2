"""Detached hardware daemon and local FIFO client (RemoteYamPair)."""
import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import select
import signal
import stat
import subprocess
import sys
import time
import uuid

import numpy as np

from yam_dagger.hardware.joints import CAPABILITY as JOINT_HISTORY, JointPublisher
from yam_dagger.hardware.session import HardwareSession
from yam_dagger.hardware.trajectory import TrajectoryStream, limits_from_config
from yam_dagger.hardware.yam import YamPair
from yam_dagger.paths import CONFIG_PATH, ROOT, RUNS_DIR, encode_json, load_config


def feedback_arrays(value):
    for key in ('position', 'velocity', 'effort'):
        value[key] = np.asarray(value[key], dtype=float)
    return value


def ensure_daemon(config_path=CONFIG_PATH, run_root=RUNS_DIR, sim=False, timeout=120):
    config_path, run_root = Path(config_path).resolve(), Path(run_root).resolve()
    config = load_config(config_path)
    session = HardwareSession(run_root, config, sim)
    with session.start_lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = session.active_state()
        if state and state.get('role') != 'hardware_daemon':
            raise RuntimeError('已有其他程序占用机械臂，请先释放。')
        if state and state.get('status') == 'ready':
            return state
        process = None
        if state is None:
            run = run_root / ('hardware_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
            run.mkdir(parents=True)
            command = [sys.executable, '-m', 'yam_dagger.hardware.daemon', '_serve',
                       '--config', str(config_path), '--run-root', str(run_root), '--directory', str(run)]
            if sim:
                command.append('--sim')
            with (run / 'daemon.log').open('ab', buffering=0) as log:
                process = subprocess.Popen(
                    command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                    start_new_session=True, close_fds=True, cwd=ROOT,
                    env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'},
                )
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            state = session.active_state()
            if state and state.get('role') == 'hardware_daemon' and state.get('status') == 'ready':
                return state
            if process is not None and process.poll() is not None:
                raise RuntimeError(f'机械臂后台启动失败，请查看 {run}/daemon.log')
            time.sleep(0.05)
        raise TimeoutError('等待机械臂后台就绪超时，请检查 daemon.log。')


class RemoteYamPair(YamPair):
    """FIFO client for the detached hardware daemon; closing detaches without releasing torque."""

    def __init__(self, config, run_root=RUNS_DIR, *, sim=False, control=True, timeout=3.0):
        self.session = HardwareSession(run_root, config, sim)
        self.active_arms = config.get('active_arms', 'both')
        self.timeout = timeout
        self.token = uuid.uuid4().hex
        self.reply_path = self.session.response_path(self.token)
        self.reply_fd = self.request_fd = None
        self.writer_lock = None
        self.buffer = b''
        self.sequence = 0
        self.trajectory_active = False
        self.trajectory_sequence = 0
        self.trajectory_config = limits_from_config(config)
        state = self.session.active_state()
        if not state or state.get('role') != 'hardware_daemon' or state.get('status') != 'ready':
            raise RuntimeError('机械臂后台未就绪，请先运行 bash launch.sh hardware start')
        try:
            if control:
                self.writer_lock = self.session.writer_lock_path.open('a')
                try:
                    fcntl.flock(self.writer_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    raise RuntimeError('另一个客户端正在控制机械臂。') from exc
            os.mkfifo(self.reply_path, 0o600)
            self.reply_fd = os.open(self.reply_path, os.O_RDWR | os.O_NONBLOCK)
            self.request_fd = os.open(self.session.fifo_path, os.O_WRONLY | os.O_NONBLOCK)
            hello = self._rpc('attach' if control else 'info')
            self.info = hello['info']
            self.daemon_pid = hello['pid']
            self.initial = np.asarray(hello['feedback']['position'], dtype=float)
            self.last_target = np.asarray(hello['last_target'], dtype=float)
            self.capabilities = hello.get('capabilities', [])
            self.daemon_trajectory_config = hello.get('trajectory')
        except BaseException:
            self.close()
            raise

    def _rpc(self, operation, **values):
        self.sequence += 1
        request = {'op': operation, 'token': self.token, 'sequence': self.sequence, **values}
        data = (json.dumps(request, default=encode_json, allow_nan=False) + '\n').encode()
        if len(data) > os.fpathconf(self.request_fd, 'PC_PIPE_BUF'):
            raise ValueError('Local command exceeds atomic pipe buffer size')
        deadline = time.monotonic() + self.timeout
        while True:
            try:
                if os.write(self.request_fd, data) != len(data):
                    raise RuntimeError('Incomplete local command write')
                break
            except BlockingIOError:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not select.select([], [self.request_fd], [], remaining)[1]:
                    raise TimeoutError('Hardware command pipe is busy')
        while True:
            if b'\n' in self.buffer:
                line, self.buffer = self.buffer.split(b'\n', 1)
                result = json.loads(line)
                if result['sequence'] != self.sequence:
                    continue
                if 'error' in result:
                    raise RuntimeError(result['error'])
                return result['value']
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([self.reply_fd], [], [], remaining)[0]:
                raise TimeoutError('Hardware daemon did not respond')
            self.buffer += os.read(self.reply_fd, 65536)
            if len(self.buffer) > 1024 * 1024:
                raise ValueError('Hardware response too large')

    def feedback(self):
        return feedback_arrays(self._rpc('feedback'))

    def planned_limits(self):
        current = self.daemon_trajectory_config
        wanted = self.trajectory_config
        if current != wanted:
            if (not isinstance(current, dict) or 'max_velocity' not in current or
                    current != dict(wanted, max_velocity=current['max_velocity']) or
                    limits_from_config({'trajectory': current}) != current or
                    np.any(np.asarray(current['max_velocity']) > wanted['max_velocity'])):
                raise RuntimeError('机械臂后台与客户端轨迹限值不一致，请核对配置。')
            self.trajectory_config = current
        return self.trajectory_config

    def command(self, target):
        target = np.asarray(target, dtype=float)
        if target.shape != (14,) or not np.isfinite(target).all():
            raise ValueError('Expected one finite 14-dimensional command')
        result = self._rpc('command', target=target)
        self.last_target = np.asarray(result['last_target'], dtype=float)
        return result['timings']

    def begin_trajectory(self, position, velocity, gain=1.0, raw=False):
        if raw and 'trajectory_raw_v1' not in self.capabilities:
            raise RuntimeError('机械臂后台不支持原始指令回放，请重启后台。')
        if 'trajectory_state_v1' not in self.capabilities:
            raise RuntimeError('机械臂后台不支持规划轨迹协议，请重启后台。')
        if self.daemon_trajectory_config != self.trajectory_config:
            raise RuntimeError('机械臂后台与客户端轨迹限值不一致。')
        options = {'raw': True} if raw else {}
        self._rpc('trajectory_begin', position=position, velocity=velocity, gain=gain, **options)
        self.trajectory_sequence = 0
        self.trajectory_active = True

    def command_trajectory(self, position, velocity, acceleration):
        result = self._rpc('trajectory_command', position=position, velocity=velocity,
                           acceleration=acceleration, reference_sequence=self.trajectory_sequence)
        self.trajectory_sequence += 1
        self.last_target = np.asarray(result['last_target'], dtype=float)
        return result['timings']

    def stop_trajectory(self):
        if not self.trajectory_active:
            return None
        result = self._rpc('trajectory_stop')
        deadline = time.monotonic() + 10.0
        while result['phase'] not in ('held', 'idle'):
            if time.monotonic() >= deadline:
                raise TimeoutError('等待机械臂后台制动超时')
            time.sleep(1.0 / 30.0)
            result = self._rpc('trajectory_status')
        self.trajectory_active = False
        if result['position'] is not None:
            self.last_target = np.asarray(result['position'], dtype=float)
        return result

    def close(self):
        try:
            self.stop_trajectory()
        finally:
            self._detach()

    def _detach(self):
        for name in ('request_fd', 'reply_fd'):
            fd = getattr(self, name, None)
            if fd is not None:
                os.close(fd)
                setattr(self, name, None)
        if self.reply_path.exists():
            self.reply_path.unlink()
        if self.writer_lock is not None:
            fcntl.flock(self.writer_lock, fcntl.LOCK_UN)
            self.writer_lock.close()
            self.writer_lock = None


def _reply(session, request, value=None, error=None):
    path = session.response_path(request['token'])
    result = {'sequence': request['sequence']}
    result.update(error=error) if error is not None else result.update(value=value)
    data = (json.dumps(result, default=encode_json, allow_nan=False) + '\n').encode()
    fd = None
    try:
        fd = os.open(path, os.O_WRONLY | os.O_NONBLOCK)
        deadline = time.monotonic() + 0.2
        while data:
            try:
                data = data[os.write(fd, data):]
            except BlockingIOError:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not select.select([], [fd], [], remaining)[1]:
                    return
    except (FileNotFoundError, BrokenPipeError, OSError):
        pass
    finally:
        if fd is not None:
            os.close(fd)


def serve(config_path, run_root, run, sim):
    config = load_config(config_path)
    session = HardwareSession(run_root, config, sim)
    session.acquire(run)
    session.state.update(role='hardware_daemon', protocol='local_fifo_v2', sim=sim,
                         config_path=str(Path(config_path).resolve()))
    session.update('connecting')
    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    robot = fd = owner = joints = None
    try:
        if session.fifo_path.exists():
            if not stat.S_ISFIFO(session.fifo_path.stat().st_mode):
                raise RuntimeError('Unexpected file at hardware FIFO path')
            session.fifo_path.unlink()
        os.mkfifo(session.fifo_path, 0o600)
        fd = os.open(session.fifo_path, os.O_RDWR | os.O_NONBLOCK)
        robot = YamPair(config, sim=sim)
        robot.hold()
        capabilities = ['trajectory_state_v1', 'trajectory_raw_v1']
        joints = JointPublisher(run)
        if joints.buffer is not None:
            capabilities.append(JOINT_HISTORY)
        motion = TrajectoryStream(robot.command, limits_from_config(config), robot.joint_bounds())
        session.update('ready')
        print('HARDWARE_READY ' + json.dumps(session.state), flush=True)
        buffer = b''
        next_feedback = next_saved = 0.0
        while not stopping and not session.release_requested():
            now = time.monotonic()
            motion.tick(now)
            timeout = max(0.0, min(1.0 / 30.0, next_feedback - now))
            if select.select([fd], [], [], timeout)[0]:
                buffer += os.read(fd, 65536)
            while b'\n' in buffer:
                line, buffer = buffer.split(b'\n', 1)
                request = None
                try:
                    request = json.loads(line)
                    session.response_path(request['token'])
                    op = request['op']
                    if op in ('info', 'attach'):
                        if op == 'attach':
                            if motion.phase in ('streaming', 'braking'):
                                motion.stop(time.monotonic(), 'new_client')
                                raise RuntimeError('Previous stream is stopping; attach again after it finishes')
                            if motion.phase == 'armed':
                                motion.stop(time.monotonic(), 'new_client')
                            owner = request['token']
                        value = {'pid': os.getpid(), 'info': robot.info, 'feedback': robot.feedback(),
                                 'last_target': robot.last_target, 'capabilities': capabilities,
                                 'trajectory': motion.planner.limits}
                    elif op == 'feedback':
                        value = robot.feedback()
                    elif op == 'command':
                        if owner != request['token']:
                            raise RuntimeError('Client does not own the command stream')
                        if motion.phase not in ('idle', 'held'):
                            raise RuntimeError('Stop planned stream before issuing direct positions')
                        timings = robot.command(request['target'])
                        value = {'timings': timings, 'last_target': robot.last_target}
                    elif op.startswith('trajectory_'):
                        if owner != request['token']:
                            raise RuntimeError('Client does not own the command stream')
                        if op == 'trajectory_begin':
                            motion.begin(request['position'], request['velocity'], request['gain'],
                                         raw=bool(request.get('raw', False)))
                            value = motion.status()
                        elif op == 'trajectory_command':
                            motion.tick(time.monotonic())
                            timings = motion.submit(request['position'], request['velocity'],
                                                    request['acceleration'], request['reference_sequence'],
                                                    time.monotonic())
                            value = {'timings': timings, 'last_target': robot.last_target}
                        elif op == 'trajectory_stop':
                            motion.stop(time.monotonic())
                            value = motion.status()
                        elif op == 'trajectory_status':
                            value = motion.status()
                        else:
                            raise ValueError(f'Unknown hardware operation: {op}')
                    else:
                        raise ValueError(f'Unknown hardware operation: {op}')
                    _reply(session, request, value=value)
                except Exception as exc:
                    if (request is not None and request.get('token') == owner
                            and request.get('op') in ('trajectory_command', 'trajectory_begin')):
                        motion.stop(time.monotonic(), 'command_error')
                    if request is not None:
                        try:
                            _reply(session, request, error=repr(exc))
                        except (KeyError, ValueError, TypeError):
                            pass
            if len(buffer) > 65536:
                buffer = b''
            now = time.monotonic()
            if now >= next_feedback:
                record = {'monotonic': now, 'last_target': robot.last_target.copy(),
                          'pid': os.getpid(), 'trajectory': motion.status()}
                try:
                    record['feedback'] = robot.feedback()
                    joints.publish(now, record['feedback']['position'])
                except Exception as exc:
                    record['feedback_error'] = repr(exc)
                next_feedback = now + 1.0 / 30.0
                if now >= next_saved:
                    try:
                        tmp = Path(run) / 'feedback.tmp'
                        tmp.write_text(json.dumps(record, default=encode_json) + '\n', encoding='utf-8')
                        tmp.replace(Path(run) / 'feedback.json')
                    except OSError as exc:
                        print('Feedback logging failed: ' + repr(exc), flush=True)
                    next_saved = now + 1.0
    except BaseException as exc:
        session.state['error'] = repr(exc)
        session.update('failed')
        raise
    finally:
        if joints is not None:
            joints.close()
        if robot is not None:
            robot.close()
        if fd is not None:
            os.close(fd)
        if session.fifo_path.exists():
            session.fifo_path.unlink()
        if session.state.get('status') != 'failed':
            session.update('released')
        session.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['start', 'status', 'release', '_serve'])
    parser.add_argument('--config', type=Path, default=CONFIG_PATH)
    parser.add_argument('--run-root', type=Path, default=RUNS_DIR)
    parser.add_argument('--directory', type=Path)
    parser.add_argument('--sim', action='store_true')
    args = parser.parse_args()
    config = load_config(args.config)
    session = HardwareSession(args.run_root, config, args.sim)
    if args.mode == '_serve':
        serve(args.config, args.run_root, args.directory, args.sim)
    elif args.mode == 'start':
        print('HARDWARE_READY ' + json.dumps(ensure_daemon(args.config, args.run_root, args.sim)), flush=True)
    elif args.mode == 'status':
        print(json.dumps(session.active_state() or {'status': 'not_running'}, indent=2))
    elif args.mode == 'release':
        if session.active_state() is None:
            print('机械臂后台未运行，无需释放。')
            return 0
        session.request_release()
        deadline = time.monotonic() + 15.0
        while session.active_state() is not None and time.monotonic() < deadline:
            time.sleep(0.05)
        if session.active_state() is not None:
            raise TimeoutError('已发送释放请求，但机械臂后台尚未退出。')
        print('HARDWARE_RELEASED', flush=True)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as exc:
        print('Hardware error: ' + str(exc), file=sys.stderr, flush=True)
        raise SystemExit(2)
