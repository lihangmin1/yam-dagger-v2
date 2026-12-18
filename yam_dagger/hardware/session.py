"""Exclusive hardware daemon session lock, status metadata, and FIFO paths."""
import fcntl
import hashlib
import json
import os
from pathlib import Path


class HardwareSession:
    def __init__(self, run_root, config, sim=False):
        identity = json.dumps([sim, sorted([config['left_channel'], config['right_channel']])])
        key = hashlib.sha256(identity.encode()).hexdigest()[:16]
        directory = Path(run_root) / '.control'
        directory.mkdir(parents=True, exist_ok=True)
        self.lock_path = directory / f'{key}.lock'
        self.status_path = directory / f'{key}.json'
        self.fifo_path = directory / f'{key}.requests'
        self.writer_lock_path = directory / f'{key}.writer.lock'
        self.start_lock_path = directory / f'{key}.start.lock'
        self.lock = None
        self.run = None
        self.state = {}

    def acquire(self, run):
        self.lock = self.lock_path.open('a')
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            self.lock.close()
            self.lock = None
            raise RuntimeError('已有程序占用机械臂，请先释放后再启动。') from exc
        self.run = Path(run).resolve()
        self.state = {'pid': os.getpid(), 'run_directory': str(self.run)}
        self.update('connecting')

    def update(self, status):
        self.state['status'] = status
        tmp = self.status_path.with_suffix(f'.{os.getpid()}.tmp')
        tmp.write_text(json.dumps(self.state, indent=2) + '\n', encoding='utf-8')
        tmp.replace(self.status_path)

    def release_requested(self):
        return self.run is not None and (self.run / 'release.request').exists()

    def active_state(self):
        with self.lock_path.open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                if self.status_path.exists():
                    return json.loads(self.status_path.read_text(encoding='utf-8'))
                return {'status': 'connecting'}
        return None

    def response_path(self, token):
        if len(token) != 32 or any(c not in '0123456789abcdef' for c in token):
            raise ValueError('Invalid local client identifier')
        return self.fifo_path.with_name(f'{self.fifo_path.name}.{token}.reply')

    def request_release(self):
        with self.lock_path.open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                state = json.loads(self.status_path.read_text(encoding='utf-8'))
                run = Path(state['run_directory'])
                tmp = run / f'release.{os.getpid()}.tmp'
                tmp.write_text('explicit client release\n', encoding='utf-8')
                tmp.replace(run / 'release.request')
                return state
        raise RuntimeError('当前没有正在运行的机械臂后台。')

    def close(self):
        if self.lock is not None:
            fcntl.flock(self.lock, fcntl.LOCK_UN)
            self.lock.close()
            self.lock = None
