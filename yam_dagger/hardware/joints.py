"""Read-only follower joint telemetry ring buffer (32 KiB mmap). No CAN access."""
from collections import deque
import json
import math
import mmap
from pathlib import Path
import struct
import threading
import time

from yam_dagger.hardware.session import HardwareSession
from yam_dagger.paths import CONFIG_PATH, RUNS_DIR, load_config

WINDOW = 10.0
CAPABILITY = 'joint_history_v1'
FILE = 'joint_history.bin'
SLOTS = 512
SAMPLE = struct.Struct('<d12fd')  # Repeated monotonic stamp detects concurrent overwrites.
SIZE = SAMPLE.size * SLOTS


def arm_angles(q):
    if len(q) != 14:
        raise ValueError('Expected 14 joint and gripper coordinates')
    return (*q[:6], *q[7:13])


class JointPublisher:
    """One writer per hardware session; display failures never disrupt robot control."""

    def __init__(self, run):
        self.buffer = None
        self.index = 0
        try:
            with (Path(run) / FILE).open('a+b') as fh:
                fh.truncate(SIZE)
                self.buffer = mmap.mmap(fh.fileno(), SIZE)
        except (ValueError, OSError):
            pass

    def publish(self, stamp, position):
        if self.buffer is None:
            return
        try:
            offset = self.index * SAMPLE.size
            self.buffer[offset:offset + SAMPLE.size] = SAMPLE.pack(stamp, *arm_angles(position), stamp)
            self.index = (self.index + 1) % SLOTS
        except (TypeError, ValueError, OSError, OverflowError, struct.error):
            self.close()

    def close(self):
        if self.buffer is not None:
            self.buffer.close()
            self.buffer = None


class JointFeed:
    """Read-only telemetry feed for the Web UI joint trace plots."""

    def __init__(self, run_root=RUNS_DIR, config_path=CONFIG_PATH):
        config = load_config(config_path)
        self.status = HardwareSession(run_root, config, sim=False).status_path
        self.run = None
        self.slow = deque(maxlen=16)
        self.lock = threading.Lock()

    def snapshot(self, after=0.0):
        with self.lock:
            now = time.monotonic()
            try:
                state = json.loads(self.status.read_text(encoding='utf-8'))
                if (state.get('role') != 'hardware_daemon' or state.get('sim') is not False
                        or state.get('status') != 'ready'):
                    raise ValueError
                run = Path(state['run_directory'])
                if run != self.run:
                    self.slow.clear()
                    self.run = run
                samples = self._read(run, state['pid'], now)
            except (KeyError, TypeError, ValueError, OSError, AttributeError):
                samples = []
            latest = samples[-1][0] if samples else None
            mode = 'offline'
            if latest is not None and now - latest < 1.6:
                mode = 'live' if len(samples) > 1 and latest - samples[-2][0] < 0.35 and now - latest < 0.5 else 'snapshot'
            points = [[stamp, *(round(math.degrees(x), 2) for x in angles)]
                      for stamp, angles in samples if stamp > after]
            return dict(now=now, mode=mode, points=points, session=self.run.name if self.run else '')

    def _read(self, run, pid, now):
        rows = {}
        try:
            data = (run / FILE).read_bytes()
            if len(data) == SIZE:
                for stamp, *q, end in SAMPLE.iter_unpack(data):
                    if stamp == end and 0 < stamp <= now and now - stamp <= WINDOW and all(map(math.isfinite, q)):
                        rows[stamp] = q
        except OSError:
            pass
        if not rows or now - max(rows) > 0.35:
            try:
                fb = json.loads((run / 'feedback.json').read_text(encoding='utf-8'))
                stamp = fb['monotonic']
                q = arm_angles(fb['feedback']['position'])
                if (fb['pid'] == pid and now - WINDOW <= stamp <= now and all(map(math.isfinite, q))
                        and (not self.slow or self.slow[-1][0] < stamp)):
                    self.slow.append((stamp, q))
            except (OSError, KeyError, TypeError, ValueError):
                pass
        rows.update((t, q) for t, q in self.slow if now - WINDOW <= t <= now)
        return sorted(rows.items())
