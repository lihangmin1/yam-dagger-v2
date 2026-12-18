"""Double-buffered /dev/shm RGB sharing (30 Hz raw for DAgger + 15 Hz JPEG for Web UI)."""
import io
import json
import os
from pathlib import Path
import struct
import tempfile
import threading
import time

from PIL import Image
import numpy as np

from yam_dagger.cameras.v4l2 import VideoCameras
from yam_dagger.paths import CAMERAS_PRESET

VIEWS = {'cam_high': '俯视', 'cam_left_wrist': '左腕', 'cam_right_wrist': '右腕'}
CAMERA_ENV = 'YAM_DAGGER_CAMERA_DIR'
FPS = 15
SHAPE = (480, 640, 3)
VERSION = struct.Struct('<Q')
HEADER = struct.Struct('<dQ')
SLOT = HEADER.size + 480 * 640 * 3
STALE = 1.0


class FrameWriter:
    """Write an inactive RGB slot in tmpfs, publishing its sequence number only when complete."""

    def __init__(self, path):
        self.file = path.open('x+b', buffering=0)
        self.fd = self.file.fileno()
        self.file.truncate(VERSION.size + SLOT * 2)
        self.number = 0

    def publish(self, name, rgb, meta):
        if rgb.shape != SHAPE or rgb.dtype != np.uint8 or not rgb.flags.c_contiguous:
            raise ValueError(f'{name}: unexpected RGB format')
        self.number += 1
        header = HEADER.pack(meta['received_monotonic'], meta['frame_number'])
        offset = VERSION.size + (self.number % 2) * SLOT
        if os.pwritev(self.fd, [header, memoryview(rgb).cast('B')], offset) != SLOT:
            raise OSError('相机共享帧写入不完整')
        os.pwrite(self.fd, VERSION.pack(self.number), 0)

    def invalidate(self):
        os.pwrite(self.fd, VERSION.pack(0), 0)


class SharedCameras:
    """Zero-JPEG 30 Hz RGB consumer reading from CameraHub's tmpfs directory."""

    def __init__(self, folder, specs):
        self.files = {}
        folder = Path(folder)
        if set(specs) != set(VIEWS) or specs != json.loads((folder / 'specs.json').read_text(encoding='utf-8')):
            raise ValueError('采集台和 DAgger 的相机配置不一致')
        try:
            for name in VIEWS:
                self.files[name] = (folder / name).open('rb', buffering=0)
            self.snapshot()
        except BaseException:
            self.close()
            raise

    @staticmethod
    def read(name, fd):
        for _ in range(3):
            before = os.pread(fd, VERSION.size, 0)
            number, = VERSION.unpack(before)
            if not number:
                raise RuntimeError(f'{name}: 相机画面不可用')
            data = os.pread(fd, SLOT, VERSION.size + (number % 2) * SLOT)
            if before != os.pread(fd, VERSION.size, 0):
                continue
            stamp, seq = HEADER.unpack_from(data)
            if not 0 <= time.monotonic() - stamp <= STALE:
                raise RuntimeError(f'{name}: no fresh RGB frame for over 1 s')
            rgb = np.frombuffer(data, np.uint8, offset=HEADER.size).reshape(SHAPE)
            return rgb, dict(received_monotonic=stamp, frame_number=seq,
                             frame_number_source='capture_reader', timestamp_domain='host_monotonic')
        raise RuntimeError(f'{name}: 无法取得完整相机帧')

    def snapshot(self):
        images, meta = {}, {}
        for name, fh in self.files.items():
            images[name], meta[name] = self.read(name, fh.fileno())
        return images, meta

    def close(self):
        for fh in self.files.values():
            fh.close()
        self.files.clear()


class CameraHub:
    def __init__(self, source=VideoCameras, *, preset=CAMERAS_PRESET, directory='/dev/shm'):
        self.specs = json.loads(Path(preset).read_text(encoding='utf-8'))
        self.source = source
        self.temp = tempfile.TemporaryDirectory(prefix='yam-cameras-', dir=directory)
        self.folder = Path(self.temp.name)
        (self.folder / 'specs.json').write_text(json.dumps(self.specs), encoding='utf-8')
        self.writers = {name: FrameWriter(self.folder / name) for name in VIEWS}
        self.lock = threading.Lock()
        self.frames = {}
        self.errors = {}
        self.active = threading.Event()
        self.stop = threading.Event()
        self.workers = [threading.Thread(target=self.run, args=(name,), daemon=True, name=name)
                        for name in VIEWS]
        for worker in self.workers:
            worker.start()

    def run(self, name):
        writer = self.writers[name]
        while not self.stop.is_set():
            if not self.active.wait(0.25) or self.stop.is_set():
                continue
            camera = None
            try:
                camera = self.source({name: self.specs[name]}, on_frame=writer.publish)
                last = None
                while self.active.is_set() and not self.stop.is_set():
                    started = time.monotonic()
                    images, metadata = camera.snapshot()
                    stamp = metadata[name]['received_monotonic']
                    if stamp != last:
                        buf = io.BytesIO()
                        Image.fromarray(images[name]).save(buf, format='JPEG', quality=76)
                        with self.lock:
                            self.frames[name] = stamp, buf.getvalue()
                            self.errors.pop(name, None)
                        last = stamp
                    self.stop.wait(max(0.0, started + 1.0 / FPS - time.monotonic()))
            except Exception as exc:
                with self.lock:
                    self.errors[name] = str(exc)[:240]
            finally:
                if camera is not None:
                    camera.close()
                writer.invalidate()
                with self.lock:
                    self.frames.pop(name, None)
            if self.active.is_set():
                self.stop.wait(2.0)

    def preview(self):
        with self.lock:
            now = time.monotonic()
            result = {}
            for name in VIEWS:
                stamp, jpeg = self.frames.get(name, (0.0, None))
                if jpeg and now - stamp <= STALE:
                    result[name] = (stamp, jpeg, '')
                else:
                    reason = self.errors.get(name, '画面已中断' if jpeg else '正在连接')
                    result[name] = (None, None, reason)
            return result

    def require_ready(self):
        missing = [VIEWS[name] for name, (_, jpeg, _) in self.preview().items() if jpeg is None]
        if missing:
            raise ValueError('请等待三路相机就绪，当前缺少' + '、'.join(missing) + '画面。')

    def close(self):
        self.stop.set()
        self.active.set()
        for worker in self.workers:
            worker.join()
        for writer in self.writers.values():
            writer.file.close()
        self.temp.cleanup()
