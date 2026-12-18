"""30 Hz 640x480 RGB camera readers (V4L2 via FFmpeg, or RealSense fallback)."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time

import numpy as np

from yam_dagger.paths import TRAINING_VENV


class VideoCameras:
    """Capture 640x480 30 Hz RGB streams from Linux V4L2 device nodes using FFmpeg."""

    def __init__(self, specs, *, on_frame=None):
        self.sources = []
        self.on_frame = on_frame
        self.frames = {}
        self.errors = {}
        self.lock = threading.Lock()
        self.stop = threading.Event()
        binaries = sorted((TRAINING_VENV / 'lib').glob(
            'python*/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-*'))
        ffmpeg = str(binaries[0]) if binaries else shutil.which('ffmpeg')
        if not ffmpeg:
            raise RuntimeError('V4L2 相机录制需要 FFmpeg 可执行文件')
        try:
            for name, spec in specs.items():
                node = Path(spec['device'])
                if not node.exists():
                    raise RuntimeError(f'{name}: 缺少设备节点 {node} (serial {spec["serial"]})')
                if not os.access(node, os.R_OK | os.W_OK):
                    raise PermissionError(f'{name}: 无权限读写 {node} ({node.resolve()})')
                log = tempfile.TemporaryFile()
                command = [ffmpeg, '-nostdin', '-hide_banner', '-loglevel', 'error', '-f', 'v4l2',
                           '-input_format', 'yuyv422', '-framerate', '30', '-video_size', '640x480',
                           '-i', str(node), '-threads', '1', '-pix_fmt', 'rgb24', '-f', 'rawvideo', 'pipe:1']
                try:
                    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=log)
                except BaseException:
                    log.close()
                    raise
                thread = threading.Thread(target=self._read, args=(name, node, process, log), daemon=True)
                self.sources.append((process, log, thread))
                thread.start()
            deadline = time.monotonic() + 10.0
            while True:
                with self.lock:
                    self._check()
                    waiting = sorted(specs.keys() - self.frames.keys())
                if not waiting:
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError(f'等待相机首帧超时：{waiting}')
                time.sleep(0.02)
        except BaseException:
            self.close()
            raise

    def _read(self, name, node, process, log):
        sequence = 0
        try:
            while not self.stop.is_set():
                data = process.stdout.read(640 * 480 * 3)
                if len(data) != 640 * 480 * 3:
                    log.seek(0)
                    raise RuntimeError(f'{node}: {log.read().decode(errors="replace").strip() or "stream ended"}')
                rgb = np.frombuffer(data, dtype=np.uint8).reshape(480, 640, 3)
                meta = dict(received_monotonic=time.monotonic(), frame_number=sequence,
                            frame_number_source='capture_reader', timestamp_domain='host_monotonic')
                with self.lock:
                    self.frames[name] = rgb, meta
                if self.on_frame is not None:
                    self.on_frame(name, rgb, meta)
                sequence += 1
        except Exception as exc:
            if not self.stop.is_set():
                with self.lock:
                    self.errors[name] = str(exc)

    def _check(self):
        if self.errors:
            raise RuntimeError(f'V4L2 相机读取失败: {self.errors}')

    def snapshot(self):
        with self.lock:
            self._check()
            now = time.monotonic()
            for name, (_, meta) in self.frames.items():
                if now - meta['received_monotonic'] > 1.0:
                    raise RuntimeError(f'{name}: 超过 1 秒未收到新 RGB 帧')
            return ({k: f for k, (f, _) in self.frames.items()},
                    {k: dict(m) for k, (_, m) in self.frames.items()})

    def close(self):
        self.stop.set()
        for process, _, _ in self.sources:
            if process.poll() is None:
                process.terminate()
        for process, log, thread in self.sources:
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            thread.join()
            process.stdout.close()
            log.close()


class RealSenseCameras:
    """Direct pyrealsense2 RGB reader (used when specs omit V4L2 'device')."""

    def __init__(self, configs):
        import pyrealsense2 as rs
        self.pipelines, self.threads = [], []
        self.frames, self.errors = {}, {}
        self.lock = threading.Lock()
        self.stop = threading.Event()
        try:
            for name, spec in configs.items():
                pipeline = rs.pipeline()
                cfg = rs.config()
                cfg.enable_device(spec['serial'])
                cfg.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 30)
                profile = pipeline.start(cfg)
                self.pipelines.append(pipeline)
                for sensor in profile.get_device().query_sensors():
                    if not any(p.stream_type() == rs.stream.color for p in sensor.get_stream_profiles()):
                        continue
                    if sensor.supports(rs.option.enable_auto_exposure):
                        sensor.set_option(rs.option.enable_auto_exposure, float(spec['auto_exposure']))
                    if not spec['auto_exposure']:
                        for key, option in [('exposure_us', rs.option.exposure), ('gain', rs.option.gain)]:
                            if key in spec and sensor.supports(option):
                                sensor.set_option(option, spec[key])
                thread = threading.Thread(target=self._capture, args=(name, pipeline), daemon=True)
                thread.start()
                self.threads.append(thread)
            deadline = time.monotonic() + 10.0
            while True:
                with self.lock:
                    ready = len(self.frames) == len(configs)
                    error = dict(self.errors)
                if error:
                    raise RuntimeError(f'Camera capture failed: {error}')
                if ready:
                    break
                if time.monotonic() > deadline:
                    raise TimeoutError('Waiting for the three camera streams')
                time.sleep(0.02)
        except BaseException:
            self.close()
            raise

    def _capture(self, name, pipeline):
        while not self.stop.is_set():
            try:
                frame = pipeline.wait_for_frames(1000).get_color_frame()
                if not frame:
                    continue
                rgb = np.asanyarray(frame.get_data()).copy()
                if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
                    raise ValueError(f'{name}: unexpected RGB shape or dtype')
                metadata = {'received_monotonic': time.monotonic(),
                            'device_timestamp_ms': frame.get_timestamp(),
                            'timestamp_domain': str(frame.get_frame_timestamp_domain()),
                            'frame_number': frame.get_frame_number()}
                with self.lock:
                    self.frames[name] = (rgb, metadata)
            except Exception as exc:
                if not self.stop.is_set():
                    with self.lock:
                        self.errors[name] = repr(exc)
                return

    def snapshot(self):
        with self.lock:
            if self.errors:
                raise RuntimeError(f'Camera capture failed: {self.errors}')
            return ({k: v[0].copy() for k, v in self.frames.items()},
                    {k: dict(v[1]) for k, v in self.frames.items()})

    def close(self):
        self.stop.set()
        for pipeline in self.pipelines:
            try:
                pipeline.stop()
            except RuntimeError:
                pass
        for thread in self.threads:
            thread.join(timeout=2)
        self.pipelines.clear()


def recording_cameras(specs):
    if not specs:
        raise ValueError('Empty recording camera configuration')
    if all('device' in spec for spec in specs.values()):
        return VideoCameras(specs)
    if any('device' in spec for spec in specs.values()):
        raise ValueError('Use one camera backend for all recording streams')
    return RealSenseCameras(specs)
