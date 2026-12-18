"""Active-only 30 Hz bimanual MCAP writer (supports direct-takeover idle trimming)."""
import base64
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import io
import json
import time

from mcap.writer import CompressionType, Writer
from PIL import Image

from yam_dagger.capture import idle_trim
from yam_dagger.paths import encode_json


def _json_bytes(value):
    return json.dumps(value, default=encode_json, separators=(',', ':'), allow_nan=False).encode()


class McapRecorder:
    """Write policy and human trajectory rows + 320x240 JPEG camera frames on a worker thread."""

    def __init__(self, path, cameras, serial, *, metadata=None,
                 trim_human_idle=False, allow_gripper_trigger=False):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.partial = path.with_suffix('.mcap.partial')
        if path.exists():
            raise FileExistsError(path)
        self.human_start = (idle_trim.HumanMotionStart(allow_gripper_trigger=allow_gripper_trigger)
                            if trim_human_idle else None)
        self.control_ticks = 0
        self.human_input_ticks = 0
        self.ticks = 0
        self.human_ticks = 0
        self._prefix = []
        self._written = 0
        self.idle_cuts = []
        self.stream = self.partial.open('xb')
        try:
            self.writer = Writer(self.stream, compression=CompressionType.NONE)
            self.writer.start()
            traj_schema = self.writer.register_schema(
                'TeleopTrajectory', 'jsonschema', _json_bytes({'type': 'object'}))
            self.trajectory = self.writer.register_channel('/dual/trajectory', 'json', traj_schema)
            stamp = {'type': 'object', 'properties': {'sec': {'type': 'integer'}, 'nsec': {'type': 'integer'}}}
            img_schema = self.writer.register_schema('foxglove.CompressedImage', 'jsonschema', _json_bytes({
                'type': 'object', 'properties': {'timestamp': stamp, 'frame_id': {'type': 'string'},
                'format': {'type': 'string'}, 'data': {'type': 'string', 'contentEncoding': 'base64'}}}))
            self.images = {name: self.writer.register_channel(f'/camera/{name}/compressed', 'json', img_schema)
                           for name in cameras}
            if metadata:
                self.writer.add_metadata('rtc_intervention', metadata)
            self.writer.add_metadata('teleop', {
                'leader_serial': serial,
                'control_hz': '30',
                'joint_units': 'rad, rad/s, rad/s^2',
                'gripper': '0=closed, 1=open',
                'cameras': json.dumps(cameras),
                'image_size': '320x240',
                'timing': 'Log time is the control tick. Image publish time is host frame receipt. '
                          'Trajectory times are host monotonic seconds.',
            })
            self.clock_offset = time.time_ns() - time.monotonic_ns()
            self.pending = deque()
            self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix='dagger-mcap')
        except BaseException:
            self.stream.close()
            raise

    def ready(self):
        while self.pending and self.pending[0].done():
            self.pending[0].result()
            self.pending.popleft()
        if len(self.pending) >= 30:
            raise RuntimeError('MCAP 写盘滞后超过 1 秒，停止采集')

    def record(self, row, frames, metadata):
        control_tick = self.control_ticks
        self.control_ticks += 1
        source = row['control_source']
        if self.human_start is not None and source != 'human':
            self.human_start.reset()
        if source in ('transition', 'paused'):
            return None
        if source not in ('policy', 'human'):
            raise ValueError(f'Unknown DAgger control source: {source}')
        if frames.keys() != self.images.keys() or metadata.keys() != self.images.keys():
            raise RuntimeError('Missing configured camera in DAgger recording')
        entry = dict(row, control_tick=control_tick)
        first_saved = None
        if self.human_start is not None and source == 'human':
            self.human_input_ticks += 1
            if entry.get('takeover_by_pedal') and not self.human_start.started:
                if not self.human_start.accept(entry):
                    return None
                first_saved = control_tick
        self.pending.append(self.worker.submit(self._write, entry, frames, metadata, first_saved is not None))
        self.ticks += 1
        if entry.get('intervention'):
            self.human_ticks += 1
        return first_saved

    def _write(self, row, frames, metadata, start_pedal):
        if self._prefix and (start_pedal or not row.get('takeover_by_pedal')
                             or row['control_tick'] != self._prefix[-1][0]['control_tick'] + 1):
            self._flush_prefix()
        tick_ns = self.clock_offset + round(row['time'] * 1e9)
        images = []
        for name, channel in self.images.items():
            capture_ns = self.clock_offset + round(metadata[name]['received_monotonic'] * 1e9)
            sec, nsec = divmod(capture_ns, 10**9)
            jpeg = io.BytesIO()
            Image.fromarray(frames[name]).resize((320, 240), Image.Resampling.BILINEAR).save(
                jpeg, format='JPEG', quality=90)
            image = dict(timestamp=dict(sec=sec, nsec=nsec), frame_id=name, format='jpeg',
                         data=base64.b64encode(jpeg.getbuffer()).decode('ascii'))
            images.append((channel, _json_bytes(image), capture_ns))
        sample = (dict(row, cameras=metadata), tick_ns, images)
        if start_pedal or self._prefix:
            self._prefix.append(sample)
            n = len(self._prefix)
            if n >= idle_trim.MAX_FRAMES:
                self._flush_prefix()
            elif n >= idle_trim.SEARCH_FRAMES + idle_trim.MIN_IDLE_FRAMES - 1 and n % 15 == 0:
                self._flush_prefix(wait_for_motion=True)
        else:
            self._commit(*sample)

    def _flush_prefix(self, *, wait_for_motion=False, trim=True):
        if not self._prefix:
            return
        rows = [s[0] for s in self._prefix]
        span = idle_trim.idle_span(rows) if trim else None
        if wait_for_motion and span is not None and span[1] == len(rows):
            return
        cut = idle_trim.idle_cut(rows, span)
        if cut is not None:
            self.idle_cuts.append(dict(first=rows[cut.start]['control_tick'],
                                       last=rows[cut.stop - 1]['control_tick'],
                                       frames=cut.stop - cut.start))
            del self._prefix[cut]
        for sample in self._prefix:
            self._commit(*sample)
        self._prefix.clear()

    def _commit(self, row, tick_ns, images):
        seq = self._written
        for channel, data, capture_ns in images:
            self.writer.add_message(channel, tick_ns, data, capture_ns, sequence=seq)
        self.writer.add_message(
            self.trajectory, tick_ns, _json_bytes(dict(row, tick=seq)),
            tick_ns, sequence=seq,
        )
        self._written += 1

    def discard(self):
        self.worker.shutdown(wait=True, cancel_futures=True)
        self._prefix.clear()
        self.stream.close()
        self.partial.unlink()

    def close(self, status, publish=True):
        self.worker.shutdown(wait=True)
        try:
            for future in self.pending:
                future.result()
            self._flush_prefix(trim=publish)
            trimmed = sum(cut['frames'] for cut in self.idle_cuts)
            if self._written != self.ticks - trimmed:
                raise RuntimeError('MCAP frame count mismatch after pedal idle filtering')
            self.ticks = self._written
            self.human_ticks -= trimmed
            result = {'status': status, 'ticks': str(self.ticks)}
            if self.human_start is not None:
                result['skipped_human_ticks'] = str(self.human_input_ticks - self.human_ticks)
                result['trimmed_idle_ticks'] = str(trimmed)
                result['pedal_idle_cuts'] = json.dumps(self.idle_cuts)
            self.writer.add_metadata('result', result)
            self.writer.finish()
        finally:
            self.stream.close()
        if publish:
            self.partial.rename(self.path)
