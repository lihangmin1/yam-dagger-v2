"""Left Active GELLO (Dynamixel) position control and optional gravity-current hand guiding."""
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import fcntl
import glob
import json
from pathlib import Path
import threading
import time

import numpy as np

from yam_dagger.leaders.handoff import (
    BIMANUAL_ALIGN_DEG,
    BIMANUAL_SETTLE_DEG_S,
    COUNT_RAD,
    MAX_DEFLECTION,
    SPEED,
    TIMEOUT,
    PauseApproach,
)
from yam_dagger.paths import ROOT

IDS = (1, 2, 3, 4, 5, 6, 7)
ARM_IDS = IDS[:6]
ZERO = (0,) * 6
HARDWARE_ALERT = 0x80
ACTIVE_MODELS = {1: 1220, 2: 1030, 3: 1030, 4: 1220, 5: 1220, 6: 1220, 7: 1220}
MA_PER_COUNT = {1190: 1.0, 1200: 1.0, 1210: 1.0, 1220: 1.0, 1230: 1.0, 1240: 1.0, 1030: 2.69}
VELOCITY_RAD_S_PER_COUNT = 0.229 * (2.0 * np.pi / 60.0)
SERVO_MA_PER_DEG = np.array([35.91, 192.15, 184.53, 35.16, 32.16, 35.93])
ARM_REGISTERS = {11: 1, 102: 2, 36: 2, 76: 2, 78: 2, 88: 2, 90: 2,
                 100: 2, 104: 4, 108: 4, 112: 4, 98: 1}
PID_REGISTERS = {84: 2, 82: 2, 80: 2}
ALIGN_GUARD_DEG = 3.0
AUTO_ALIGN_SPEED_DEG_S = 3.0
SETTLE_SECONDS = 0.5
GRAVITY_RAMP_S = 1.0
MAX_GRAVITY_BIAS_DEG = 1.5
LEFT_GRAVITY_GAIN = 0.6


def calibration_path(serial):
    return ROOT / 'presets' / f'leader_{serial}.json'


def device_path(serial):
    matches = [d for d in glob.glob('/dev/serial/by-id/usb-FTDI*') if serial in d]
    if len(matches) != 1:
        raise RuntimeError(f'Expected one FTDI device with serial {serial}, found {matches}')
    return matches[0]


def signed32(value):
    return value - (1 << 32) if value >= (1 << 31) else value


def gravity_position_goal(goal, ff_ma, previous, step, lower, upper, *, max_bias_deg=np.inf):
    bias_limit = np.deg2rad(max_bias_deg)
    low = np.maximum.reduce([lower, goal - bias_limit, previous - step])
    high = np.minimum.reduce([upper, goal + bias_limit, previous + step])
    if np.any(low > high + 1e-10):
        raise RuntimeError('左主臂重力位置修正无法满足本周期的目标位置约束。')
    return np.clip(goal + np.deg2rad(ff_ma / SERVO_MA_PER_DEG), low, high)


@dataclass
class Calibration:
    serial: str
    offsets: np.ndarray
    signs: np.ndarray
    gripper_closed_rad: float
    gripper_open_rad: float
    baud: int = 57600

    @classmethod
    def load(cls, serial, path=None):
        data = json.loads(Path(path or calibration_path(serial)).read_text(encoding='utf-8'))
        if data['serial'] != serial:
            raise ValueError(f'Calibration is for {data["serial"]}, not {serial}')
        cal = cls(
            serial=data['serial'],
            offsets=np.asarray(data['offsets_rad'], dtype=float),
            signs=np.asarray(data['signs'], dtype=float),
            gripper_closed_rad=float(data['gripper_closed_rad']),
            gripper_open_rad=float(data['gripper_open_rad']),
            baud=int(data.get('baud', 57600)),
        )
        if (cal.offsets.shape != (6,) or not np.isfinite(cal.offsets).all()
                or cal.signs.shape != (6,) or not np.isin(cal.signs, [-1, 1]).all()):
            raise ValueError('Invalid leader joint calibration')
        return cal

    def arm_angles(self, encoder_rad):
        return self.signs * (encoder_rad - self.offsets)

    def to_joints(self, raw_counts):
        raw = np.asarray(raw_counts, dtype=float) * COUNT_RAD
        joints = self.arm_angles(raw[:6])
        span = self.gripper_open_rad - self.gripper_closed_rad
        gripper = float(np.clip((raw[6] - self.gripper_closed_rad) / span, 0.0, 1.0))
        return np.r_[joints, gripper]


class SyncReadTransportError(RuntimeError):
    pass


class RegisterMismatch(RuntimeError):
    pass


class DynamixelBus:
    """Protocol 2.0 Fast Sync Read / verified Sync Write driver for the Active GELLO chain."""

    def __init__(self, port, *, joints=ARM_IDS):
        from dynamixel_sdk import BROADCAST_ID, PacketHandler
        self.port = port
        self.packet = PacketHandler(2.0)
        self.broadcast_id = BROADCAST_ID
        self.joints = joints

    def read(self, dxl, addr, size):
        from dynamixel_sdk import COMM_RX_CORRUPT, COMM_RX_TIMEOUT
        call = getattr(self.packet, f'read{size}ByteTxRx')
        value, comm, error = call(self.port, dxl, addr)
        if addr == 11 and comm in (COMM_RX_TIMEOUT, COMM_RX_CORRUPT) and not error:
            value, comm, error = call(self.port, dxl, addr)
        if comm or error:
            hint = '；舵机报告硬件报警' if comm == 0 and error & HARDWARE_ALERT else ''
            raise RuntimeError(f'Leader ID {dxl} read {addr}: communication={comm}, error={error}{hint}')
        return value

    def set_joint(self, joint, addr, size, value):
        self.write(addr, size, [value], verify=True, ids=(joint,))

    def _sync_write(self, addr, size, values, ids):
        from dynamixel_sdk import GroupSyncWrite
        group = GroupSyncWrite(self.port, self.packet, addr, size)
        for dxl, value in zip(ids, values, strict=True):
            data = (int(value) % (1 << (8 * size))).to_bytes(size, 'little')
            if not group.addParam(dxl, list(data)):
                raise RuntimeError(f'Cannot stage leader ID {dxl} register {addr}')
        if group.txPacket():
            raise RuntimeError(f'Leader write failed at register {addr}')

    def write(self, addr, size, values, verify=False, ids=None):
        ids = self.joints if ids is None else ids
        self._sync_write(addr, size, values, ids)
        if not verify:
            return
        if addr == 64 and size == 1:
            try:
                replies = self.read_arm(addr, size, ids)
            except SyncReadTransportError:
                replies = None
            for i, (joint, expected) in enumerate(zip(ids, values, strict=True)):
                if replies is None:
                    actual, comm, error = self.packet.read1ByteTxRx(self.port, joint, addr)
                    if comm:
                        actual, comm, error = self.packet.read1ByteTxRx(self.port, joint, addr)
                    if comm or error:
                        raise RuntimeError(f'J{joint} Torque Enable (64) read failed: comm={comm}, err={error}')
                else:
                    actual = replies[i][0]
                if actual != expected:
                    raise RuntimeError(f'J{joint} Torque Enable (64): expected {expected}, read {actual}')
            return
        from dynamixel_sdk import GroupSyncRead
        check = GroupSyncRead(self.port, self.packet, addr, size)
        for dxl in ids:
            check.addParam(dxl)
        if check.txRxPacket():
            raise RuntimeError(f'Leader readback failed at register {addr}')
        for dxl, value in zip(ids, values, strict=True):
            if not check.isAvailable(dxl, addr, size):
                raise RuntimeError(f'Leader ID {dxl} register {addr}: readback unavailable')
            expected = int(value) % (1 << (8 * size))
            observed = check.getData(dxl, addr, size)
            if observed != expected:
                raise RegisterMismatch(f'Leader ID {dxl} register {addr}: expected {expected}, read {observed}')

    def read_arm(self, address, size, ids=None):
        ids = self.joints if ids is None else ids
        result = self.packet.syncReadTx(self.port, address, size, ids, len(ids), True)
        if result:
            raise SyncReadTransportError(f'Leader read request for register {address} failed ({result})')
        packet, result = self.packet.rxPacket(self.port, True)
        stride = size + 4
        if result or len(packet) != 8 + stride * len(ids) or packet[4] != self.broadcast_id:
            raise SyncReadTransportError(
                f'Fast Sync Read failed at register {address} (comm={result}, bytes={len(packet)})')
        replies = []
        for i, joint in enumerate(ids):
            offset = 8 + i * stride
            error, returned_id = packet[offset:offset + 2]
            if returned_id != joint or error:
                raise RuntimeError(f'J{joint} fast read of {address} failed (ID={returned_id}, err={error})')
            replies.append(packet[offset + 2:offset + 2 + size])
        return replies

    def write_current(self, counts):
        self.write(102, 2, counts)
        for joint, expected, data in zip(ARM_IDS, counts, self.read_arm(102, 2), strict=True):
            actual = int.from_bytes(data, 'little', signed=True)
            if actual != int(expected):
                raise RuntimeError(f'J{joint} Goal Current readback mismatch: expected {int(expected)}, read {actual}')

    def write_position(self, angles, ids=None, *, recheck_one_count=False):
        ids = self.joints if ids is None else ids
        counts = np.rint(angles / COUNT_RAD).astype(int)
        self.write(116, 4, counts, ids=ids)
        for attempt in range(2 if recheck_one_count else 1):
            actual = [int.from_bytes(data, 'little', signed=True) for data in self.read_arm(116, 4, ids)]
            errors = [(joint, want, got) for joint, want, got in zip(ids, counts, actual, strict=True) if got != want]
            if not errors:
                return
            if recheck_one_count and attempt == 0 and all(abs(want - got) == 1 for _, want, got in errors):
                continue
            joint, want, got = errors[0]
            raise RuntimeError(f'J{joint} Goal Position readback mismatch: expected {want}, read {got}')

    def disable_arm_torque(self):
        pending = self.joints
        for attempt in range(2):
            failures = {}
            for joint in pending:
                reason = self._disable_joint(joint)
                if reason is not None:
                    failures[joint] = reason
            if not failures:
                return
            pending = tuple(failures)
            if attempt == 0:
                print('左主臂卸力回读未通过，重试 ' + '、'.join(f'J{j}' for j in pending), flush=True)
        details = '、'.join(f'J{j} ({reason})' for j, reason in failures.items())
        raise RuntimeError('左主臂以下轴未确认卸力，请保持承托并切断舵机电源：' + details)

    def _disable_joint(self, joint):
        self.port.is_using = False
        try:
            comm, error = self.packet.write1ByteTxRx(self.port, joint, 64, 0)
            write_status = f'comm={comm}, err={error}'
        except OSError as exc:
            self.port.is_using = False
            write_status = str(exc)
        try:
            state = self.read(joint, 64, 1)
            if state == 0:
                return None
            reason = f'torque={state}'
        except (OSError, RuntimeError) as exc:
            reason = str(exc)
        return f'{reason}, 写入状态 {write_status}'


def _check_active_chain(bus):
    for dxl, expected in ACTIVE_MODELS.items():
        model = bus.read(dxl, 0, 2)
        if model != expected:
            raise RuntimeError(f'ID {dxl}: expected Active GELLO model {expected}, found {model}')
        if bus.read(dxl, 12, 1) in IDS:
            raise RuntimeError(f'ID {dxl}: secondary_id 与目标关节冲突')
        if bus.read(dxl, 64, 1) != 0:
            raise RuntimeError(f'ID {dxl}: torque=1，请先托稳主臂并卸力')


def _restore_value(bus, joint, addr, size, value):
    for attempt in range(2):
        try:
            if bus.read(joint, addr, size) != value:
                bus.set_joint(joint, addr, size, value)
            return
        except (OSError, RuntimeError):
            if attempt:
                raise


def _restore_registers(bus, saved):
    _check_active_chain(bus)
    if any(bus.read(j, 10, 1) & 8 for j in ARM_IDS):
        raise RuntimeError('左主臂六轴中有舵机启用了写目标自动上力，未写入。')
    failures = []
    for i, j in enumerate(IDS):
        if j in ARM_IDS:
            try:
                _restore_value(bus, j, 98, 1, 0)
                _restore_value(bus, j, 11, 1, saved[11][i])
                _restore_value(bus, j, 102, 2, saved[102][i])
            except (OSError, RuntimeError) as exc:
                failures.append(str(exc))
                continue
        regs = {**ARM_REGISTERS, **PID_REGISTERS} if j in ARM_IDS else PID_REGISTERS
        for addr, size in regs.items():
            if addr in (11, 98, 102):
                continue
            try:
                _restore_value(bus, j, addr, size, saved[addr][i])
            except (OSError, RuntimeError) as exc:
                failures.append(str(exc))
        if j in ARM_IDS:
            try:
                _restore_value(bus, j, 98, 1, saved[98][i])
            except (OSError, RuntimeError) as exc:
                failures.append(str(exc))
    for i, j in enumerate(IDS):
        regs = {**ARM_REGISTERS, **PID_REGISTERS} if j in ARM_IDS else PID_REGISTERS
        try:
            if bus.read(j, 64, 1):
                failures.append(f'J{j} Torque Enable != 0')
            for addr, size in regs.items():
                val = bus.read(j, addr, size)
                if val != saved[addr][i]:
                    failures.append(f'J{j} reg {addr}: read {val} != saved {saved[addr][i]}')
        except (OSError, RuntimeError) as exc:
            failures.append(str(exc))
    if failures:
        raise RuntimeError('左主臂配置恢复未完全确认：' + '、'.join(failures))


@contextmanager
def position_session(bus, run, report):
    """Backup Active GELLO registers, switch J1-J6 to mode 5 safely, and verify full restore."""
    _check_active_chain(bus)
    drives = [bus.read(j, 10, 1) for j in ARM_IDS]
    if any(drive & 8 for drive in drives):
        raise RuntimeError('左主臂舵机启用了写目标自动上力。')
    original, snapshot = {}, {}
    for name, regs, ids in [('registers_J1_J6', ARM_REGISTERS, ARM_IDS), ('pid_J1_J7', PID_REGISTERS, IDS)]:
        snapshot[name] = {}
        for addr, size in regs.items():
            original[addr] = [bus.read(j, addr, size) for j in ids]
            snapshot[name][addr] = original[addr]
    for j, (mode, current, wd) in enumerate(zip(original[11], original[102], original[98], strict=True), 1):
        if mode not in (0, 4, 5) or wd > 127 or (mode == 0 and current != 0) or (mode == 5 and not 0 < current <= 32767):
            raise ValueError(f'左主臂 J{j} 启动状态异常：mode={mode}, current={current}, watchdog={wd}')
    settings = []
    for i, j in enumerate(ARM_IDS):
        cap = bus.read(j, 38, 2)
        if original[11][i] == 5:
            cap = min(cap, original[102][i])
        if not 0 < cap <= 32767:
            raise ValueError(f'J{j} current limit {cap} is invalid')
        settings.append((original[98][i], MA_PER_COUNT[ACTIVE_MODELS[j]], cap))
    (run / 'before.json').write_text(json.dumps(snapshot, indent=2) + '\n', encoding='utf-8')
    report.update(controller='servo_position_mode_5', original_modes=original[11])
    (run / 'result.json').write_text(json.dumps(dict(report, status='configuring'), indent=2) + '\n', encoding='utf-8')
    try:
        for i, j in enumerate(ARM_IDS):
            _restore_value(bus, j, 11, 1, 5)
            _restore_value(bus, j, 36, 2, original[36][i])
            _restore_value(bus, j, 100, 2, original[100][i])
            velocity = original[112][i]
            if not drives[i] & 4:
                ceiling = min(bus.read(j, 44, 4), int(SPEED / VELOCITY_RAD_S_PER_COUNT))
                if ceiling <= 0:
                    raise RuntimeError(f'J{j} has an invalid velocity limit')
                velocity = min(velocity or ceiling, ceiling)
            _restore_value(bus, j, 108, 4, original[108][i])
            _restore_value(bus, j, 112, 4, velocity)
        yield settings
    finally:
        if not report.get('torque_released'):
            bus.disable_arm_torque()
            report['torque_released'] = True
        _restore_registers(bus, original)
        report['configuration_restored'] = True


class LeftLeader:
    """Use mode 5 for alignment and only enter mode 0 after a confirmed push and fade."""

    def __init__(self, cal, run, left_joint_bounds, gravity_current, push):
        bounds = np.asarray(left_joint_bounds, dtype=float)
        if bounds.shape != (6, 2) or not np.isfinite(bounds).all() or np.any(bounds[:, 0] >= bounds[:, 1]):
            raise ValueError('Expected the six left-arm joint limits in radians')
        self.cal = cal
        self.bounds = np.sort(cal.offsets[:, None] + cal.signs[:, None] * bounds, axis=1)
        self.run = Path(run) / 'leader_position'
        self.gravity_current = gravity_current
        self.push = push
        self.mode = 5
        self.pending_settings = None
        self.report = dict(serial=cal.serial, joints=list(ARM_IDS))
        self.session = ExitStack()
        self.lock = threading.Lock()
        self.aligned = threading.Event()
        self.enabled = threading.Event()
        self.released = threading.Event()
        self.released.set()
        self.target = None
        self.latest_raw = None
        self.latest_stamp = 0.0
        self.error = None
        self.release_error = None
        self.alignment_wait = '上力确认'
        self.configured = self.armed = self.guiding = False
        self.allow_push = self.release_pending = self.realign_pending = False
        self.pause_approach = self.pending_approach = None
        self.turn_shift = np.zeros(6)
        self.velocity = np.zeros(6)
        self.measured_ma = np.zeros(6)
        self.running = False
        self.port = self.bus = self.thread = None

    def start(self):
        from dynamixel_sdk import PortHandler
        self.port = PortHandler(device_path(self.cal.serial))
        if not self.port.openPort():
            raise RuntimeError(f'Cannot open left leader {self.cal.serial}')
        if not self.port.setBaudRate(self.cal.baud):
            self.port.closePort()
            raise RuntimeError(f'Cannot set {self.cal.baud} baud on left leader {self.cal.serial}')
        try:
            fcntl.flock(self.port.ser.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            self._prepare(DynamixelBus(self.port))
            self.running = True
            self.thread = threading.Thread(target=self._run, daemon=True, name='left-leader')
            self.thread.start()
        except BaseException:
            self._cleanup_bus()
            self.port.closePort()
            raise

    def _prepare(self, bus):
        self.bus = bus
        self.run.mkdir(parents=True, exist_ok=True)
        settings = self.session.enter_context(position_session(bus, self.run, self.report))
        self.configured = True
        for j in ARM_IDS:
            if bus.read(j, 10, 1) & 1 or bus.read(j, 82, 2) or not bus.read(j, 84, 2):
                raise RuntimeError(f'左主臂 J{j}: gravity bias requires normal drive direction, I=0 and P>0')
        watchdogs, units, caps = map(np.asarray, zip(*settings))
        self.current_units = units
        self.caps = caps.astype(int)
        self.speed_limits = np.array([bus.read(j, 44, 4) for j in ARM_IDS]) * VELOCITY_RAD_S_PER_COUNT
        self.report['current_caps_mA'] = (units * self.caps).tolist()
        bus.write_current(ZERO)
        bus.write(98, 1, [min(int(w) or 10, 10) for w in watchdogs], verify=True)
        if self.push.after_push == 'gravity':
            # Snapshot the working, speed-limited position settings. Switching modes
            # resets gains, profiles and current targets on these servos.
            self.position_settings = {
                (addr, size): self._read_register(addr, size)
                for addr, size in {**ARM_REGISTERS, **PID_REGISTERS}.items()
                if addr not in (11, 102)
            }
            self.report['after_push'] = 'gravity'

    def _read_register(self, addr, size):
        return [int.from_bytes(b, 'little') for b in self.bus.read_arm(addr, size)]

    def _mode_ready(self, wanted):
        """Switch with torque off and restore one register per fresh encoder sample."""
        if self.mode != wanted:
            if self.armed:
                self._disable()
                return False
            self.bus.write(11, 1, [wanted] * 6, verify=True)
            # A mode change can reload the full current limit as an active target.
            self.bus.write_current(ZERO)
            self.mode = wanted
            self.pending_settings = iter(
                (key, values) for key, values in self.position_settings.items()
                if wanted == 5 or key == (98, 1)
            )
            return False
        if self.pending_settings is None:
            return True
        setting = next(self.pending_settings, None)
        if setting is not None:
            (addr, size), values = setting
            if self._read_register(addr, size) != values:
                self.bus.write(addr, size, values, verify=True)
            return False
        if self._read_register(11, 1) != [wanted] * 6 or any(self._read_register(64, 1)):
            raise RuntimeError('左主臂模式或卸力状态回读异常，拒绝使能')
        self.bus.write_current(ZERO)
        self.pending_settings = None
        return False

    def read(self):
        with self.lock:
            return (None if self.latest_raw is None else self.latest_raw.copy()), self.latest_stamp

    def follow(self, angles):
        q = np.asarray(angles, dtype=float)
        if q.shape != (6,) or not np.isfinite(q).all():
            raise ValueError('Expected six finite left-arm reference angles')
        with self.lock:
            self.target = (self.cal.offsets + self.cal.signs * q, time.monotonic())
            self.released.clear()

    def hand_guide(self, *, paused=False):
        with self.lock:
            if self.target is None or self.target[0] is not None or self.allow_push == paused:
                self.guiding = False
            self.allow_push = not paused
            self.target = (None, time.monotonic())
            self.aligned.clear()
            self.released.clear()
            return self.guiding and not self.release_pending

    def release(self):
        with self.lock:
            self.target = None
            if not self.released.is_set():
                self.release_pending = True
                self.aligned.clear()

    def begin_alignment(self, *, for_pause=False):
        with self.lock:
            self.pending_approach = PauseApproach() if for_pause else None
            self.realign_pending = True

    def ready_for_policy(self, leader_angles, follower_angles):
        error = leader_angles - follower_angles
        error = np.arctan2(np.sin(error), np.cos(error))
        with self.lock:
            return (self.mode == 5 and self.push.stage == 'policy'
                    and not self.guiding and not self.release_pending and not self.realign_pending
                    and self.enabled.is_set() and self.aligned.is_set()
                    and np.max(np.abs(error)) <= np.deg2rad(BIMANUAL_ALIGN_DEG))

    def _read_feedback(self):
        frames = self.bus.read_arm(126, 10, IDS)
        current = np.array([int.from_bytes(d[:2], 'little', signed=True) for d in frames[:6]])
        self.measured_ma = current * self.current_units
        self.velocity = np.array([int.from_bytes(d[2:6], 'little', signed=True)
                                  for d in frames[:6]]) * VELOCITY_RAD_S_PER_COUNT
        if self.armed and (np.any(abs(current) > self.caps) or np.any(abs(self.velocity) > self.speed_limits)):
            raise RuntimeError('左主臂电流或速度超过配置上限')
        raw = np.array([int.from_bytes(d[6:], 'little', signed=True) for d in frames], dtype=float)
        self.push.observe(time.monotonic(), raw[:6] * COUNT_RAD, self.measured_ma)
        return raw

    def _motion_settled(self, actual, dt):
        limit = np.deg2rad(BIMANUAL_SETTLE_DEG_S)
        if not np.all(abs(self.velocity) <= limit):
            self.alignment_wait = '舵机反馈速度'
            return False
        half = 0.5 * COUNT_RAD
        if self.steady_since is None:
            self.settle_low = self.previous_position - half
            self.settle_high = self.previous_position + half
        self.settle_low = np.maximum(actual - half, self.settle_low - limit * dt)
        self.settle_high = np.minimum(actual + half, self.settle_high + limit * dt)
        if not np.all(self.settle_low <= self.settle_high):
            self.alignment_wait = '编码器移动速度'
            return False
        return True

    def _disable(self):
        self.guiding = False
        self.aligned.clear()
        self.enabled.clear()
        try:
            self.bus.write(64, 1, ZERO, verify=True)
        except (OSError, RuntimeError):
            self.bus.disable_arm_torque()
        self.armed = False
        self.bus.write_current(ZERO)

    def _drive_gravity(self, now, actual):
        if not self._mode_ready(0):
            return
        # The Pinocchio worker already applies the calibrated signs and 0.6 gain.
        ma = np.asarray(self.gravity_current(actual), dtype=float)
        if ma.shape != (6,) or not np.isfinite(ma).all():
            raise RuntimeError('左主臂重力补偿电流无效')
        counts = np.clip(np.rint(ma / self.current_units), -self.caps, self.caps)
        with self.lock:
            if self.release_pending or self.target is None or self.target[0] is not None or not self.allow_push:
                return
            if time.monotonic() - min(now, self.target[1]) > TIMEOUT:
                raise RuntimeError('左主臂重力补偿控制超时')
        if not self.armed:
            self.bus.write_current(ZERO)
            self.armed = True
            self.bus.write(64, 1, [1] * 6, verify=True)
            self.enabled.set()
            return
        fraction = 1.0 - self.push.fade.advance(self.push.dt)
        self.bus.write_current(np.rint(counts * fraction).astype(int))
        self.push.gravity_fraction = fraction
        if fraction < 1.0:
            self.push.stage = 'ramping'
        elif self.push.stage != 'gravity':
            self.push.stage = 'gravity'
            print(f'GRAVITY_READY 左主臂电流重力补偿已渐入，增益 {LEFT_GRAVITY_GAIN:g}，请继续承托。', flush=True)
        with self.lock:
            self.guiding = (self.target is not None and self.target[0] is None
                            and self.allow_push and not self.release_pending)

    def _drive_position(self, now, raw, goal):
        actual = raw[:6] * COUNT_RAD
        if not self.armed or self.guiding:
            self.turn_shift = 2.0 * np.pi * np.rint((actual - goal) / (2.0 * np.pi))
            self.lower = np.minimum(self.bounds[:, 0] + self.turn_shift, actual)
            self.upper = np.maximum(self.bounds[:, 1] + self.turn_shift, actual)
            if self.armed:
                self.lower = np.minimum(self.lower, self.sent)
                self.upper = np.maximum(self.upper, self.sent)
        goal = goal + self.turn_shift
        if not self.armed:
            self.bus.write(116, 4, raw[:6], ids=ARM_IDS)
            with self.lock:
                if self.release_pending:
                    return
            self.armed = True
            self.bus.write(64, 1, [1] * 6, verify=True)
            self.command = self.sent = actual
            return
        if not self.enabled.is_set():
            if np.max(np.abs(actual - self.command)) > np.deg2rad(ALIGN_GUARD_DEG):
                raise RuntimeError('左主臂上力期间编码器跳变或移动')
            self.bus.write_position(self.command, ids=ARM_IDS)
            with self.lock:
                if self.release_pending:
                    return
            self.bus.write_current(self.caps)
            self.enabled.set()
            self.start_time = self.last_time = now
            self.previous_position = actual
            self.steady_since = None
            return
        dt = now - self.last_time
        if not 0 < dt <= TIMEOUT:
            raise RuntimeError(f'左主臂采样间隔异常 {dt:.3f} s')
        delta = actual - self.previous_position
        delta_limit = 2.0 * SPEED * dt + 2.0 * COUNT_RAD
        if np.any(np.abs(delta) > delta_limit) or np.any(np.abs(self.velocity) > 2.0 * SPEED):
            raise RuntimeError(f'左主臂位置跟随异常（采样间隔 {dt * 1000:.2f} ms）')
        goal = np.clip(goal, self.lower, self.upper)
        if self.pause_approach is not None:
            step = self.pause_approach.steps(goal - actual, dt)
        else:
            speed = SPEED if self.aligned.is_set() else np.deg2rad(AUTO_ALIGN_SPEED_DEG_S)
            step = speed * min(dt, 0.05)
        waypoint = goal
        if self.pause_approach is not None or not self.aligned.is_set():
            waypoint = np.clip(goal, actual - MAX_DEFLECTION, actual + MAX_DEFLECTION)
        self.command = self.command + np.clip(waypoint - self.command, -step, step)
        ff = self.gravity_current(actual) * min((now - self.start_time) / GRAVITY_RAMP_S, 1.0)
        sent = gravity_position_goal(self.command, ff, self.sent, step, self.lower, self.upper)
        with self.lock:
            if self.release_pending or self.target is None or self.target[0] is None:
                return
            self.guiding = False
        self.bus.write_position(sent)
        self.sent = sent
        if not self.aligned.is_set():
            if np.max(np.abs(goal - actual)) > np.deg2rad(BIMANUAL_ALIGN_DEG):
                self.alignment_wait = '关节角偏差'
                self.steady_since = None
            elif not self._motion_settled(actual, dt):
                self.steady_since = None
            else:
                self.alignment_wait = '连续停稳'
                if self.steady_since is None:
                    self.steady_since = now
                elif now - self.steady_since >= SETTLE_SECONDS:
                    self.aligned.set()
                    self.alignment_wait = '反馈对齐'
        self.previous_position = actual
        self.last_time = now

    def _cycle(self, now, raw):
        with self.lock:
            target = self.target
            release = self.release_pending
            manual = target is not None and target[0] is None and self.allow_push
            if self.realign_pending:
                self.pause_approach = self.pending_approach
                self.aligned.clear()
                self.steady_since = None
                self.realign_pending = False
        if target is None or release:
            if self.armed:
                self._disable()
            if self.push.stage != 'policy':
                self.push.reset()
            with self.lock:
                self.release_pending = False
                if self.target is None:
                    self.released.set()
            return
        goal, stamp = target
        if now - stamp > TIMEOUT:
            raise RuntimeError('左主臂目标更新超时')
        actual = raw[:6] * COUNT_RAD
        if self.push.in_gravity:
            if manual:
                self._drive_gravity(now, actual)
                return
            self.guiding = False
            self.push.gravity_fraction = 0.0
            self.push.stage = 'restoring'
        # Never write a position current ceiling while 102 is a signed current target.
        if not self._mode_ready(5):
            return
        if self.push.stage == 'restoring':
            self.push.reset()
        cancel_fade = (self.push.after_push == 'gravity' and not manual
                       and self.push.stage in ('fading', 'settling'))
        if cancel_fade:
            goal = actual
        if goal is not None:
            if self.push.stage != 'policy':
                if self.armed:
                    self.bus.write_position(actual, recheck_one_count=True)
                    self.bus.write_current(self.caps)
                    self.sent = self.command = self.previous_position = actual
                    self.last_time = now
                    self.steady_since = None
                    self.aligned.clear()
                    self.push.reset()
                    return
                self.push.reset()
            self._drive_position(now, raw, goal)
            return
        if self.push.stage == 'policy' and not self.enabled.is_set():
            self._drive_position(now, raw, actual)
            return
        with self.lock:
            if self.release_pending or self.target is None or self.target[0] is not None:
                return
            allow = self.allow_push
        if self.push.stage == 'policy':
            bias = np.clip(self.sent - self.command, -np.deg2rad(MAX_GRAVITY_BIAS_DEG),
                           np.deg2rad(MAX_GRAVITY_BIAS_DEG))
            self.sent = np.clip(actual + bias, np.minimum(self.lower, actual), np.maximum(self.upper, actual))
            self.bus.write_position(self.sent, recheck_one_count=True)
            self.command = actual
        load = self.gravity_current(actual) / LEFT_GRAVITY_GAIN if self.push.stage != 'off' else np.zeros(6)
        with self.lock:
            if self.release_pending or self.target is None or self.target[0] is not None:
                return
            if time.monotonic() - self.target[1] > TIMEOUT:
                raise RuntimeError('左主臂接管控制超时')
            allow = allow and self.allow_push
        self.push.update(actual, self.measured_ma, load, allow, self.caps, self.current_units,
                         self.bus.write_current, self._disable, held_goal=self.sent,
                         write_goal=lambda g: self.bus.write_position(g, recheck_one_count=True))
        self.previous_position = actual
        self.last_time = now
        with self.lock:
            self.guiding = self.target is not None and self.target[0] is None and not self.release_pending

    def _run(self):
        try:
            while self.running:
                raw = self._read_feedback()
                now = time.monotonic()
                with self.lock:
                    self.latest_raw = raw
                    self.latest_stamp = now
                self._cycle(now, raw)
        except Exception as exc:
            self.error = repr(exc)
        finally:
            try:
                self._cleanup_bus()
            except Exception as exc:
                self.error = f'{self.error or ""} 左主臂关闭异常: {exc!r}'

    def _cleanup_bus(self):
        if not self.configured:
            return
        try:
            try:
                self._disable()
                self.released.set()
                self.report['torque_released'] = True
            finally:
                self.session.close()
        except BaseException as exc:
            self.release_error = str(exc)
            self.report['error'] = repr(exc)
            raise
        finally:
            self.configured = False
            (self.run / 'result.json').write_text(json.dumps(self.report, indent=2) + '\n', encoding='utf-8')

    def close(self):
        self.running = False
        if self.thread is not None:
            self.thread.join()
        if self.port is not None:
            self.port.closePort()
        if self.release_error:
            raise RuntimeError(f'左主臂卸力恢复未确认: {self.release_error}')
