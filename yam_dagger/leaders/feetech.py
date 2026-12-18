"""Right leader using the FEETECH HLS SDK, position control, gravity bias, and handoff."""
from contextlib import contextmanager
import fcntl
import os
import select
import termios
import threading
import time

import numpy as np

from runtime.ftservo import scservo_sdk as sdk
from yam_dagger.leaders.handoff import (
    BIMANUAL_ALIGN_DEG,
    COUNT_RAD,
    MAX_DEFLECTION,
    SPEED,
    TIMEOUT,
    PauseApproach,
)
from yam_dagger.paths import RIGHT_LEADER_SIGNS

RIGHT_ARM_IDS = (1, 2, 3, 4, 5, 6)
ALL_IDS = (*RIGHT_ARM_IDS, 7)
TICKS_PER_DEG = 4096.0 / 360.0
MAX_BIAS_TICKS = int(1.5 * TICKS_PER_DEG)
CURRENT_UNIT_MA = 6.5
# FEETECH nominal output Kt (kgf.cm/A -> Nm/A) for J1-J3 and J4-J6.
KT = np.array([20.8] * 3 + [9.3] * 3) * 0.0980665
DEFAULT_GRAVITY_GAINS = np.array([0.6, 0.8, 1.2, 1.4, 0.6, 0.6])


def tick_delta(new, old):
    return (new - old + 2048) % 4096 - 2048


def gravity_bias_ticks(torque, signs, gains, deg_per_nm=1.0, *, max_bias_ticks=np.inf):
    """Convert modeled gravity torque (Nm) into an encoder-setpoint bias (ticks)."""
    return np.clip(torque * signs * gains * deg_per_nm * TICKS_PER_DEG, -max_bias_ticks, max_bias_ticks)


def words(target, ids=RIGHT_ARM_IDS):
    if np.any(np.abs(target) > 32767):
        raise ValueError('目标位置超出飞特寄存器范围')
    return {i: abs(int(t)) | (0x8000 if t < 0 else 0) for i, t in zip(ids, target, strict=True)}


class _LeaderPort(sdk.PortHandler):
    """Keep the station's 30 ms read deadline without busy-polling the serial port."""

    def getCurrentTime(self):
        return time.monotonic() * 1000

    def setPacketTimeout(self, packet_length):
        self.setPacketTimeoutMillis(30)

    def readPort(self, length):
        remaining = (self.packet_timeout - self.getTimeSinceStart()) / 1000
        if remaining <= 0 or not select.select([self.ser], [], [], remaining)[0]:
            return b''
        return super().readPort(length)


@contextmanager
def open_serial(port, baud):
    """Yield the SDK's HLS packet handler with exclusive ownership of this port."""
    # Acquire the station-wide lock before the SDK opens and reconfigures the tty.
    guard = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    try:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        original = termios.tcgetattr(guard)
        handler = _LeaderPort(port)
        try:
            if not handler.setBaudRate(baud):
                raise ValueError(f'飞特 SDK 不支持波特率 {baud}')
            handler.ser.write_timeout = 0.03
            yield sdk.hls(handler)
        finally:
            if handler.ser is not None:
                handler.closePort()
            termios.tcsetattr(guard, termios.TCSANOW, original)
    finally:
        os.close(guard)


def read_register(fd, servo_id, address, size):
    # Split the SDK transaction to discard local echoes and check the full reply length.
    try:
        result = fd.readTx(servo_id, address, size)
        while result == sdk.COMM_SUCCESS:
            frame, result = fd.rxPacket()
            if result != sdk.COMM_SUCCESS:
                break
            if frame[sdk.PKT_ID] != servo_id or frame[sdk.PKT_ERROR:-1] == [sdk.INST_READ, address, size]:
                continue
            data = bytes(frame[sdk.PKT_PARAMETER0:-1])
            if len(data) != size:
                raise OSError(f'右主臂 ID {servo_id} 地址 {address} 回包长度异常')
            return frame[sdk.PKT_ERROR], data
        raise OSError(f'右主臂 ID {servo_id} 地址 {address} 读取失败：{fd.getTxRxResult(result)}')
    finally:
        # The SDK also needs to allow cleanup writes after a pySerial exception.
        fd.portHandler.is_using = False


def get_value(fd, servo_id, address, size):
    status, data = read_register(fd, servo_id, address, size)
    if status:
        raise OSError(f'右主臂 ID {servo_id} 地址 {address} 状态码 {status:#04x}')
    return int.from_bytes(data, 'little')


def position(fd, servo_id):
    raw = get_value(fd, servo_id, sdk.HLS_PRESENT_POSITION_L, 2)
    return fd.scs_tohost(raw, 15)


def right_feedback(fd, ids=RIGHT_ARM_IDS):
    ticks, current_ma = [], []
    for joint in ids:
        status, data = read_register(fd, joint, sdk.HLS_PRESENT_POSITION_L, 15)  # position through current
        if status:
            raise RuntimeError(f'右主臂 ID {joint} 反馈状态码 {status:#04x}')
        pos = int.from_bytes(data[:2], 'little')
        ticks.append(fd.scs_tohost(pos, 15))
        current_ma.append((int.from_bytes(data[13:15], 'little') & 0x7fff) * CURRENT_UNIT_MA)
    return np.array(ticks), current_ma


def sync_write(fd, address, size, values):
    # HLS WritePosEx would overwrite acceleration, current limit and speed as well.
    group = sdk.GroupSyncWrite(fd, address, size)
    for servo_id, value in values.items():
        if not group.addParam(servo_id, int(value).to_bytes(size, 'little')):
            raise ValueError(f'右主臂 ID {servo_id} 同步写参数无效')
    try:
        result = group.txPacket()
        if result != sdk.COMM_SUCCESS:
            raise OSError(f'右主臂地址 {address} 同步写失败：{fd.getTxRxResult(result)}')
        fd.portHandler.ser.flush()
    finally:
        fd.portHandler.is_using = False


def write_checked(fd, address, size, values):
    sync_write(fd, address, size, values)
    for servo_id, value in values.items():
        if get_value(fd, servo_id, address, size) != value:
            raise OSError(f'右主臂 ID {servo_id} 寄存器 {address} 回读不符')


class PositionSession:
    """Safely configure Feetech HLS servos in position mode (0) and restore on exit."""

    def __init__(self, fd, ids=ALL_IDS):
        self.fd = fd
        self.ids = ids
        self.saved = {}
        self.active = False
        self.lower = []
        self.upper = []

    def prepare(self):
        ids = self.ids
        for i in ids:
            if get_value(self.fd, i, 40, 1) != 0:
                raise RuntimeError(f'右主臂 ID {i} 已使能，请先退出原控制程序并托稳主臂')
            if get_value(self.fd, i, 55, 1) != 1 or get_value(self.fd, i, 30, 1) != 1:
                raise RuntimeError(f'右主臂 ID {i} 写锁或角度分辨率与标定不符')
            low, high = get_value(self.fd, i, 9, 2), get_value(self.fd, i, 11, 2)
            if low == high == 0:
                low, high = -32767, 32767
            elif not -32767 <= low < high <= 32767:
                raise RuntimeError(f'右主臂 ID {i} 角度限位无效')
            self.lower.append(low)
            self.upper.append(high)
        self.lower = np.asarray(self.lower)
        self.upper = np.asarray(self.upper)
        for addr, size in ((33, 1), (44, 2), (46, 2)):
            self.saved[addr] = {i: get_value(self.fd, i, addr, size) for i in ids}
        if any(v not in (0, 2) for v in self.saved[33].values()):
            raise RuntimeError('右主臂仅支持从已卸力的位置模式 0 或电流模式 2 接管')
        cap = {i: get_value(self.fd, i, 28, 2) for i in ids}
        if any(not 0 < v <= 2047 for v in cap.values()):
            raise RuntimeError('右主臂保护电流寄存器 28 无有效非零上限')
        for i in ids:
            if self.saved[33][i] == 0:
                limit = self.saved[44][i]
                if not 0 < limit <= 2047:
                    raise RuntimeError(f'右主臂 ID {i} 原位置模式电流上限无效：{limit}')
                cap[i] = min(cap[i], limit)
        self.active = True
        switched = {i: 0 for i in ids if self.saved[33][i] != 0}
        if switched:
            write_checked(self.fd, 33, 1, switched)
        speed = {i: self.saved[46][i] if self.saved[33][i] == 0 and self.saved[46][i] else 100 for i in ids}
        write_checked(self.fd, 46, 2, speed)
        write_checked(self.fd, 44, 2, cap)

    def enable(self, torque_ids=None):
        ids = self.ids
        driven = ids if torque_ids is None else torque_ids
        indices = [ids.index(joint) for joint in driven]
        ticks, _ = right_feedback(self.fd, ids)
        if np.any(ticks < self.lower) or np.any(ticks > self.upper):
            raise RuntimeError('右主臂当前姿态超出位置控制范围')
        write_checked(self.fd, 42, 2, words(ticks[indices], driven))
        check, _ = right_feedback(self.fd, ids)
        if np.any(abs(check[indices] - ticks[indices]) > TICKS_PER_DEG):
            raise RuntimeError('上力前右主臂发生移动，请托稳重试')
        write_checked(self.fd, 40, 1, {joint: int(joint in driven) for joint in ids})
        return ticks

    def disable(self):
        write_checked(self.fd, 40, 1, dict.fromkeys(self.ids, 0))

    def close(self):
        if not self.active:
            return
        off = dict.fromkeys(self.ids, 0)
        try:
            try:
                write_checked(self.fd, 40, 1, off)
            except OSError:
                write_checked(self.fd, 40, 1, off)
            switched = {i: mode for i, mode in self.saved[33].items() if mode == 2}
            if switched:
                write_checked(self.fd, 44, 2, dict.fromkeys(switched, 0))
                write_checked(self.fd, 33, 1, switched)
            limits = {i: limit if self.saved[33][i] == 0 else 0 for i, limit in self.saved[44].items()}
            write_checked(self.fd, 44, 2, limits)
            write_checked(self.fd, 46, 2, self.saved[46])
            write_checked(self.fd, 40, 1, off)
        except OSError as error:
            raise RuntimeError(f'右主臂退出回读失败，请托稳并切断舵机电源。{error}') from error
        self.active = False


class RightLeader:
    """Bimanual right Feetech HLS leader (position mode with optional gravity bias + push-to-release)."""

    mode = 'HLS-position'

    def __init__(self, fd, cfg, push, *, gravity=None, model_zero=None, model_signs=None,
                 gravity_joint_gains=None):
        self.fd = fd
        self.push = push
        self.zero = np.array([cfg['zero_ticks'][str(i)] for i in RIGHT_ARM_IDS])
        self.gripper_ticks = cfg.get('gripper_ticks')
        self.signs = np.array(RIGHT_LEADER_SIGNS)
        self.gravity = gravity
        self.last_bias = np.zeros(6)
        if gravity is not None:
            if model_zero is None or model_signs is None:
                raise ValueError('右主臂启用重力补偿需要提供模型零位和方向标定')
            self.model_zero = np.asarray(model_zero, dtype=float)
            self.model_signs = np.asarray(model_signs, dtype=float)
            gains = DEFAULT_GRAVITY_GAINS if gravity_joint_gains is None else np.asarray(gravity_joint_gains, dtype=float)
            if gains.shape != (6,) or not np.isfinite(gains).all() or np.any(gains < 0):
                raise ValueError('右主臂重力增益需要 6 个有限非负数')
            self.gravity_joint_gains = gains.copy()
        else:
            self.model_zero = self.model_signs = None
            self.gravity_joint_gains = np.zeros(6)
        self.tracking_limits_deg = np.array([40, 40, 40, 40, 40, 90], dtype=float)
        self.session = PositionSession(fd, ALL_IDS)
        self.enabled = threading.Event()
        self.released = threading.Event()
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.thread = None
        self.target = self.value = self.error = None
        self.must_release = False
        self.tracking = False
        self.guiding = False
        self.pause_approach = None
        self.command = None

    def start(self):
        ticks = self.gripper_ticks
        if (not isinstance(ticks, list) or len(ticks) != 2
                or not all(type(t) is int and 0 <= t < 4096 for t in ticks)):
            raise ValueError('右主臂标定文件缺少有效的 gripper_ticks（闭合、张开）')
        self.closed, opened = ticks
        self.span = tick_delta(opened, self.closed)
        if not 16 <= abs(self.span) < 2048:
            raise ValueError('右夹爪标定跨度无效，请检查 gripper_ticks')
        self.session.prepare()
        if not all(self.session.lower[6] <= t <= self.session.upper[6] for t in (self.closed, self.closed + self.span)):
            raise ValueError('右夹爪 gripper_ticks 超出 J7 舵机行程')
        print(f'已读取右夹爪标定，闭合 {self.closed}，张开 {opened}。', flush=True)
        self.arm_caps = np.array([get_value(self.fd, j, 44, 2) for j in RIGHT_ARM_IDS])
        if not np.all((self.arm_caps > 0) & (self.arm_caps <= 2047)):
            raise RuntimeError('右主臂位置电流限值异常')
        self.gripper_current_limit_ma = get_value(self.fd, 7, 44, 2) * CURRENT_UNIT_MA
        self.released.set()
        self.thread = threading.Thread(target=self._run, name='right-leader')
        self.thread.start()

    def close(self):
        self.stop.set()
        if self.thread is not None:
            self.thread.join()
        self.session.close()

    def latest(self):
        with self.lock:
            return self.value

    def follow(self, target, *, gripper, paused=False):
        target = np.array(target, dtype=float, copy=True)
        if target.shape != (6,) or not np.isfinite(target).all():
            raise ValueError('无效的右从臂关节目标')
        if not np.isfinite(gripper):
            raise ValueError('无效的右从臂夹爪开度')
        with self.lock:
            self.target = (target, time.monotonic(), paused, float(np.clip(gripper, 0.0, 1.0)))
            self.released.clear()

    def hand_guide(self, *, paused=False, gripper=None):
        if paused and (gripper is None or not np.isfinite(gripper)):
            raise ValueError('暂停时需要有效的右从臂夹爪开度')
        with self.lock:
            if self.target is None or self.target[0] is not None or self.target[2] != paused:
                self.guiding = False
            self.target = (None, time.monotonic(), paused, float(np.clip(gripper, 0.0, 1.0)) if paused else None)
            self.tracking = False
            self.released.clear()
            return self.guiding and not self.must_release and (
                self.enabled.is_set() or self.push.stage == 'off')

    def release(self):
        with self.lock:
            self.target = None
            if not self.released.is_set():
                self.must_release = True

    def begin_alignment(self, *, for_pause=False):
        with self.lock:
            self.pause_approach = PauseApproach() if for_pause else None
            self.tracking = False

    def ready_for_policy(self, measured, follower):
        with self.lock:
            ready = (not self.guiding and not self.must_release
                     and self.push.stage == 'policy'
                     and self.target is not None and self.target[0] is not None
                     and self.enabled.is_set()
                     and np.max(np.abs(measured - follower)) < np.deg2rad(BIMANUAL_ALIGN_DEG))
            if ready:
                self.tracking = True
            return ready

    def _check_tracking_error(self, error, *, tracking, paused):
        if not tracking:
            return
        limits = np.full(6, 12.0) if paused else self.tracking_limits_deg
        magnitude = np.abs(error)
        exceeded = np.flatnonzero(magnitude > np.deg2rad(limits))
        if exceeded.size:
            joint = exceeded[np.argmax(magnitude[exceeded])]
            raise RuntimeError(f'右主臂 J{joint + 1} 目标与实测偏差 '
                               f'{np.rad2deg(magnitude[joint]):.2f}°，超过 {limits[joint]:g}°')

    def _arm_cap(self, counts):
        write_checked(self.fd, 44, 2, dict(zip(RIGHT_ARM_IDS, map(int, counts), strict=True)))

    def _arm_off(self):
        write_checked(self.fd, 40, 1, dict.fromkeys(RIGHT_ARM_IDS, 0))
        self.enabled.clear()

    def _push_cycle(self, ticks, feedback, paused):
        if self.push.stage == 'policy':
            held = np.clip(ticks + np.clip(self.last_bias, -MAX_BIAS_TICKS, MAX_BIAS_TICKS),
                           self.session.lower[:6], self.session.upper[:6])
            self.command[:6] = held
            sync_write(self.fd, 42, 2, words(np.rint(held)))
        load = np.zeros(6)
        if self.gravity is not None and self.push.stage != 'off':
            model_q = tick_delta(ticks, self.model_zero) * self.model_signs * COUNT_RAD
            load = abs(self.gravity(model_q, call_timeout=0.03) * 1000.0 / KT)
        with self.lock:
            if self.must_release or self.target is None or self.target[0] is not None or self.target[2] != paused:
                return
            if time.monotonic() - self.target[1] > TIMEOUT:
                raise RuntimeError('右主臂接管控制超时')
        self.push.update(
            ticks * COUNT_RAD, np.asarray(feedback), load, not paused,
            self.arm_caps, CURRENT_UNIT_MA, self._arm_cap, self._arm_off,
            held_goal=self.command[:6] * COUNT_RAD,
            write_goal=lambda goal: write_checked(self.fd, 42, 2, words(np.rint(goal / COUNT_RAD))),
        )
        with self.lock:
            self.guiding = (not self.must_release and self.target is not None
                            and self.target[0] is None and self.target[2] == paused)

    def _run(self):
        previous = None
        gravity_started = None
        gripper_enabled = False
        last = time.monotonic()
        try:
            while not self.stop.is_set():
                ticks, feedback = right_feedback(self.fd)
                grip_ticks = position(self.fd, 7)
                grip = float(np.clip(tick_delta(grip_ticks, self.closed) / self.span, 0.0, 1.0))
                now = time.monotonic()
                if previous is None:
                    angles = tick_delta(ticks, self.zero) * self.signs * COUNT_RAD
                else:
                    step = tick_delta(ticks, previous)
                    if now - last > TIMEOUT or np.max(abs(step)) > 341:
                        raise RuntimeError('右主臂飞特位置反馈超时或跳变')
                    angles = angles + step * self.signs * COUNT_RAD
                self.push.observe(now, ticks * COUNT_RAD, feedback)
                with self.lock:
                    self.value = dict(time=now, position=angles, joints=np.r_[angles, grip], gripper=grip)
                    target = self.target
                    release = self.must_release
                    tracking = self.tracking
                    pause_approach = self.pause_approach
                if release:
                    self.session.disable()
                    self._arm_cap(self.arm_caps)
                    self.push.reset()
                    self.enabled.clear()
                    self.command = None
                    self.last_bias.fill(0.0)
                    gravity_started = None
                    gripper_enabled = False
                    with self.lock:
                        self.guiding = self.tracking = self.must_release = False
                        if self.target is None:
                            self.released.set()
                elif target is not None:
                    q, stamp, paused, opening = target
                    manual = q is None
                    if self.gravity is None:
                        gravity_started = None
                    elif gravity_started is None:
                        gravity_started = now
                    error = np.zeros(6) if manual else q - angles
                    free_gripper = manual and not paused
                    grip_goal = grip_ticks if free_gripper else self.closed + round(opening * self.span)
                    goal = np.r_[ticks + np.rint(error * self.signs / COUNT_RAD),
                                 grip_ticks + tick_delta(grip_goal, grip_ticks)]
                    all_ticks = np.r_[ticks, grip_ticks]
                    if np.any(goal < self.session.lower) or np.any(goal > self.session.upper):
                        raise RuntimeError('策略目标超出右主臂舵机行程，请检查零位和圈数')
                    if now - stamp > TIMEOUT:
                        raise RuntimeError(f'右主臂目标超时：{(now - stamp) * 1000:.0f} ms')
                    self._check_tracking_error(error, tracking=tracking, paused=paused)
                    if not manual and self.push.stage != 'policy':
                        if self.push.stage == 'off':
                            self.session.disable()
                            self.command = None
                            gripper_enabled = False
                        else:
                            write_checked(self.fd, 42, 2, words(ticks))
                            self.command[:6] = ticks
                        self._arm_cap(self.arm_caps)
                        self.last_bias.fill(0.0)
                        gravity_started = now
                        self.push.reset()
                    if self.command is None:
                        self.command = self.session.enable(RIGHT_ARM_IDS if free_gripper else None).astype(float)
                        gripper_enabled = not free_gripper
                        self.enabled.set()
                    else:
                        if free_gripper and gripper_enabled:
                            write_checked(self.fd, 40, 1, {7: 0})
                            gripper_enabled = False
                        elif not free_gripper and not gripper_enabled:
                            write_checked(self.fd, 42, 2, words([grip_ticks], [7]))
                            write_checked(self.fd, 40, 1, {7: 1})
                            self.command[6] = grip_ticks
                            gripper_enabled = True
                        if manual:
                            if gripper_enabled:
                                step_limit = np.deg2rad(12.0) * min(now - last, 0.05) / COUNT_RAD
                                self.command[6] += np.clip(goal[6] - self.command[6], -step_limit, step_limit)
                                sync_write(self.fd, 42, 2, words(np.rint(self.command[6:]), [7]))
                            self._push_cycle(ticks, feedback, paused)
                            previous, last = ticks, now
                            self.stop.wait(0.005)
                            continue
                        active = slice(None) if gripper_enabled else slice(0, 6)
                        if np.max(abs(self.command[active] - all_ticks[active])) * COUNT_RAD > np.deg2rad(8.0):
                            raise RuntimeError('右主臂位置反馈与命令偏差超限')
                        lower = all_ticks - MAX_DEFLECTION / COUNT_RAD
                        upper = all_ticks + MAX_DEFLECTION / COUNT_RAD
                        # Bound the tracking target before adding gravity position bias.
                        goal = np.clip(goal, lower, upper)
                        if self.gravity is not None:
                            model_q = tick_delta(ticks, self.model_zero) * self.model_signs * COUNT_RAD
                            torque = self.gravity(model_q, call_timeout=0.03)
                            bias = gravity_bias_ticks(torque, self.model_signs, self.gravity_joint_gains)
                            self.last_bias = min(1.0, (now - gravity_started) / 2.0) * bias
                            goal[:6] = np.clip(goal[:6] + self.last_bias,
                                               self.session.lower[:6], self.session.upper[:6])
                            if time.monotonic() - stamp > TIMEOUT:
                                raise RuntimeError('右主臂重力补偿期间目标超时')
                            with self.lock:
                                if (self.must_release or self.target is None or self.target[2] != paused
                                        or (self.target[0] is None) != manual):
                                    previous, last = ticks, now
                                    continue
                        rate = SPEED if tracking else np.deg2rad(12.0)
                        step_limit = rate * min(now - last, 0.05) / COUNT_RAD
                        if pause_approach is not None and paused:
                            arm_steps = pause_approach.steps(error, now - last)
                            step_limit = np.r_[arm_steps, np.deg2rad(12.0) * min(now - last, 0.05)] / COUNT_RAD
                        self.command += np.clip(goal - self.command, -step_limit, step_limit)
                        sync_write(self.fd, 42, 2, words(np.rint(self.command[active]), self.session.ids[active]))
                        with self.lock:
                            self.guiding = False
                previous, last = ticks, now
                self.stop.wait(0.005)
        except BaseException as exc:
            self.error = repr(exc)
        finally:
            try:
                self.session.disable()
                self.enabled.clear()
                self.released.set()
            except Exception as exc:
                self.error = f'{self.error or ""} 右主臂卸力未确认：{exc}'
