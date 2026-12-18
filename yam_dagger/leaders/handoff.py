"""Leader alignment profile and independent push-to-release handoff controller."""
import numpy as np

COUNT_RAD = 2.0 * np.pi / 4096.0
PERIOD = 1.0 / 30.0
SPEED = 1.0                     # rad/s max policy mirroring slew rate
MAX_DEFLECTION = np.deg2rad(5)  # bounded command lead during alignment/mirroring
TIMEOUT = 0.15

# Bimanual DAgger readiness and alignment constants.
BIMANUAL_ALIGN_DEG = 6.0
BIMANUAL_SETTLE_DEG_S = 6.0
BIMANUAL_STALL_S = 16.0
PAUSE_ALIGN_DEG_S = 20.0
DEFAULT_DRAG_THRESHOLD_DEG = (1.0, 1.0)
DEFAULT_DRAG_RELEASE_S = 0.5


class PauseApproach:
    """Per-joint velocity-limited approach profile for explicit stopped-follower alignment."""

    RATE = np.deg2rad(PAUSE_ALIGN_DEG_S)
    ACCEL = RATE / 0.5
    CREEP = np.deg2rad(3.0)

    def __init__(self):
        self.rate = 0.0

    def steps(self, error, dt):
        dt = min(max(dt, 0.0), 0.05)
        self.rate = min(self.RATE, self.rate + self.ACCEL * dt)
        braking_rate = np.sqrt(2.0 * self.ACCEL * np.abs(error))
        return np.minimum(self.rate, np.maximum(self.CREEP, braking_rate)) * dt


class PushDetector:
    """Detect intentional human push per joint against learned resting pose and effort."""

    MIN_CHANGE_MA = np.r_[[20.0, 65.0, 65.0, 20.0, 20.0, 20.0], np.full(6, 52.0)]
    SETTLE = 0.2

    def __init__(self, threshold_deg, release_s, *, side):
        threshold = np.asarray(threshold_deg, dtype=float)
        if threshold.shape != (2,) or not np.all((threshold >= 0.18) & (threshold <= 3.0)):
            raise ValueError('左、右手拖阈值须在 [0.18, 3] 度内')
        if not 0.1 <= release_s <= 10.0:
            raise ValueError('手拖让力时间须在 [0.1, 10] 秒内')
        if side not in (0, 1):
            raise ValueError('side must be 0 (left) or 1 (right)')
        self.threshold = np.deg2rad(np.full(6, threshold[side]))
        self.min_change_ma = self.MIN_CHANGE_MA.reshape(2, 6)[side]
        self.signed_axes = 6 if side == 0 else 0
        self.release_s = float(release_s)
        self.rest = np.zeros(6)
        self.rest_ma = np.zeros(6)
        self.anchor = np.zeros(6)
        self.quiet = np.zeros(6)
        self.direction = np.zeros(6)
        self.confirmed = np.zeros(6, dtype=bool)

    def reset(self, actual):
        self.anchor[:] = actual
        self.quiet.fill(0.0)
        self.direction.fill(0.0)
        self.confirmed.fill(False)

    def update(self, actual, ma, dt, armed):
        dt = min(dt, PERIOD)
        moved = abs(actual - self.anchor) > 1.5 * COUNT_RAD
        self.anchor[moved] = actual[moved]
        learning = (self.quiet < self.SETTLE) | (not armed)
        self.quiet[learning & moved] = 0.0
        self.quiet[learning] += dt
        self.rest[learning] = actual[learning]
        self.rest_ma[learning] = ma[learning]

        offset = actual - self.rest
        sign = np.sign(offset)
        change = ma - self.rest_ma
        effort = abs(change) >= self.min_change_ma
        n = self.signed_axes
        effort[:n] &= change[:n] * sign[:n] < 0.0
        same = (self.direction != 0) & (sign == self.direction)
        push = ~learning & effort & (abs(offset) >= self.threshold)
        self.confirmed = push & same
        self.direction = np.where(push, sign, 0.0)


class HandoffFade:
    """Smoothly fade servo current ceiling and position stiffness to zero before torque-off."""

    def __init__(self, seconds):
        self.seconds = float(seconds)
        self.max_step_fraction = min(0.15, max(0.05, 0.075 / self.seconds))
        self.start_ma = None
        self.limit_ma = None
        self.progress = 0.0
        self.low_samples = 0
        self.off = False

    @staticmethod
    def remaining(x):
        t = min(x, 1.0 - x)
        if t < 0.25:
            u = 4.0 * t
            area = 0.25 * u**3 * (1.0 - 0.5 * u)
        else:
            area = t - 0.125
        fraction = area / 0.75
        return 1.0 - fraction if x <= 0.5 else fraction

    def advance(self, dt):
        self.progress = min(1.0, self.progress + min(dt / self.seconds, self.max_step_fraction))
        return self.remaining(self.progress)

    def update(self, measured_ma, dt):
        if self.off:
            return
        measured_ma = abs(measured_ma)
        if self.start_ma is None:
            self.limit_ma = self.start_ma = 1.15 * measured_ma + 25.0
        else:
            self.limit_ma = self.start_ma * self.advance(dt)
        if self.progress == 1.0:
            self.low_samples = self.low_samples + 1 if np.max(measured_ma) <= 15.0 else 0
            self.off = self.low_samples >= 3

    def ceiling_counts(self, caps, units):
        u = min(1.0, 4.0 * self.progress)
        headroom = np.maximum(caps * units - self.start_ma, 0.0)
        ma = self.limit_ma + headroom * self.remaining(u)
        return np.clip(np.ceil(ma / units), 1, caps).astype(int)


class SideRelease:
    """Per-side push detection and fade, optionally followed by left current control."""

    def __init__(self, side, thresholds=DEFAULT_DRAG_THRESHOLD_DEG,
                 seconds=DEFAULT_DRAG_RELEASE_S, *, stiffness=0.5, after_push='off'):
        if not 0.1 <= stiffness <= 1.0:
            raise ValueError('手拖刚度系数须在 [0.1, 1] 内')
        if after_push not in ('gravity', 'off') or (side != 0 and after_push != 'off'):
            raise ValueError('after_push 仅支持 off 或 gravity，且仅左主臂可用 gravity')
        self.after_push = after_push
        self.name = ('左', '右')[side]
        self.detector = PushDetector(thresholds, seconds, side=side)
        self.stiffness = float(stiffness)
        self.previous = self.stamp = None
        self.dt = PERIOD
        self.measured_ma = None
        self.reset()

    def reset(self):
        self.stage = 'policy'
        self.fade = None
        self.hold_goal = self.last_goal = self.spring_origin = None
        self.limits = None
        self.wait_start = 0.0
        self.wait_reported = False
        self.steady_position = self.switch_position = None
        self.gravity_fraction = 0.0

    @property
    def in_gravity(self):
        return self.stage in ('switching', 'ramping', 'gravity')

    @property
    def stiffness_fraction(self):
        if self.stage in ('policy', 'hold'):
            return 1.0
        if self.stage == 'armed':
            return self.stiffness
        if self.stage == 'fading' and self.fade is not None:
            return self.stiffness * self.fade.remaining(self.fade.progress)
        return 0.0

    def _yield_position(self, position, write_goal, *, verify=False):
        if self.spring_origin is None:
            delta = position - self.detector.rest
            travel = np.sign(delta) * np.maximum(abs(delta) - COUNT_RAD, 0.0)
            shift = (1.0 - self.stiffness) * np.clip(travel, -self.detector.threshold, self.detector.threshold)
            goal = self.hold_goal + shift
            if self.fade is not None:
                self.spring_origin = goal - (1.0 - self.stiffness) * position
        else:
            goal = self.spring_origin + (1.0 - self.stiffness) * position
        if self.fade is not None:
            goal = position + self.fade.remaining(self.fade.progress) * (goal - position)
        goal = np.clip(goal, np.minimum(self.hold_goal, position), np.maximum(self.hold_goal, position))
        goal = np.rint(goal / COUNT_RAD) * COUNT_RAD
        if verify or not np.array_equal(goal, self.last_goal):
            write_goal(goal)
            self.last_goal = goal

    def observe(self, stamp, position, measured_ma=None):
        if not np.isfinite(position).all():
            raise RuntimeError(self.name + '主臂编码器无效')
        dt = stamp - self.stamp if self.stamp is not None else PERIOD
        self.dt = dt
        if self.stage != 'policy':
            if not 0 < dt <= TIMEOUT:
                raise RuntimeError(self.name + '主臂手拖采样超时')
            if self.stage == 'switching':
                shift = np.rad2deg(position - self.switch_position)
                axis = int(np.argmax(abs(shift)))
                if abs(shift[axis]) > 3.0:
                    raise RuntimeError(f'左主臂切换重力补偿时 J{axis + 1} 偏移 {shift[axis]:+.2f}°，'
                                       '超过 3°，请托稳并检查编码器圈数')
            delta = np.rad2deg(position - self.previous)
            axis = int(np.argmax(abs(delta)))
            if abs(delta[axis]) > 45.0:
                raise RuntimeError(f'主臂编码器跳变，{self.name} J{axis + 1} '
                                   f'{delta[axis]:+.2f}° / {dt * 1000:.1f} ms')
        self.previous, self.stamp = position.copy(), stamp
        if measured_ma is not None:
            if np.shape(measured_ma) != (6,) or not np.isfinite(measured_ma).all():
                raise RuntimeError(self.name + '主臂电流反馈无效')
            self.measured_ma = np.asarray(measured_ma, dtype=float).tolist()

    def update(self, position, feedback_ma, load_ma, armed, caps, units, set_cap, disable,
               *, held_goal, write_goal):
        if self.stage == 'policy':
            if np.shape(held_goal) != (6,) or not np.isfinite(held_goal).all():
                raise RuntimeError(self.name + '主臂保持目标无效')
            self.hold_goal = self.last_goal = np.rint(held_goal / COUNT_RAD) * COUNT_RAD
            self.detector.reset(position)
            self.stage = 'hold'
        if self.stage == 'off' or self.in_gravity:
            return
        if not np.isfinite(feedback_ma).all() or not np.isfinite(load_ma).all():
            raise RuntimeError(self.name + '主臂电流或重力估计异常')
        if self.stage not in ('fading', 'settling'):
            self.stage = 'armed' if armed else 'hold'
            self.detector.update(position, feedback_ma - load_ma, self.dt, armed)
            if not armed:
                self.hold_goal = self.last_goal
                return
            hits = np.flatnonzero(self.detector.confirmed)
            if not hits.size:
                self._yield_position(position, write_goal)
                return
            self.stage = 'fading'
            self.fade = HandoffFade(self.detector.release_s)
            trigger = ','.join(f'J{j + 1}' for j in hits)
            print(f'{self.name}主臂 {trigger} 触发渐进卸力，请承托。', flush=True)
        self.fade.update(feedback_ma, self.dt)
        first_minimum = self.stage == 'fading' and self.fade.progress == 1.0
        if self.stage == 'fading':
            counts = self.fade.ceiling_counts(caps, units)
            set_cap(counts)
            self.limits = (counts * units).tolist()
        self._yield_position(position, write_goal, verify=first_minimum)
        if self.fade.progress < 1.0:
            return
        if first_minimum:
            self.stage = 'settling'
            self.wait_start = self.stamp
        gravity = self.after_push == 'gravity'
        if first_minimum or (gravity and np.max(abs(position - self.steady_position)) > np.deg2rad(0.5)):
            self.steady_position = position.copy()
            self.steady_since = self.stamp
            self.fade.low_samples = 0
            self.fade.off = False
        # Continue checking fresh low-current samples throughout the quiet interval.
        if gravity and self.stamp - self.steady_since < 0.06:
            self.fade.off = False
        if self.fade.off:
            disable()
            if gravity:
                self.switch_position = position.copy()
                self.fade = HandoffFade(self.detector.release_s)  # Same curve, reversed for assist.
                self.limits = None
                self.stage = 'switching'
                print('左主臂已卸力，正在切换电流重力补偿，请托稳。', flush=True)
            else:
                self.limits = [0.0] * 6
                self.stage = 'off'
                print(f'RELEASED {self.name}主臂 J1–J6 已确认卸力，请持续承托。', flush=True)
            return
        if not self.wait_reported and self.stamp - self.wait_start >= 0.5:
            j = int(np.argmax(abs(feedback_ma)))
            print(f'{self.name}主臂等待托稳和低电流确认，最大实测电流 J{j + 1} '
                  f'{abs(feedback_ma[j]):.1f} mA。请暂时停住并承托。', flush=True)
            self.wait_reported = True
