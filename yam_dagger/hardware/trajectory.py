"""Bounded 30 Hz joint references (Ruckig), shared by DAgger teleop, replay, and daemon braking."""
from dataclasses import dataclass
import numpy as np

ARM = np.r_[0:6, 7:13]
GRIPPER = np.array([6, 13])
DT = 1.0 / 30.0
DEFAULT_LIMITS = {
    'max_velocity': [2.0] * 6,
    'max_acceleration': [10.0] * 6,
    'max_jerk': [50.0] * 6,
    'command_timeout': 0.15,
}


def limits_from_config(config):
    source = config.get('trajectory', {})
    result = {}
    for name in ('max_velocity', 'max_acceleration', 'max_jerk'):
        value = np.asarray(source.get(name, DEFAULT_LIMITS[name]), dtype=float)
        if value.shape != (6,) or not np.isfinite(value).all() or (value <= 0).any():
            raise ValueError(f'trajectory.{name} requires six positive finite values')
        result[name] = value.tolist()
    timeout = float(source.get('command_timeout', DEFAULT_LIMITS['command_timeout']))
    if not np.isfinite(timeout) or not 2 * DT <= timeout <= 1.0:
        raise ValueError('trajectory.command_timeout must be in [2/30, 1] seconds')
    result['command_timeout'] = timeout
    return result


def vector(value, name):
    value = np.asarray(value, dtype=float)
    if value.shape != (14,) or not np.isfinite(value).all():
        raise ValueError(f'{name} requires 14 finite values')
    return value.copy()


@dataclass
class Reference:
    position: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray

    def copy(self):
        return Reference(*(x.copy() for x in (self.position, self.velocity, self.acceleration)))


class JointTravelError(ValueError):
    def __init__(self, axes, low, high, bounds):
        self.axes = axes
        details = []
        for i in np.flatnonzero(axes):
            side = 'left' if i < 6 else 'right'
            details.append(f'{side} J{i % 6 + 1}: path [{low[i]:.6f}, {high[i]:.6f}], '
                           f'allowed [{bounds[i, 0]:.6f}, {bounds[i, 1]:.6f}] rad')
        super().__init__('Stopping or motion trajectory would exceed SDK joint bounds: ' + ', '.join(details))


class JointPlanner:
    REVISION = 'rolling_position_tail_preview_v4'
    LOOKAHEAD_STEPS = 3

    def __init__(self, limits, joint_bounds):
        import ruckig
        self.rk = ruckig
        self.limits = limits_from_config({'trajectory': limits})
        self.bounds = np.asarray(joint_bounds, dtype=float)
        if (self.bounds.shape != (12, 2) or not np.isfinite(self.bounds).all()
                or (self.bounds[:, 0] >= self.bounds[:, 1]).any()):
            raise ValueError('Expected twelve ordered, finite joint bounds')
        self.generator = ruckig.Ruckig(12, DT)
        self.state = None
        self.catchup_adjustments = 0

    def validate(self, state):
        for name in ('position', 'velocity', 'acceleration'):
            vector(getattr(state, name), name)
        q = state.position[ARM]
        if (q < self.bounds[:, 0] - 1e-8).any() or (q > self.bounds[:, 1] + 1e-8).any():
            raise ValueError('Planned position exceeds SDK joint bounds')
        if (state.position[GRIPPER] < 0).any() or (state.position[GRIPPER] > 1).any():
            raise ValueError('Gripper position must be in [0, 1]')
        for name, field in [('max_velocity', 'velocity'), ('max_acceleration', 'acceleration')]:
            if (np.abs(getattr(state, field)[ARM]) > np.tile(self.limits[name], 2) + 1e-7).any():
                raise ValueError(f'Planned {field} exceeds configured limit')
        if np.any(state.velocity[GRIPPER]) or np.any(state.acceleration[GRIPPER]):
            raise ValueError('Grippers use position control with zero velocity target')

    def start(self, position, velocity=None):
        q = vector(position, 'position')
        v = np.zeros(14) if velocity is None else vector(velocity, 'velocity')
        v[GRIPPER] = 0
        self.state = Reference(q, v, np.zeros(14))
        self.catchup_adjustments = 0
        self.validate(self.state)
        self.brake(self.state)

    def _calculate(self, state, target=None, stop=False, independent_joints=None):
        inp = self.rk.InputParameter(12)
        inp.current_position = state.position[ARM].tolist()
        inp.current_velocity = state.velocity[ARM].tolist()
        inp.current_acceleration = state.acceleration[ARM].tolist()
        inp.max_velocity = self.limits['max_velocity'] * 2
        inp.max_acceleration = self.limits['max_acceleration'] * 2
        inp.max_jerk = self.limits['max_jerk'] * 2
        inp.target_velocity = [0.0] * 12
        inp.target_acceleration = [0.0] * 12
        if stop:
            inp.control_interface = self.rk.ControlInterface.Velocity
        else:
            inp.target_position = target[ARM].tolist()
            if independent_joints is not None:
                inp.per_dof_synchronization = [
                    self.rk.Synchronization.No if ind else self.rk.Synchronization.Time
                    for ind in independent_joints]
        trajectory = self.rk.Trajectory(12)
        result = self.generator.calculate(inp, trajectory)
        if result not in (self.rk.Result.Working, self.rk.Result.Finished):
            raise RuntimeError(f'Ruckig trajectory generation failed: {result}')
        return trajectory

    @staticmethod
    def sample(trajectory, seconds, gripper_position):
        q, v, a = trajectory.at_time(min(max(0.0, seconds), trajectory.duration))
        if seconds >= trajectory.duration:
            v, a = np.zeros(12), np.zeros(12)
        state = Reference(np.zeros(14), np.zeros(14), np.zeros(14))
        state.position[ARM], state.velocity[ARM], state.acceleration[ARM] = q, v, a
        state.position[GRIPPER] = gripper_position
        return state

    def brake(self, state):
        self.validate(state)
        trajectory = self._calculate(state, stop=True)
        self._check_travel(trajectory)
        return trajectory

    def _check_travel(self, trajectory):
        extrema = trajectory.position_extrema
        low = np.array([e.min for e in extrema])
        high = np.array([e.max for e in extrema])
        outside = (low < self.bounds[:, 0] - 1e-8) | (high > self.bounds[:, 1] + 1e-8)
        if outside.any():
            raise JointTravelError(outside, low, high, self.bounds)

    def _step_toward(self, target, independent, grippers):
        trajectory = self._calculate(self.state, target, independent_joints=independent)
        self._check_travel(trajectory)
        candidate = self.sample(trajectory, DT, grippers)
        self.brake(candidate)
        return candidate

    def plan_teleop_step(self, target):
        """Commit one human reference. Return True if this tick fell back to the prior stop path."""
        target = vector(target, 'teleop target')
        try:
            self.plan(target[None])
        except self.rk.RuckigError as exc:
            if 'error in step 2 in dof:' not in str(exc) or 'for t sync:' not in str(exc):
                raise
            self.validate(Reference(target, np.zeros(14), np.zeros(14)))
            stop = self.brake(self.state)
            replacement = self.sample(stop, DT, target[GRIPPER])
            self.brake(replacement)
            self.state = replacement
            return True
        return False

    def _rolling_target(self, desired, index):
        last = min(index + self.LOOKAHEAD_STEPS, len(desired) - 1)
        target = desired[last].copy()
        window = desired[index:last + 1, ARM]
        if len(window) < 2:
            return target, np.zeros(12, dtype=bool)
        delta = np.diff(window, axis=0)
        span = window[-1] - window[0]
        direction = np.zeros(12)
        direction[(delta >= -1e-8).all(axis=0) & (span > 1e-8)] = 1
        direction[(delta <= 1e-8).all(axis=0) & (span < -1e-8)] = -1

        stop = self.brake(self.state)
        stop_q = np.asarray(stop.at_time(stop.duration)[0])
        arm_target = target[ARM].copy()
        catchup = ((direction != 0)
                   & (direction * self.state.velocity[ARM] >= -1e-8)
                   & (direction * (arm_target - stop_q) < -1e-8))
        arm_target[catchup] = stop_q[catchup]
        target[ARM] = arm_target
        self.catchup_adjustments += int(catchup.sum())
        return target, catchup

    def plan(self, desired, lookahead=None):
        desired = np.asarray(desired, dtype=float)
        if desired.ndim != 2 or desired.shape[1] != 14 or not len(desired) or not np.isfinite(desired).all():
            raise ValueError('Expected finite (N, 14) desired positions')
        if self.state is None:
            raise RuntimeError('Initialize the planner before planning')
        window = desired
        if lookahead is not None:
            lookahead = np.asarray(lookahead, dtype=float)
            if (lookahead.ndim != 2 or lookahead.shape[1] != 14
                    or len(lookahead) > self.LOOKAHEAD_STEPS or not np.isfinite(lookahead).all()):
                raise ValueError('Expected at most LOOKAHEAD_STEPS finite preview positions')
            window = np.concatenate([desired, lookahead])
        positions, velocities, accelerations = [], [], []
        for index, target in enumerate(desired):
            rolling_target, catchup = self._rolling_target(window, index)
            grippers = target[GRIPPER]
            try:
                candidate = self._step_toward(rolling_target, catchup, grippers)
            except JointTravelError as violation:
                if ((rolling_target[ARM] < self.bounds[:, 0] - 1e-8) |
                        (rolling_target[ARM] > self.bounds[:, 1] + 1e-8)).any():
                    raise
                stop = self.brake(self.state)
                endpoints = np.asarray(stop.at_time(stop.duration)[0])
                rolling_target[ARM[violation.axes]] = endpoints[violation.axes]
                try:
                    candidate = self._step_toward(rolling_target, catchup | violation.axes, grippers)
                except JointTravelError:
                    candidate = self.sample(stop, DT, grippers)
                    self.brake(candidate)
            self.state = candidate
            positions.append(candidate.position)
            velocities.append(candidate.velocity)
            accelerations.append(candidate.acceleration)
        return tuple(np.asarray(items) for items in (positions, velocities, accelerations))


class TrajectoryStream:
    """Daemon-owned stream with a watchdog that safely brakes if a client disappears."""

    def __init__(self, send, limits, bounds):
        self.send = send
        self.planner = JointPlanner(limits, bounds)
        self.phase = 'idle'
        self.state = None
        self.last_received = None
        self.sequence = 0
        self.gain = 1.0
        self.stop_reason = None
        self.stop_trajectory = None
        self.raw = False

    def begin(self, position, velocity, gain, raw=False):
        if self.phase not in ('idle', 'held'):
            raise RuntimeError('Previous planned stream must finish stopping first')
        if not np.isfinite(gain) or not 0 <= gain <= 1:
            raise ValueError('velocity feedforward gain must be in [0, 1]')
        self.planner.start(position, velocity)
        self.state = self.planner.state.copy()
        self.gain = float(gain)
        self.sequence = 0
        self.last_received = None
        self.stop_reason = None
        self.raw = bool(raw)
        self.phase = 'armed'

    def submit(self, position, velocity, acceleration, sequence, now):
        if self.phase not in ('armed', 'streaming'):
            raise RuntimeError('Planned stream is closed; begin a new stream')
        if sequence != self.sequence:
            raise ValueError('Out-of-order planned reference')
        state = Reference(vector(position, 'position'), vector(velocity, 'velocity'),
                          vector(acceleration, 'acceleration'))
        self.planner.validate(state)
        self.planner.brake(state)
        if not self.raw:
            for field, limit in [('position', 'max_velocity'), ('velocity', 'max_acceleration'),
                                 ('acceleration', 'max_jerk')]:
                delta = np.abs(getattr(state, field)[ARM] - getattr(self.state, field)[ARM])
                if (delta > np.tile(self.planner.limits[limit], 2) * DT + 1e-7).any():
                    raise ValueError(f'Discontinuous planned {field}')
        timings = self.send(state.position, self.gain * state.velocity)
        self.state = state
        self.last_received = now
        self.sequence += 1
        self.phase = 'streaming'
        return timings

    def stop(self, now, reason='client_stop'):
        if self.phase in ('idle', 'held', 'braking'):
            return
        self.stop_reason = reason
        if self.phase == 'armed':
            self.phase = 'held'
            return
        self.stop_trajectory = self.planner.brake(self.state)
        self.stop_started = self.next_update = now
        self.phase = 'braking'
        self.tick(now)

    def tick(self, now):
        if self.phase == 'streaming' and now - self.last_received >= self.planner.limits['command_timeout']:
            self.stop(now, 'command_timeout')
        if self.phase != 'braking' or now + 1e-9 < self.next_update:
            return
        elapsed = now - self.stop_started
        self.state = self.planner.sample(self.stop_trajectory, elapsed, self.state.position[GRIPPER])
        if elapsed >= self.stop_trajectory.duration:
            self.state.velocity[:] = 0
            self.state.acceleration[:] = 0
            self.phase = 'held'
        self.send(self.state.position, self.gain * self.state.velocity)
        self.next_update = now + DT

    def status(self):
        return dict(phase=self.phase, sequence=self.sequence, stop_reason=self.stop_reason,
                    velocity_feedforward=self.gain, raw=self.raw,
                    position=None if self.state is None else self.state.position,
                    velocity=None if self.state is None else self.state.velocity)
