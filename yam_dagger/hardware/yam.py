"""Direct i2rt dual-arm wrapper with atomic MIT command publishing and homing."""
import logging
import time
import numpy as np


def command_state_atomic(robot, position, velocity):
    """Publish one complete MIT command under the SDK's command lock."""
    from i2rt.robots.motor_chain_robot import JointCommands, MotorChainRobot
    if not isinstance(robot, MotorChainRobot):
        robot.command_joint_state({'pos': position, 'vel': velocity})
        return
    n = len(robot.motor_chain)
    pos = robot._clip_robot_joint_pos_command(position.copy())
    with robot._command_lock:
        robot._commands = JointCommands(
            torques=np.zeros(n),
            pos=robot.remapper.to_robot_joint_pos_space(pos),
            vel=robot.remapper.to_robot_joint_vel_space(velocity.copy()),
            kp=robot._kp.copy(),
            kd=robot._kd.copy(),
        )


def gravity_overrides(config, side):
    value = config.get(f'{side}_gravity')
    if value is None:
        return {}
    out = {}
    if value.get('ee_mass') is not None:
        mass = float(value['ee_mass'])
        if not np.isfinite(mass) or not 0.2 <= mass <= 2.0:
            raise ValueError(f'{side}_gravity.ee_mass must be 0.2..2.0 kg, got {mass}')
        out['ee_mass'] = mass
    if value.get('gravity_comp_factor') is not None:
        factor = np.asarray(value['gravity_comp_factor'], dtype=float)
        if factor.shape != (6,) or not np.isfinite(factor).all() or (factor < 0.5).any() or (factor > 1.5).any():
            raise ValueError(f'{side}_gravity.gravity_comp_factor must be six values in 0.5..1.5')
        out['gravity_comp_factor'] = factor
    return out


class YamPair:
    def __init__(self, config, sim=False, factory=None):
        if config['left_channel'] == config['right_channel']:
            raise ValueError('Left and right arms require distinct CAN interfaces')
        from i2rt.robots.get_robot import get_yam_robot
        from i2rt.robots.utils import ArmType, GripperType
        self.arms = {}
        self.active_arms = config.get('active_arms', 'both')
        try:
            overrides = {side: gravity_overrides(config, side) for side in ('left', 'right')}
            for side in ('left', 'right'):
                limits = config[f'{side}_gripper_limits']
                self.arms[side] = (factory or get_yam_robot)(
                    channel=config[f'{side}_channel'],
                    arm_type=ArmType.YAM_PRO,
                    gripper_type=GripperType.from_string_name(config['gripper_type']),
                    zero_gravity_mode=True,
                    sim=sim,
                    gripper_limits_override=None if limits is None else np.asarray(limits, dtype=float),
                    **overrides[side],
                )
            self.initial = self.feedback()['position'].copy()
            self.last_target = self.initial.copy()
            self.info = {side: arm.get_robot_info() for side, arm in self.arms.items()}
            for side in self.info:
                self.info[side]['ee_mass'] = overrides[side].get('ee_mass')
        except BaseException:
            self.close()
            raise

    def feedback(self):
        readings = {}
        values = {name: [] for name in ('position', 'velocity', 'effort')}
        for side, arm in self.arms.items():
            start = time.monotonic()
            obs = {k: np.asarray(v).copy() for k, v in arm.get_observations().items()}
            readings[side] = {'read_started': start, 'read_finished': time.monotonic(), **obs}
            for output, suffix in [('position', 'pos'), ('velocity', 'vel'), ('effort', 'eff')]:
                joint, gripper = obs[f'joint_{suffix}'], obs[f'gripper_{suffix}']
                if joint.shape != (6,) or gripper.shape != (1,):
                    raise ValueError(f'{side}: expected 6 arm joints and 1 gripper for {output}')
                value = np.concatenate([joint, gripper])
                if not np.isfinite(value).all():
                    raise ValueError(f'{side}: non-finite {output} feedback')
                values[output].append(value)
        return {**{k: np.concatenate(v) for k, v in values.items()}, 'arms': readings}

    def prepare_targets(self, actions):
        target = np.asarray(actions, dtype=np.float64).copy()
        if target.shape[-1:] != (14,) or not np.isfinite(target).all():
            raise ValueError('Expected finite 14-dimensional targets')
        for side, offset in [('left', 0), ('right', 7)]:
            limits = self.info[side].get('joint_limits')
            if limits is not None:
                limits = np.asarray(limits)
                target[..., offset:offset + 6] = np.clip(target[..., offset:offset + 6], limits[:, 0], limits[:, 1])
            target[..., offset + 6] = np.clip(target[..., offset + 6], 0.0, 1.0)
        return target

    def joint_bounds(self):
        return np.concatenate([np.asarray(self.info[side]['joint_limits'], dtype=float)
                               for side in ('left', 'right')])

    def command(self, target, velocity=None):
        target = np.asarray(target, dtype=np.float64)
        if target.shape != (14,) or not np.isfinite(target).all():
            raise ValueError('Expected one finite 14-dimensional command')
        if velocity is not None:
            velocity = np.asarray(velocity, dtype=np.float64)
            if velocity.shape != (14,) or not np.isfinite(velocity).all():
                raise ValueError('Expected fourteen finite velocity targets')
            if np.any(velocity[[6, 13]]):
                raise ValueError('Gripper velocity targets must remain zero')
            bounds = self.joint_bounds()
            q = target[np.r_[0:6, 7:13]]
            if (q < bounds[:, 0] - 1e-8).any() or (q > bounds[:, 1] + 1e-8).any():
                raise ValueError('Planned position would be clipped by the SDK')
        timings = {}
        for side, offset in [('left', 0), ('right', 7)]:
            begin = time.monotonic()
            if velocity is None:
                self.arms[side].command_joint_pos(target[offset:offset + 7].copy())
            else:
                command_state_atomic(self.arms[side], target[offset:offset + 7], velocity[offset:offset + 7])
            self.last_target[offset:offset + 7] = target[offset:offset + 7]
            timings[side] = {'call_started': begin, 'call_finished': time.monotonic()}
        return timings

    def hold(self):
        self.command(self.last_target.copy())

    def home(self, duration=5.0, gripper=1.0, stop_requested=lambda: False, on_step=None):
        """Smoothly move both arms to 0 rad and verify completion."""
        if not np.isfinite(duration) or duration <= 0:
            raise ValueError('Home duration must be positive and finite')
        if not np.isfinite(gripper) or not 0 <= gripper <= 1:
            raise ValueError('Home gripper opening must be in [0, 1]')
        initial = self.feedback()['position'].copy()
        target = np.zeros(14)
        target[[6, 13]] = gripper
        started = time.monotonic()
        while True:
            if stop_requested():
                return False
            fraction = min(1.0, (time.monotonic() - started) / duration)
            blend = fraction**3 * (10 - 15 * fraction + 6 * fraction**2)
            reference = initial + blend * (target - initial)
            timings = self.command(reference)
            if on_step is not None:
                on_step({'phase': 'home', 'fraction': fraction, 'sdk_input_target': reference,
                         'command_calls': timings, 'feedback': self.feedback()})
            if fraction == 1.0:
                break
            time.sleep(1.0 / 30.0)
        settled = time.monotonic() + 1.0
        while time.monotonic() < settled:
            if stop_requested():
                return False
            if on_step is not None:
                on_step({'phase': 'home_settle', 'sdk_input_target': target, 'feedback': self.feedback()})
            time.sleep(1.0 / 30.0)
        actual = self.feedback()['position']
        joints = np.r_[0:6, 7:13]
        joint_error = float(np.max(np.abs(actual[joints] - target[joints])))
        gripper_error = float(np.max(np.abs(actual[[6, 13]] - target[[6, 13]])))
        if joint_error > 0.05 or gripper_error > 0.1:
            raise RuntimeError(f'Home target not reached: joint error {joint_error:.4f} rad, '
                               f'gripper error {gripper_error:.4f}')
        self.initial = target.copy()
        return True

    def close(self):
        errors = []
        for arm in self.arms.values():
            try:
                arm.close()
            except Exception as exc:
                errors.append(repr(exc))
        self.arms.clear()
        if errors:
            logging.error('SDK close errors: %s', errors)
