"""Pinocchio inverse-dynamics workers for left (Dynamixel) and right (Feetech) Active GELLO leaders."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import select
import subprocess
import sys
from xml.etree import ElementTree as ET

import numpy as np

from yam_dagger.paths import PIN_PYTHON, RIGHT_LEADER_GRAVITY, RIGHT_LEADER_URDF, ROOT

LEFT_URDF = ROOT / 'vendor/yam_active_gello/gravity.urdf'
MOTOR_MA_PER_NM = np.array([1158.73, 1000.0, 1000.0, 1158.73, 1158.73, 1158.73])
RIGHT_JOINTS = (
    'J1_yaw', 'J2_pitch', 'J3', 'J4_output_assembly_hinge',
    'J5_drive_mount_hinge', 'J6_grip_output_hinge',
)
RIGHT_ARM_IDS = (1, 2, 3, 4, 5, 6)


def motor_to_model_signs(preset):
    signs = np.asarray(preset.get('motor_to_model_signs'))
    if signs.shape != (6,) or not np.isin(signs, [-1, 1]).all():
        raise ValueError('左主臂标定 motor_to_model_signs 需要六个已核实的方向值（±1）')
    return signs


def model_angles(raw, zero, signs):
    delta = (raw - zero) * signs
    return np.arctan2(np.sin(delta), np.cos(delta))


def right_model_zero(path=RIGHT_LEADER_GRAVITY):
    path = Path(path)
    if not path.is_file():
        raise ValueError(f'右主臂缺少重力模型标定文件：{path}')
    data = json.loads(path.read_text(encoding='utf-8'))
    zero = np.asarray(data['model_zero_ticks'], dtype=float)
    signs = np.asarray(data['encoder_to_model'])
    if (data.get('joint_servo_ids') != list(RIGHT_ARM_IDS) or zero.shape != (6,)
            or not np.isfinite(zero).all() or signs.shape != (6,) or not np.isin(signs, [-1, 1]).all()):
        raise ValueError(f'右主臂重力模型标定无效：{path}')
    return zero, signs


def feetech_dynamics_xml(urdf=RIGHT_LEADER_URDF):
    """Build the calibrated 6-DOF Feetech CAD dynamics XML (J7 mass fixed to handle)."""
    from scipy.spatial.transform import Rotation

    robot = ET.parse(urdf).getroot()
    for link in robot.findall('link'):
        for geometry in link.findall('collision') + link.findall('visual'):
            link.remove(geometry)
    joints = {joint.get('name'): joint for joint in robot.findall('joint')}
    if set(joints) != {*RIGHT_JOINTS, 'J7_press'}:
        raise ValueError(f'飞特主臂模型关节无效：{urdf}')
    joints['J7_press'].set('type', 'fixed')
    offsets = np.deg2rad([0.0, 110.0, 90.0, 0.0, 0.0, 0.0])
    signs = [-1, -1, 1, 1, -1, 1]
    for name, offset, sign in zip(RIGHT_JOINTS, offsets, signs):
        joint = joints[name]
        axis = joint.find('axis')
        direction = np.array(axis.get('xyz').split(), dtype=float)
        if offset:
            origin = joint.find('origin')
            frame = Rotation.from_euler('xyz', np.array(origin.get('rpy').split(), dtype=float))
            rotation = Rotation.from_rotvec(offset * direction / np.linalg.norm(direction))
            origin.set('rpy', ' '.join(map(str, (frame * rotation).as_euler('xyz'))))
        axis.set('xyz', ' '.join(map(str, sign * direction)))
    return ET.tostring(robot, encoding='unicode')


class LeftPinocchioGravityModel:
    def __init__(self, preset, urdf=LEFT_URDF):
        import pinocchio as pin
        self.pin = pin
        self.signs = motor_to_model_signs(preset)
        self.model = pin.buildModelFromUrdf(str(urdf))
        if list(self.model.names)[1:] != [f'joint{j}' for j in range(1, 7)] or (self.model.nq, self.model.nv) != (6, 6):
            raise ValueError('Expected a fixed-base model ordered joint1 through joint6.')
        self.model.gravity.linear = np.array([0.0, 0.0, -9.81])
        self.data = self.model.createData()
        self.zero = np.zeros(6)

    def motor_current_ma(self, raw, *, zero, gain):
        q = model_angles(raw, zero, self.signs)
        tau = self.pin.rnea(self.model, self.data, q, self.zero, self.zero).copy()
        return tau * self.signs * MOTOR_MA_PER_NM * gain


class RightPinocchioGravityModel:
    def __init__(self, urdf=RIGHT_LEADER_URDF):
        import pinocchio as pin
        self.pin = pin
        self.model = pin.buildModelFromXML(feetech_dynamics_xml(urdf))
        if self.model.nv != 6 or list(self.model.names)[1:] != list(RIGHT_JOINTS):
            raise ValueError(f'飞特主臂动力学模型关节顺序无效：{urdf}')
        self.model.gravity.linear = np.array([0.0, 0.0, -9.81])
        self.data = self.model.createData()
        self.neutral = pin.neutral(self.model)

    def gravity_torque_nm(self, model_q):
        q = self.pin.integrate(self.model, self.neutral, np.asarray(model_q, dtype=float))
        return self.pin.computeGeneralizedGravity(self.model, self.data, q).copy()


@contextmanager
def _pipe_worker(command, warmup_vec, *, timeout=0.05, label='Pinocchio'):
    env = {**os.environ, 'PYTHONPATH': str(ROOT)}
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          bufsize=0, start_new_session=True, env=env) as proc:
        def call(vec, call_timeout=timeout):
            arr = np.asarray(vec, dtype='<f8')
            if arr.shape != (6,) or not np.isfinite(arr).all():
                raise ValueError(f'{label} 输入需要 6 个有限数值')
            proc.stdin.write(arr.tobytes())
            if not select.select([proc.stdout], [], [], call_timeout)[0]:
                raise RuntimeError(f'{label} 重力计算超时')
            data = os.read(proc.stdout.fileno(), 48)
            if len(data) != 48:
                raise RuntimeError(f'{label} 计算进程异常退出')
            values = np.frombuffer(data, dtype='<f8')
            if not np.isfinite(values).all():
                raise RuntimeError(f'{label} 重力输出无效')
            return values.copy()

        try:
            call(warmup_vec, call_timeout=15.0)
            yield call
        finally:
            if proc.poll() is None:
                proc.kill()


@contextmanager
def pinocchio_current(serial, preset, offsets, gains, *, timeout=0.05):
    """Spawn left-arm Pinocchio worker returning signed motor current (mA) for 6 encoder rads."""
    command = [str(PIN_PYTHON), str(Path(__file__).resolve()), 'left', serial, str(preset), *map(str, gains)]
    with _pipe_worker(command, offsets, timeout=timeout, label='左主臂 Pinocchio') as call:
        yield call


@contextmanager
def right_pinocchio_torque(urdf=RIGHT_LEADER_URDF, *, timeout=0.05):
    """Spawn right-arm Pinocchio worker returning generalized gravity torque (Nm) for 6 model rads."""
    command = [str(PIN_PYTHON), str(Path(__file__).resolve()), 'right', str(urdf)]
    with _pipe_worker(command, np.zeros(6), timeout=timeout, label='右主臂 Pinocchio') as call:
        yield call


def _serve_stdin():
    side = sys.argv[1]
    if side == 'left':
        serial = sys.argv[2]
        preset = json.loads(Path(sys.argv[3]).read_text(encoding='utf-8'))
        if preset['serial'] != serial:
            raise ValueError(f'Calibration serial mismatch: {preset["serial"]} != {serial}')
        offsets = np.asarray(preset['offsets_rad'], dtype=float)
        gains = np.array(sys.argv[4:], dtype=float)
        if gains.shape != (6,) or not np.isfinite(gains).all() or (gains < 0).any():
            raise ValueError('Expected six finite nonnegative gravity gains')
        model = LeftPinocchioGravityModel(preset)
        compute = lambda raw: model.motor_current_ma(raw, zero=offsets, gain=gains)
    elif side == 'right':
        urdf = Path(sys.argv[2]) if len(sys.argv) > 2 else RIGHT_LEADER_URDF
        model = RightPinocchioGravityModel(urdf)
        compute = model.gravity_torque_nm
    else:
        raise ValueError(f'Unknown worker side: {side}')

    while payload := sys.stdin.buffer.read(48):
        vec = np.frombuffer(payload, dtype='<f8')
        if vec.shape != (6,) or not np.isfinite(vec).all():
            raise ValueError('Invalid six-axis input sample')
        out = compute(vec)
        sys.stdout.buffer.write(np.asarray(out, dtype='<f8').tobytes())
        sys.stdout.buffer.flush()


if __name__ == '__main__':
    _serve_stdin()
