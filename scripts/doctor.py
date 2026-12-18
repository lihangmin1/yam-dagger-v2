"""Offline station deployment checker (`bash launch.sh doctor`)."""
import os
import shutil
import subprocess
import sys

from yam_dagger.leaders.dynamixel import Calibration, calibration_path
from yam_dagger.leaders.pinocchio_worker import LEFT_URDF, motor_to_model_signs, right_model_zero
from yam_dagger.policy.models import normalization_hash, resolve_model
from yam_dagger.paths import (
    CONFIG_PATH,
    LEFT_LEADER_SERIAL,
    OPENPI,
    PIN_PYTHON,
    POLICY_RUNTIME,
    ROOT,
    TRAINING_VENV,
    load_config,
    project_path,
)


def main():
    failures = []

    def check(label, ok):
        print(('OK   ' if ok else 'FAIL ') + label)
        if not ok:
            failures.append(label)

    def test_python(label, executable, code, *, pythonpath=str(ROOT)):
        env = os.environ.copy()
        if pythonpath is None:
            env.pop('PYTHONPATH', None)
        else:
            env['PYTHONPATH'] = pythonpath
        try:
            res = subprocess.run([str(executable), '-c', code], cwd=ROOT, env=env,
                                 capture_output=True, text=True, timeout=45)
            check(label, res.returncode == 0)
            if res.returncode and res.stderr:
                print('     ' + res.stderr.strip().splitlines()[-1])
        except (OSError, subprocess.TimeoutExpired) as exc:
            check(label, False)
            print('     ' + str(exc))

    test_python('Web UI 运行时 (psutil/numpy/PIL/yam_dagger.web)', os.environ['YAM_UI_PYTHON'],
                'import psutil, numpy, PIL, yam_dagger.web.server, yam_dagger.web.services')
    test_python('机械臂/主臂/采集/回放运行时', sys.executable,
                'import i2rt.robots.get_robot, ruckig, mcap, scipy, dynamixel_sdk, serial, '
                'yam_dagger.capture.runner, yam_dagger.capture.replay, yam_dagger.hardware.daemon',
                pythonpath=os.environ.get('PYTHONPATH'))
    test_python('Pinocchio 双主臂动力学', PIN_PYTHON,
                'import pinocchio, scipy, numpy, yam_dagger.leaders.pinocchio_worker')
    test_python('OpenPI / JAX 模型服务运行时', POLICY_RUNTIME / '.venv/bin/python',
                'import yam_dagger.policy.adapter, yam_dagger.policy.server, openpi.models.pi0_config, jax, sentencepiece')
    check('OpenPI 源码目录', (OPENPI / 'src/openpi').is_dir())
    check('FFmpeg 可执行文件', bool(shutil.which('ffmpeg') or next(
        (TRAINING_VENV / 'lib').glob('python*/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-*'), None)))

    def verify(label, fn):
        try:
            fn()
        except (KeyError, ValueError, TypeError, OSError) as exc:
            check(f'{label}，{exc}', False)
        else:
            check(label, True)

    if not CONFIG_PATH.is_file():
        check('缺少 config.json，请先运行 bash scripts/setup.sh init', False)
        return 1
    cfg = load_config(CONFIG_PATH)
    dc = cfg.get('dagger', {})
    check('config.json 基本字段', {'left_channel', 'right_channel', 'trajectory', 'dagger'} <= cfg.keys())

    def cameras():
        cams = load_config(project_path(dc['cameras_preset']))
        if (set(cams) != {'cam_high', 'cam_left_wrist', 'cam_right_wrist'}
                or any(not v.get('device') or not v.get('serial') or v['serial'].startswith('REPLACE_')
                       for v in cams.values())):
            raise ValueError('请填入三路相机的设备节点和序列号')

    def left():
        path = calibration_path(LEFT_LEADER_SERIAL)
        Calibration.load(LEFT_LEADER_SERIAL, path)
        motor_to_model_signs(load_config(path))

    def right():
        cal = load_config(project_path(dc['right_leader_preset']))
        if (not cal['port'] or cal['baud'] <= 0 or len(cal['gripper_ticks']) != 2
                or not all(isinstance(cal['zero_ticks'][str(i)], int) for i in range(1, 7))):
            raise ValueError('请检查右臂串口、零位和夹爪标定')

    def checkpoint():
        step, norm = resolve_model(project_path(dc['model_checkpoint']), dc['model_norm_relative'])
        if int(step.name) != int(dc['model_step']):
            raise ValueError('model_step 与模型目录不一致')
        normalization_hash(step, norm, dc['model_norm_sha256'])

    verify('三路相机配置', cameras)
    verify('左主臂标定与重力方向', left)
    verify('右主臂标定', right)
    verify('右主臂重力标定', lambda: right_model_zero(project_path(dc['right_gravity_preset'])))
    check('左主臂 URDF 动力学模型', LEFT_URDF.is_file())
    check('右主臂 URDF 动力学模型', (ROOT / 'feetech_gello_description/active_gello.urdf').is_file())
    check('PaliGemma 分词器', (POLICY_RUNTIME / 'paligemma_tokenizer.model').is_file())
    verify('默认 DAgger 模型与归一化文件', checkpoint)
    print('仅做离线依赖和配置检查，未打开相机、串口、CAN 或 GPU。')
    return int(bool(failures))


if __name__ == '__main__':
    raise SystemExit(main())
