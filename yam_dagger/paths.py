"""Project paths, station configuration, and shared JSON/hardware constants."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LAUNCH = ROOT / 'launch.sh'
CONFIG_PATH = ROOT / 'config.json'
RUNS_DIR = ROOT / 'runs'


def project_path(value):
    """Resolve a path relative to this checkout without dereferencing venv python symlinks."""
    return ROOT / Path(value)


def env_path(name, default):
    return project_path(os.environ.get(name) or default)


POLICY_RUNTIME = env_path('YAM_POLICY_RUNTIME', 'runtime/policy')
OPENPI = env_path('YAM_OPENPI_ROOT', 'runtime/openpi')
PIN_PYTHON = env_path('YAM_PIN_PYTHON', 'runtime/pin/bin/python')
TRAINING_VENV = env_path('YAM_TRAINING_VENV', 'runtime/training')
CHECKPOINTS = env_path('YAM_CHECKPOINTS', 'checkpoints')

# Station hardware defaults (single source of truth; no cross-script imports).
RIGHT_LEADER_SIGNS = (-1, -1, 1, 1, -1, -1)
RIGHT_LEADER_ZERO = ROOT / 'presets/right_leader_zero.json'
RIGHT_LEADER_GRAVITY = ROOT / 'presets/right_gello_gravity.json'
RIGHT_LEADER_URDF = ROOT / 'feetech_gello_description/active_gello.urdf'
CAMERAS_PRESET = ROOT / 'presets/teleop_cameras.json'
FOLLOWER_EFFORT_LIMITS = (16.0, 16.0, 16.0, 5.0, 5.0, 5.0)
RIGHT_BIMANUAL_EFFORT_LIMITS = (16.0, 16.0, 16.0, 7.0, 7.0, 7.0)


def load_config(path=CONFIG_PATH):
    return json.loads(Path(path).read_text(encoding='utf-8'))


LEFT_LEADER_SERIAL = load_config().get('dagger', {}).get('left_leader_serial', '') if CONFIG_PATH.is_file() else ''


def encode_json(value):
    """JSON serializer for NumPy arrays/scalars and Path objects."""
    if hasattr(value, 'tolist'):
        return value.tolist()
    if hasattr(value, 'item'):
        return value.item()
    return str(value)


def dump_json(path, data):
    """Atomically write formatted JSON to path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(data, default=encode_json, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)
