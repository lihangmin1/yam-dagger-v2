"""Shared Web UI / child-process protocol, phase hints, and named settings validation."""
import codecs
import json
import os
from pathlib import Path
import re
import time

from yam_dagger.paths import CONFIG_PATH, load_config, project_path

EVENT_PREFIX = '@@EVENT '
ALIGN_ON_PAUSE = 'align_on_pause'
PAUSE_FIRST = 'pause_then_human'
PEDAL_MODES = {
    ALIGN_ON_PAUSE: '主臂保持 · 暂停对齐 → 人工录制 → 交还策略',
    PAUSE_FIRST: '主臂跟随 · 减速暂停 → 人工录制 → 交还策略',
    'joints': '直接接管 · 从臂关节偏移 ≥ 1° 开始录制',
    'joints_or_gripper': '直接接管 · 从臂关节或夹爪触发录制',
}
HOME_ARGS = ['client', 'home', '--home-seconds', '5', '--home-gripper', '1']
REPLAY_WARNING = (
    '双从臂和夹爪将按原速运动。请核对录制和起点，确保夹爪空载且张开至少 95%，'
    '运动路径无人无障碍，急停可用。力矩超限仅告警，不自动停止。'
)
COLORS = {
    'policy': '#40c6af',
    'human': '#ffb44f',
    'transition': '#92a2bb',
    'paused': '#ac9afc',
    'aligning': '#92a2bb',
    'hold': '#ac9afc',
}
PHASES = {
    'idle': ('等待启动', '请先确认机械臂后台和模型服务已就绪。'),
    'starting': ('正在初始化', '正在连接双主臂并读取夹爪标定，无需手动开合。'),
    'ready': ('准备就绪', '请确认运动路径净空。按 A 后双主臂先回零，再对齐从臂并启动策略。'),
    'transition': ('正在切换', '等待主臂就绪或对齐。看到「人工接管中」后再拖动。'),
    'policy': ('策略运行中', '托稳双主臂，踩一次踏板或按 I 接管。'),
    'human': ('人工接管中', '持续承托双主臂。再踩一次踏板或按 P 交还策略。'),
    'paused': ('已暂停', '托稳双主臂。踩一次踏板或按 I 接管，按 P 恢复策略。'),
    'aligning': ('双主臂对齐中', '请保持双主臂路径净空。踩踏板无效，按空格可中止对齐并暂停。'),
    'hold': ('已暂停，未对齐', '确认路径净空后，踩踏板或按空格重新对齐。按 P 恢复策略。'),
    'ending': ('正在结束', '请持续承托双主臂，等待卸力确认和文件写入完成。'),
    'saved': ('录制已保存', 'MCAP 已写入，文件路径见下方。'),
    'discarded': ('本轮已丢弃', '本轮未保存录制文件。'),
    'empty': ('未保存', '没有可保存的策略或人工帧，请查看日志。'),
    'stopping': ('正在停止', '请持续承托双主臂，等待程序退出。'),
    'stopped': ('运行已中止', '请查看日志，未确认的录制可能保留为 .partial。'),
    'failed': ('运行异常', '请承托双主臂并查看运行日志，排除异常后再操作。'),
    'homing': ('双从臂回零中', '两只夹爪将张开，请保持工作区净空。'),
    'home': ('双从臂已回零', '已收到回零完成信号，硬件后台保持目标姿态。'),
    'checking_replay': ('回放预检中', '正在离线检查策略和人工片段，尚未连接从臂。'),
    'replay_ready': ('预检通过，等待确认', '请核对日志中的起点和夹爪开度，然后确认实机回放。'),
    'replaying': ('双从臂回放中', '请现场监护，必要时中止运行或使用急停。'),
    'replayed': ('双从臂回放完成', '从臂停在录制末端。再次回放前请核对起点和夹爪开度。'),
}
PAUSE_FIRST_HINTS = {
    'transition': '正在减速或对齐。切换期间踩踏板无效，请等待状态更新。',
    'policy': '托稳双主臂。踩一次踏板减速暂停，按 I 可直接接管。',
    'paused': '暂停期间不录制。托稳双主臂，再踩一次开始人工录制，或按 P 直接恢复策略。',
    'human': '正在录制人工帧。持续承托双主臂，踩踏板或按 P 交还策略。',
}
ALIGN_HINTS = {
    'ready': '按 A 后双主臂先回零、对齐。主动暂停时主臂也会自动运动，请保持路径净空。',
    'policy': '主臂保持。踩踏板或按暂停后，从臂先停稳，双主臂会自动对齐。请让开路径。',
    'transition': '正在减速或切换。请保持双主臂路径净空，等待状态更新。',
    'paused': '双主臂已对齐，暂停期间不录制。托稳后踩踏板或按 I 开始人工录制。',
    'human': PAUSE_FIRST_HINTS['human'],
}


def emit_event(event_type, **payload):
    """Emit a structured JSON event line to the UI parent when YAM_DAGGER_UI=1."""
    if os.environ.get('YAM_DAGGER_UI') != '1':
        return
    record = {'type': event_type, **payload}
    try:
        print(EVENT_PREFIX + json.dumps(record, ensure_ascii=False, separators=(',', ':')), flush=True)
    except BrokenPipeError:
        if not (event_type == 'phase' and payload.get('phase') == 'ended'):
            raise


def emit_phase(phase, ts=None):
    emit_event('phase', phase=phase, ts=time.monotonic() if ts is None else float(ts))


def parse_event(line):
    if not line.startswith(EVENT_PREFIX):
        return None
    try:
        data = json.loads(line[len(EVENT_PREFIX):])
        return data if isinstance(data, dict) and isinstance(data.get('type'), str) else None
    except ValueError:
        return None


def default_settings(config_path=CONFIG_PATH):
    cfg = load_config(config_path).get('dagger', {})
    mode = str(cfg.get('pedal_mode', ALIGN_ON_PAUSE))
    if mode not in PEDAL_MODES:
        mode = ALIGN_ON_PAUSE
    return {
        'server_url': str(cfg.get('server_url', 'http://127.0.0.1:8875')).rstrip('/'),
        'task': str(cfg.get('task', 'insert plug into socket')),
        'output': os.environ.get('YAM_DAGGER_OUTPUT') or str(cfg.get('output', 'data/plug_bimanual')),
        'pedal_mode': mode,
        'left_stiffness': float(cfg.get('left_stiffness', 1.0)),
        'right_stiffness': float(cfg.get('right_stiffness', 0.4)),
    }


def validate_settings(raw):
    if not isinstance(raw, dict):
        raise ValueError('采集设置格式无效。')
    for key in ('server_url', 'task', 'output'):
        val = raw.get(key)
        if not isinstance(val, str) or not 0 < len(val.strip()) <= 512 or not val.isprintable():
            raise ValueError('请填写模型服务、任务标签和保存目录。')
    url = raw['server_url'].strip()
    match = re.fullmatch(r'http://(?:127\.0\.0\.1|localhost):(\d{1,5})/?', url)
    if not match or not 1 <= int(match[1]) <= 65535:
        raise ValueError('请填写工作站本机的模型地址，例如 http://127.0.0.1:8875。')
    task = raw['task'].strip()
    if task.startswith('-'):
        raise ValueError('任务标签不能以短横线开头。')
    output = raw['output'].strip()
    mode = raw.get('pedal_mode', ALIGN_ON_PAUSE)
    if mode not in PEDAL_MODES:
        raise ValueError('请选择有效的踏板模式。')
    stiffness = {}
    for side, key in (('左', 'left_stiffness'), ('右', 'right_stiffness')):
        try:
            num = float(raw.get(key))
        except (TypeError, ValueError):
            num = 0.0
        if not 0.1 <= num <= 1.0:
            raise ValueError(f'{side}主臂手拖刚度系数须在 0.1 到 1 之间。')
        stiffness[key] = round(num, 4)
    return {
        'server_url': url.rstrip('/'),
        'task': task,
        'output': output,
        'pedal_mode': mode,
        **stiffness,
    }


def phase_hint(phase, settings):
    mode = settings.get('pedal_mode', ALIGN_ON_PAUSE)
    if mode == ALIGN_ON_PAUSE and phase in ALIGN_HINTS:
        return ALIGN_HINTS[phase]
    if mode == PAUSE_FIRST and phase in PAUSE_FIRST_HINTS:
        return PAUSE_FIRST_HINTS[phase]
    return PHASES[phase][1]


def pause_label(phase, settings):
    if settings.get('pedal_mode', ALIGN_ON_PAUSE) == ALIGN_ON_PAUSE:
        return {'policy': '暂停并对齐', 'aligning': '中止对齐', 'hold': '重新对齐'}.get(phase, '暂停')
    return '暂停'


def key_allowed(job, phase, key, settings):
    if settings.get('pedal_mode', ALIGN_ON_PAUSE) == ALIGN_ON_PAUSE and key == 'i' and phase != 'paused':
        return False
    allowed = {
        'i': ('policy', 'paused'),
        'p': ('human', 'paused', 'hold'),
        ' ': ('policy', 'human', 'transition', 'aligning', 'hold'),
        's': tuple(COLORS),
        'f': tuple(COLORS),
    }
    return job == 'dagger' and phase in allowed.get(key, ())


def capture_args(settings):
    s = validate_settings(settings)
    return [
        'dagger',
        '--server-url', s['server_url'],
        '--task', s['task'],
        '--output', str(project_path(s['output'])),
        '--pedal-mode', s['pedal_mode'],
        '--left-stiffness', str(s['left_stiffness']),
        '--right-stiffness', str(s['right_stiffness']),
    ]


def recordings(directory, preferred=''):
    files = []
    for path in project_path(directory).glob('*.mcap'):
        if path.name.isprintable() and not path.is_symlink() and path.is_file():
            files.append((str(path) == preferred, path.stat().st_mtime_ns, path.name))
    return [name for _, _, name in sorted(files, reverse=True)]


def replay_args(directory, name):
    if (not isinstance(name, str) or not name.isprintable()
            or Path(name).name != name or Path(name).suffix != '.mcap'):
        raise ValueError('请从当前保存目录选择已保存的 MCAP 文件。')
    path = project_path(directory) / name
    if path.is_symlink() or not path.is_file():
        raise ValueError('录制不存在或是符号链接，请重新选择。')
    return ['followers', 'run', str(path), '--speed', '1']


def result_phase(code, request, outcome):
    if request == 'stop' and code in (0, 15, -15, 130):
        return 'stopped'
    if code != 0:
        return 'failed'
    if outcome:
        return outcome
    if request == 'f':
        return 'discarded'
    return 'empty' if request == 's' else 'failed'


class ChildOutput:
    """Decode incremental UTF-8 line output from a subprocess pipe."""

    def __init__(self):
        self.pending = ''
        self.decoder = codecs.getincrementaldecoder('utf-8')('replace')

    def feed(self, data, final=False):
        self.pending += self.decoder.decode(data, final=final)
        lines = self.pending.split('\n')
        self.pending = '' if final else lines.pop()
        return [line for line in lines if line.strip()]
