"""Config-driven background service monitor and launcher (hardware daemon + model server)."""
import fcntl
from http.client import HTTPConnection, HTTPException
import json
import os
from pathlib import Path
import subprocess
import threading
import time

import psutil

from yam_dagger.hardware.session import HardwareSession
from yam_dagger.paths import CHECKPOINTS, CONFIG_PATH, LAUNCH, ROOT, RUNS_DIR, dump_json, load_config, project_path
from yam_dagger.policy.models import normalization_hash, resolve_model

NAMES = {'hardware': '机械臂后台', 'model': '模型服务'}
LABELS = {
    'checking': '检测中', 'off': '未启动', 'starting': '启动中', 'ready': '已就绪',
    'failed': '启动失败', 'busy': '已占用', 'unknown': '无法确认', 'stopping': '停止中',
}


def _model_spec(config):
    dc = config.get('dagger', {})
    port = int(dc.get('model_port', 8875))
    step = int(dc.get('model_step', 49999))
    norm_sha = dc.get('model_norm_sha256')
    url = str(dc.get('server_url', f'http://127.0.0.1:{port}')).rstrip('/')
    return port, step, norm_sha, url


def checkpoints(config):
    """Offer only complete step directories matching this station's task statistics."""
    dc = config['dagger']
    root = CHECKPOINTS.resolve()
    choices = {}
    for metadata in root.rglob('params/_METADATA'):
        try:
            step, norm = resolve_model(metadata.parent.parent, dc['model_norm_relative'])
            if not step.is_relative_to(root) or not norm.is_relative_to(step):
                continue
            normalization_hash(step, norm, dc['model_norm_sha256'])
        except (OSError, ValueError, TypeError, KeyError):
            continue
        choices[str(step.relative_to(root))] = str(step)
    return choices


def hardware_status(run_root, config):
    state = HardwareSession(run_root, config, sim=False).active_state()
    if not state:
        return 'off', '双从臂'
    if state.get('status') == 'connecting':
        return 'starting', '正在连接从臂'
    if state.get('role') != 'hardware_daemon':
        return 'busy', '其他程序正在使用机械臂'
    if state.get('status') == 'ready':
        return 'ready', '双从臂后台已连接'
    return 'unknown', '后台状态 ' + str(state.get('status'))


def model_status(config):
    port, step, norm_sha, _ = _model_spec(config)
    expected = project_path(config['dagger']['model_checkpoint']).resolve()
    client = HTTPConnection('127.0.0.1', port, timeout=0.6)
    try:
        client.request('GET', '/health')
        response = client.getresponse()
        if response.status != 200:
            return 'busy', f'{port} 端口已被其他服务占用'
        meta = json.loads(response.read(65536))
    except ConnectionRefusedError:
        return 'off', f'{expected.parent.name} / {step} · {port}'
    except (ValueError, HTTPException):
        return 'busy', f'{port} 端口未返回有效的模型信息'
    finally:
        client.close()
    valid = (isinstance(meta, dict)
             and meta.get('service') == 'yam-pi05-rtc'
             and 'rtc_session' not in meta
             and isinstance(meta.get('checkpoint'), str)
             and project_path(meta['checkpoint']).resolve() == expected
             and meta.get('checkpoint_step') == step
             and (not norm_sha or meta.get('norm_sha256') == norm_sha)
             and meta.get('action_shape') == [50, 14]
             and meta.get('rtc_delay') == 4
             and not meta.get('rtc_overlap'))
    if not valid:
        return 'busy', f'{port} 已被其他服务占用，请先在原终端停止该服务'
    if not meta.get('ready'):
        return 'starting', '等待模型预热'
    return 'ready', f'{expected.parent.name} / {step} · {port}'


def model_process(port):
    for proc in psutil.process_iter(['name']):
        if not (proc.info['name'] or '').startswith('python'):
            continue
        try:
            if proc.uids().real != os.getuid():
                continue
            args = proc.cmdline()
        except (psutil.Error, OSError):
            continue
        if 'yam_dagger.policy.server' in args and '--plug' in args:
            p = next((arg[7:] for arg in args if arg.startswith('--port=')), str(port))
            if '--port' in args and args[-1] != '--port':
                p = args[args.index('--port') + 1]
            if p == str(port):
                return proc
    return None


def _poll(child):
    # A server left running by an earlier UI is no longer our subprocess.
    if isinstance(child, psutil.Process):
        return None if child.is_running() else 0
    return child.poll()


def _status_dict(state, detail, log=''):
    return dict(state=state, label=LABELS[state], detail=detail, log=log,
                can_start=state in ('off', 'failed'))


def idle_actions(states, url, default_url):
    actions = ['settings']
    actions.extend(name for name in NAMES if states[name]['can_start'])
    if states['model'].get('can_stop'):
        actions.extend(('switch_model', 'stop_model'))
    if states['hardware']['state'] == 'ready':
        actions.append('home')
        norm = url.rstrip('/')
        local = norm in (default_url, default_url.replace('127.0.0.1', 'localhost'))
        if not local or states['model']['state'] == 'ready':
            actions.append('launch')
    return actions


class BackendServices:
    """Poll hardware daemon and model server off the request thread; services outlive the UI."""

    def __init__(self, run_root=RUNS_DIR, *, config_path=CONFIG_PATH, launcher=LAUNCH):
        self.run_root = Path(run_root)
        self.config_path = Path(config_path)
        self.config = load_config(self.config_path)
        self.launcher = launcher
        port, step, _, self.default_model_url = _model_spec(self.config)
        self.model_port = port
        self.model_step = step
        self.directory = self.run_root / 'dagger_services'
        self.directory.mkdir(parents=True, exist_ok=True)
        self.model_config = self.directory / 'model.json'
        self.commands = {
            'hardware': ['hardware', 'start'],
            'model': ['server', '--plug', '--config', str(self.model_config.resolve()), '--port', str(port)],
        }
        try:
            previous = load_config(self.model_config)['dagger']['model_checkpoint']
        except (OSError, ValueError, TypeError, KeyError):
            previous = None
        self.lock = threading.RLock()
        self.children = {}
        self.pending_model = None
        if previous and previous in checkpoints(self.config).values():
            self._select(previous)
            # Only reclaim the server using this UI's exact launch arguments and inherited lock.
            proc = model_process(port)
            expected = ['-m', 'yam_dagger.policy.server', *self.commands['model'][1:]]
            try:
                parent = proc.parent() if proc else None
                if (proc and proc.cmdline()[1:] == expected
                        and not (parent and 'yam_dagger.web.server' in parent.cmdline())
                        and str((self.directory / 'model.lock').resolve()) in {f.path for f in proc.open_files()}):
                    self.children['model'] = proc
            except (psutil.Error, OSError):
                pass
        self.logs = {}
        self.states = {name: _status_dict('checking', '正在检测') for name in NAMES}
        self.stop = threading.Event()
        self.monitor = threading.Thread(target=self.watch, daemon=True, name='dagger-services')
        self.monitor.start()

    def snapshot(self):
        with self.lock:
            states = {k: dict(v) for k, v in self.states.items()}
            states['model']['can_stop'] = 'model' in self.children and states['model']['state'] == 'ready'
            return states

    def _select(self, path):
        self.model_step = int(Path(path).name)
        self.config['dagger'].update(model_checkpoint=path, model_step=self.model_step)

    def model_options(self):
        choices = checkpoints(self.config)
        current = project_path(self.config['dagger']['model_checkpoint']).resolve()
        selected = next((key for key, path in choices.items() if path == str(current)), None)
        return dict(options=sorted(choices, key=lambda key: (Path(key).parent, -int(Path(key).name))),
                    selected=selected, url=self.default_model_url)

    def _model_path(self, checkpoint):
        choices = checkpoints(self.config)
        if not isinstance(checkpoint, str) or checkpoint not in choices:
            raise ValueError('模型不存在或与当前任务不匹配，请重新选择。')
        return choices[checkpoint]

    def switch_model(self, checkpoint):
        with self.lock:
            target = self._model_path(checkpoint)
            if Path(target) == project_path(self.config['dagger']['model_checkpoint']).resolve():
                raise ValueError('该模型已在运行，请选择其他模型。')
            self.stop_model()
            self.pending_model = checkpoint
            self.states['model']['detail'] = f'正在停止当前服务，随后加载 {checkpoint}'

    def stop_model(self):
        with self.lock:
            child = self.children.get('model')
            if self.states['model']['state'] != 'ready' or not child or _poll(child) is not None:
                raise ValueError('仅可停止由采集台管理的模型服务。')
            try:
                child.terminate()
            except psutil.Error as exc:
                raise ValueError(f'无法停止模型服务：{exc}') from exc
            self.states['model'] = _status_dict('stopping', '正在停止模型服务')

    def start(self, name, checkpoint=None):
        with self.lock:
            if name not in self.commands or not self.states[name]['can_start']:
                raise ValueError('服务正在运行或状态已变化，请查看服务状态。')
            with (self.directory / f'{name}.lock').open('a') as guard:
                try:
                    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    raise ValueError('已有采集台启动了该服务，请等待就绪。') from None
                if name == 'model' and model_process(self.model_port):
                    raise ValueError('本机已启动模型服务进程，请等待预热完成。')
                if name == 'model':
                    self._select(self._model_path(checkpoint))
                    dump_json(self.model_config, {'dagger': self.config['dagger']})
                path = self.directory / f'{name}_{time.time_ns()}.log'
                with path.open('xb') as output:
                    self.children[name] = subprocess.Popen(
                        ['bash', str(self.launcher), *self.commands[name]], cwd=ROOT,
                        stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                        pass_fds=(guard.fileno(),), start_new_session=True,
                        env=dict(os.environ, PYTHONUNBUFFERED='1'),
                    )
                self.logs[name] = str(path)
                self.states[name] = _status_dict('starting', self._progress(name), str(path))
                return str(path)

    def _progress(self, name):
        return '正在连接并使能双从臂' if name == 'hardware' else f'正在加载并预热步数 {self.model_step}'

    def refresh(self, name):
        with self.lock:
            child = self.children.get(name)
        try:
            state, detail = (hardware_status(self.run_root, self.config)
                             if name == 'hardware' else model_status(self.config))
            if state == 'off':
                with (self.directory / f'{name}.lock').open('a') as guard:
                    try:
                        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        state, detail = 'starting', self._progress(name)
        except (OSError, ValueError) as exc:
            state, detail = 'unknown', str(exc)
        with self.lock:
            if child is not self.children.get(name):
                return
            if child is not None and self.states[name]['state'] == 'stopping':
                if _poll(child) is not None:
                    del self.children[name]
                return
            path = self.logs.get(name, '')
            if child is not None:
                code = _poll(child)
                if code is not None and code != 0 and state == 'off':
                    state, detail = 'failed', f'退出码 {code}，请查看运行日志'
                if code == 0:
                    del self.children[name]
                    if state == 'off' and self.states[name]['state'] == 'starting':
                        return
            if name == 'model' and child is None and state == 'off' and self.states[name]['state'] == 'failed':
                return
            self.states[name] = _status_dict(state, detail, path)
            if name == 'model' and self.pending_model:
                target, self.pending_model = self.pending_model, None
                if state != 'off':
                    self.states[name]['detail'] += ' · 端口未释放，切换已取消'
                    return
                try:
                    self.start('model', target)
                except (OSError, ValueError) as exc:
                    self.states[name] = _status_dict('failed', f'切换失败：{exc}')

    def watch(self):
        while not self.stop.is_set():
            for name in NAMES:
                self.refresh(name)
            self.stop.wait(1.0)

    def close(self):
        self.stop.set()
        self.monitor.join(timeout=1.5)
