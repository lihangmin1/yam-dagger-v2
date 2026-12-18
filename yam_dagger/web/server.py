"""Browser DAgger console with three live camera previews, local or on a trusted LAN."""
import argparse
import base64
from collections import deque
from contextlib import ExitStack
from datetime import datetime
import errno
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import socket
import subprocess
import threading
import time

from yam_dagger.cameras.shared import CAMERA_ENV, CameraHub
from yam_dagger.hardware.joints import JointFeed
from yam_dagger.paths import LAUNCH, ROOT
from yam_dagger.web.protocol import (
    ALIGN_ON_PAUSE,
    COLORS,
    HOME_ARGS,
    PEDAL_MODES,
    PHASES,
    ChildOutput,
    capture_args,
    default_settings,
    key_allowed,
    parse_event,
    pause_label,
    phase_hint,
    recordings,
    replay_args,
    result_phase,
    validate_settings,
)
from yam_dagger.web.services import NAMES, BackendServices, idle_actions

PORT = 8890
DISCONNECT_S = 3.0
PRIVATE = [ipaddress.ip_network(cidr) for cidr in ('10.0.0.0/8', '172.16.0.0/12', '192.168.0.0/16')]
KEYS = {'takeover': 'i', 'return': 'p', 'pause': ' ', 'save': 's', 'discard': 'f'}
STATIC_DIR = Path(__file__).resolve().parent / 'static'
STATIC = {
    '/': ('index.html', 'text/html; charset=utf-8'),
    '/app.css': ('app.css', 'text/css; charset=utf-8'),
    '/app.js': ('app.js', 'text/javascript; charset=utf-8'),
    '/joints.js': ('joints.js', 'text/javascript; charset=utf-8'),
    '/icon.svg': ('icon.svg', 'image/svg+xml'),
}


def lan_address(requested):
    """Select one private IPv4 interface, preferring the default route."""
    import psutil
    with open('/proc/net/route', encoding='utf-8') as routes:
        preferred = {fields[0] for line in routes if (fields := line.split()) and fields[1] == '00000000'}
    interfaces = psutil.net_if_addrs()
    for name in sorted(interfaces, key=lambda n: n not in preferred):
        if name.startswith(('docker', 'br-', 'veth', 'virbr', 'lo')):
            continue
        for addr in interfaces[name]:
            if addr.family != socket.AF_INET or requested not in ('auto', addr.address):
                continue
            if any(ipaddress.ip_address(addr.address) in net for net in PRIVATE):
                return addr.address
    raise ValueError('没有找到可用的局域网内网 IPv4 地址，请检查网络或用 --lan 指定 IP。')


class Session:
    """Single foreground job controller serialized across browser actions and child events."""

    def __init__(self, cameras=None, services=None, *, settings=None, joints=None):
        self.cameras = cameras
        self.services = services
        self.joints = joints if joints is not None else JointFeed()
        self.lock = threading.Lock()
        self.proc = self.reader = self.job = None
        self.closing = False
        self.phase = 'idle'
        self.version = 0
        self.settings = validate_settings(settings) if settings is not None else default_settings()
        self.default_model_url = services.default_model_url if services else self.settings['server_url']
        self.logs = deque(maxlen=160)
        self.events = []
        self.end = None
        self.path = ''
        self.replay_summary = ''
        self.pedal = '踏板待检测'
        self.last_seen = time.monotonic()
        self.last_pause = 0.0
        self.wall_offset = time.time() - time.monotonic()
        self.request = self.outcome = ''

    def log(self, line):
        self.logs.append(f'{datetime.now():%H:%M:%S}  {line[:1200]}')

    def wall_clock(self, stamp):
        return datetime.fromtimestamp(self.wall_offset + stamp).strftime('%H:%M:%S.%f')[:-3]

    def allowed(self, states=None):
        if self.closing or self.request:
            return []
        if not self.job:
            actions = (idle_actions(states or self.services.snapshot(), self.settings['server_url'],
                                    self.default_model_url)
                       if self.services else ['launch', 'settings', 'home'])
            if 'home' in actions:
                actions.append('replay')
            return actions
        if self.phase in ('ending', 'stopping'):
            return []
        actions = ['stop']
        if self.job == 'dagger' and self.phase == 'ready':
            actions.append('start')
        if self.job == 'replay' and self.phase == 'replay_ready':
            actions.append('play')
        actions.extend(action for action, key in KEYS.items()
                       if key_allowed(self.job, self.phase, key, self.settings))
        return actions

    def snapshot(self, heartbeat=False):
        with self.lock:
            if heartbeat:
                self.last_seen = time.monotonic()
                if self.cameras:
                    self.cameras.active.set()
            states = self.services.snapshot() if self.services else {}
            return dict(
                phase=self.phase, title=PHASES[self.phase][0], hint=phase_hint(self.phase, self.settings),
                services=states, version=self.version, job=self.job, allowed=self.allowed(states),
                settings=dict(self.settings), pedalModes=PEDAL_MODES,
                pauseAction=pause_label(self.phase, self.settings),
                pedal=self.pedal, path=self.path, replaySummary=self.replay_summary,
                logs=list(self.logs), events=list(self.events),
                endWall=self.wall_clock(self.end) if self.end is not None else None,
                now=self.end if self.end is not None else time.monotonic(),
            )

    def launch(self, job, recording=None):
        if job == 'replay':
            args = replay_args(self.settings['output'], recording)
        elif job == 'home':
            args = HOME_ARGS
        else:
            args = capture_args(self.settings)
        env = dict(os.environ, PYTHONUNBUFFERED='1', YAM_DAGGER_UI='1')
        if job == 'dagger' and self.cameras:
            self.cameras.require_ready()
            env[CAMERA_ENV] = str(self.cameras.folder)
        self.proc = subprocess.Popen(
            ['bash', str(LAUNCH), *args], cwd=ROOT,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            bufsize=0, start_new_session=True, env=env,
        )
        self.job = job
        self.phase = {'home': 'homing', 'dagger': 'starting', 'replay': 'checking_replay'}[job]
        self.replay_summary = ''
        if job == 'replay':
            self.path = args[2]
        elif job == 'dagger':
            self.events.clear()
            self.end = None
            self.path = ''
            self.wall_offset = time.time() - time.monotonic()
        self.log(PHASES[self.phase][0])
        self.reader = threading.Thread(target=self.read_child, args=(self.proc,), daemon=True)
        self.reader.start()

    def read_child(self, proc):
        output = ChildOutput()
        with proc.stdout:
            while True:
                data = proc.stdout.read(8192)
                with self.lock:
                    for line in output.feed(data, final=not data):
                        self.handle_line(line)
                if not data:
                    break
        code = proc.wait()
        with self.lock:
            proc.stdin.close()
            if self.job == 'dagger':
                if self.end is None:
                    self.end = time.monotonic()
                self.pedal = '踏板待检测'
            self.phase = result_phase(code, self.request, self.outcome)
            self.log(PHASES[self.phase][0])
            self.request = self.outcome = ''
            self.proc = self.job = None
            self.version += 1

    def handle_line(self, line):
        event = parse_event(line)
        if event is None:
            self.log(line)
            return
        kind = event['type']
        if kind == 'phase':
            phase = event.get('phase')
            stamp = event.get('ts')
            if not isinstance(stamp, (int, float)) or not math.isfinite(stamp) or phase not in (*COLORS, 'ready', 'ended'):
                self.log('收到无法识别的控制状态事件。')
                return
            if phase == 'ended':
                self.end = float(stamp)
            elif phase in COLORS and (not self.events or self.events[-1][0] != phase):
                self.events.append((phase, float(stamp), self.wall_clock(float(stamp))))
            if not self.request:
                self.phase = 'ending' if phase == 'ended' else phase
            self.version += 1
        elif kind == 'pedal':
            self.pedal = str(event.get('text', self.pedal))
            self.version += 1
        elif kind == 'replay_ready' and self.job == 'replay' and self.phase == 'checking_replay' and not self.request:
            self.replay_summary = str(event.get('summary', ''))
            self.phase = 'replay_ready'
            self.version += 1
        elif kind == 'outcome':
            if event.get('path'):
                self.path = str(event['path'])
            if event.get('outcome'):
                self.outcome = str(event['outcome'])

    def interrupt(self):
        self.request = 'stop'
        self.phase = 'stopping'
        self.proc.terminate()
        self.proc.stdin.close()

    def send(self, key):
        if self.proc.poll() is not None or self.proc.stdin.write(key.encode('ascii')) != len(key):
            raise BrokenPipeError('采集进程已退出')
        if key in ('s', 'f'):
            self.request = key
            self.phase = 'ending'
        elif key == 'PLAY\n':
            self.phase = 'replaying'
        elif key == 'a':
            self.phase = 'transition'

    def command(self, payload):
        with self.lock:
            action = payload.get('action')
            if payload.get('version') != self.version or action not in self.allowed():
                raise ValueError('控制状态已变化，请核对当前状态后再操作。')
            if (action in ('home', 'discard', 'hardware', 'stop_model', 'switch_model')
                    and payload.get('confirmed') is not True):
                raise ValueError('请先确认本次操作。')
            if action in NAMES:
                path = self.services.start(action, payload.get('checkpoint'))
                if action == 'model':
                    self.settings['server_url'] = self.default_model_url
                    self.log(f"已选择模型 {payload['checkpoint']}")
                self.log(f'已请求启动{NAMES[action]}，日志 {path}')
            elif action == 'switch_model':
                self.services.switch_model(payload.get('checkpoint'))
                self.settings['server_url'] = self.default_model_url
                self.log(f"已请求切换模型至 {payload['checkpoint']}，等待新服务就绪。")
            elif action == 'stop_model':
                self.services.stop_model()
                self.log('已请求停止模型服务。')
            elif action == 'settings':
                self.settings = validate_settings(payload.get('settings'))
            elif action == 'replay':
                self.launch('replay', payload.get('recording'))
            elif action == 'play':
                if payload.get('confirmation') != 'PLAY' or payload.get('path') != self.path:
                    raise ValueError('请核对本次预检的录制，输入 PLAY 确认实机回放。')
                self.send('PLAY\n')
            elif action in ('home', 'launch'):
                self.launch('home' if action == 'home' else 'dagger')
            elif action == 'stop':
                self.interrupt()
            else:
                self.send({'start': 'a', **KEYS}[action])
            self.last_seen = time.monotonic()
            self.version += 1

    def check_connection(self):
        with self.lock:
            now = time.monotonic()
            if self.cameras and not self.job and now - self.last_seen >= 8.0:
                self.cameras.active.clear()
            if not self.job or self.request or now - self.last_seen < DISCONNECT_S:
                return
            if self.job in ('home', 'replay'):
                self.log('网页连接中断，正在中止回放。' if self.job == 'replay' else '网页连接中断，正在中止回零。')
                self.interrupt()
            elif self.phase != 'hold' and 'pause' in self.allowed() and now - self.last_pause >= 1.0:
                self.log('网页连接中断，已请求暂停。恢复连接后请先核对状态。')
                self.last_pause = now
                try:
                    self.send('!' if self.settings['pedal_mode'] == ALIGN_ON_PAUSE else ' ')
                except OSError:
                    self.interrupt()
            else:
                return
            self.version += 1

    def close(self):
        with self.lock:
            self.closing = True
            if self.job and not self.request and self.phase != 'ending':
                self.interrupt()
        if self.reader:
            self.reader.join()
        if self.cameras:
            self.cameras.close()
        if self.services:
            self.services.close()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def setup(self):
        super().setup()
        self.connection.settimeout(4)

    def reply(self, code, obj, mime='application/json; charset=utf-8'):
        data = obj if isinstance(obj, bytes) else json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Referrer-Policy', 'no-referrer')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header(
            'Content-Security-Policy',
            "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; "
            "object-src 'none'; form-action 'none'",
        )
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def local(self):
        host = self.headers.get('Host', '')
        if self.headers.get('Origin') not in (None, 'http://' + host):
            return False
        address, port = getattr(self.server, 'server_address', ('127.0.0.1', PORT))
        if address != '127.0.0.1':
            return host == f'{address}:{port}' or (port == 80 and host == address)
        return bool(re.fullmatch(r'(?:127\.0\.0\.1|localhost|\[::1\])(?::\d{1,5})?', host))

    def authorized(self):
        value = self.headers.get('Authorization', '')
        return self.local() and secrets.compare_digest(value.encode(), self.server.auth)

    def do_GET(self):
        if self.path in STATIC and self.local():
            name, mime = STATIC[self.path]
            return self.reply(200, (STATIC_DIR / name).read_bytes(), mime)
        if not self.authorized():
            return self.reply(403, {'error': '请使用工作站终端打印的完整链接。'})
        if self.path == '/api/state':
            return self.reply(200, self.server.session.snapshot(heartbeat=True))
        if self.path == '/api/checkpoints' and self.server.session.services:
            session = self.server.session
            with session.lock:
                version = session.version
            return self.reply(200, dict(version=version, **session.services.model_options()))
        query = re.fullmatch(r'/api/joints(?:\?after=([0-9]{1,15}(?:\.[0-9]{1,12})?))?', self.path)
        if query:
            return self.reply(200, self.server.session.joints.snapshot(float(query[1] or 0)))
        if self.path == '/api/recordings':
            session = self.server.session
            with session.lock:
                directory, preferred, version = session.settings['output'], session.path, session.version
            try:
                files = recordings(directory, preferred)
            except OSError as exc:
                return self.reply(503, {'error': str(exc)})
            return self.reply(200, dict(files=files, version=version, directory=directory))
        if self.path == '/api/preview' and self.server.session.cameras:
            frames = self.server.session.cameras.preview()
            return self.reply(200, {
                name: dict(stamp=stamp, error=error,
                           jpeg=base64.b64encode(jpeg).decode('ascii') if jpeg else None)
                for name, (stamp, jpeg, error) in frames.items()
            })
        self.reply(404, {})

    def do_POST(self):
        if not self.authorized():
            return self.reply(403, {'error': '访问链接无效，请重新打开终端输出的完整链接。'})
        if self.path != '/api/action':
            return self.reply(404, {})
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= 8192 or self.headers.get_content_type() != 'application/json':
                raise ValueError
            body = self.rfile.read(length)
            if len(body) != length:
                raise ValueError
            payload = json.loads(body)
            if not isinstance(payload, dict) or not isinstance(payload.get('action'), str):
                raise ValueError
        except (ValueError, RecursionError):
            return self.reply(400, {'error': '无效请求。'})
        try:
            self.server.session.command(payload)
        except ValueError as exc:
            return self.reply(409, {'error': str(exc)})
        except OSError as exc:
            return self.reply(503, {'error': f'无法执行指令：{exc}'})
        self.reply(200, self.server.session.snapshot())


class Server(ThreadingHTTPServer):
    allow_reuse_address = True

    def verify_request(self, request, client_address):
        ip = ipaddress.ip_address(client_address[0])
        return ip.is_loopback or any(ip in net for net in PRIVATE)


def check_page(address, port):
    conn = HTTPConnection(address, port, timeout=2)
    try:
        for route in ('/', '/app.js', '/joints.js', '/app.css'):
            conn.request('GET', route)
            resp = conn.getresponse()
            if resp.status != 200 or not resp.read():
                raise RuntimeError(f'{route} 返回 HTTP {resp.status} 或内容为空')
    finally:
        conn.close()


def existing_console(port, address='127.0.0.1'):
    """Detect an already-running instance of this v2 web server owned by the same user."""
    import psutil
    try:
        for conn in psutil.net_connections(kind='tcp4'):
            if conn.status != psutil.CONN_LISTEN or not conn.pid or conn.laddr != (address, port):
                continue
            proc = psutil.Process(conn.pid)
            if proc.uids().real != os.getuid() or 'yam_dagger.web.server' not in proc.cmdline():
                continue
            check_page(address, port)
            return proc.pid
    except (psutil.Error, OSError, HTTPException, RuntimeError):
        pass
    return None


def report_existing_lan(pid, requested, port):
    try:
        address = lan_address(requested)
    except (OSError, ValueError) as exc:
        print(f'无法确定局域网地址，已保留本机网页。{exc}', flush=True)
        return
    owner = existing_console(port, address)
    if owner == pid:
        print(f'局域网地址（工作站自检通过）\nhttp://{address}:{port}/\n'
              '请在局域网设备上打开该地址，登录时粘贴原采集台终端的完整链接。', flush=True)
    elif owner is not None:
        print(f'{address}:{port} 由另一个采集台进程提供，不能共用当前访问码。', flush=True)
    else:
        print(f'未确认当前采集台在 {address}:{port} 提供网页。本次 --lan 未改变已有进程的监听地址。', flush=True)


def open_vscode(port):
    if not os.environ.get('VSCODE_IPC_HOOK_CLI'):
        return
    url = f'http://127.0.0.1:{port}/'
    cli = shutil.which('code')
    helper = os.environ.get('BROWSER', '')
    if cli and Path(cli).resolve().parent.name == 'remote-cli':
        command = [cli, '--openExternal', url]
    elif helper.endswith('/bin/helpers/browser.sh') and os.path.isabs(helper):
        command = [helper, url]
    else:
        return
    try:
        res = subprocess.run(command, capture_output=True, timeout=8, check=False)
        if res.returncode == 0 and not res.stderr:
            print('已请求 VS Code 打开本地浏览器。若提示登录，请粘贴采集台启动时打印的完整链接。', flush=True)
            return
    except (OSError, subprocess.TimeoutExpired):
        pass
    print(f'无法确认 VS Code 自动打开结果，请在「端口」面板打开远程端口 {port} 的本地地址。', flush=True)


def forwarding_hint(port):
    print(f'VS Code 远程连接请转发工作站端口 {port}，用外部浏览器打开「端口」面板显示的本地 HTTP 地址。', flush=True)


def listen(stack, lan, port):
    addresses = ['127.0.0.1']
    if lan:
        try:
            addresses.append(lan_address(lan))
        except (OSError, ValueError) as exc:
            print(f'局域网地址不可用，仅监听本机。{exc}', flush=True)
    servers = []
    for address in addresses:
        try:
            servers.append(stack.enter_context(Server((address, port), Handler)))
        except OSError as exc:
            if address == '127.0.0.1' and exc.errno == errno.EADDRINUSE:
                raise
            print(f'无法监听 {address}:{port}，{exc}', flush=True)
    return servers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lan', nargs='?', const='auto', metavar='IP',
                        help='监听受信任局域网内网 IPv4（自动检测或手动指定）')
    parser.add_argument('--port', type=int, default=PORT, help='监听端口，默认 %(default)s')
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error('端口范围为 1 到 65535')

    def stop(*_):
        raise KeyboardInterrupt

    for signum in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(signum, stop)

    with ExitStack() as stack:
        try:
            servers = listen(stack, args.lan, args.port)
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE:
                raise
            pid = existing_console(args.port)
            if not pid:
                parser.exit(1, f'端口 {args.port} 已占用，未确认是本项目的可用采集台，未启动第二个实例。\n')
            print(f'已有采集台 PID {pid}，网页自检通过。沿用原会话和访问码，监听地址保持不变。\n'
                  f'http://127.0.0.1:{args.port}/\n'
                  '登录时请粘贴原终端的完整链接。', flush=True)
            if args.lan:
                report_existing_lan(pid, args.lan, args.port)
            forwarding_hint(args.port)
            open_vscode(args.port)
            return
        session = Session(CameraHub(), BackendServices())
        stack.callback(session.close)
        token = secrets.token_urlsafe(24)
        for server in servers:
            server.session = session
            server.auth = ('Bearer ' + token).encode()
            threading.Thread(target=server.serve_forever, args=(0.2,), daemon=True).start()
            stack.callback(server.shutdown)
        print('请保持终端运行，用浏览器 HTTP 打开完整链接（链接包含控制权限，请勿分享）。', flush=True)
        ready = False
        for server in servers:
            address, port = server.server_address
            try:
                check_page(address, port)
            except (OSError, HTTPException, RuntimeError) as exc:
                print(f'网页自检失败 {address}:{port}：{exc}', flush=True)
                continue
            scope = '工作站本机' if address == '127.0.0.1' else '局域网设备'
            print(f'{scope}（自检通过）\nhttp://{address}:{port}/#{token}', flush=True)
            if address == '127.0.0.1' and (os.getenv('SSH_CONNECTION') or os.getenv('VSCODE_IPC_HOOK_CLI')):
                forwarding_hint(port)
                threading.Thread(target=open_vscode, args=(port,), daemon=True).start()
            ready = True
        if not ready:
            raise SystemExit('网页自检均失败，采集台已退出。')
        print(f'浏览器断联 {DISCONNECT_S:g} 秒后自动请求暂停采集或中止回零。Ctrl+C 退出服务。', flush=True)
        try:
            while True:
                session.check_connection()
                time.sleep(0.2)
        except KeyboardInterrupt:
            print('正在关闭采集台并等待子进程安全退出…', flush=True)


if __name__ == '__main__':
    main()
