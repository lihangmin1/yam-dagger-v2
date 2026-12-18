"""Non-blocking terminal keyboard and KM-key08 USB foot pedal reader."""
from contextlib import ExitStack, contextmanager
import fcntl
import os
from pathlib import Path
import select
import struct
import sys
import termios

from yam_dagger.web.protocol import emit_event

PEDAL_PORTS = (
    Path('/dev/input/by-id/usb-KM-key08_2018-event-kbd'),
    Path('/dev/input/by-id/usb-KM-key08_2018-if01-event-mouse'),
)
EVENT = struct.Struct('@llHHi')
EVIOCGRAB = 0x40044590


@contextmanager
def episode_keyboard():
    fd = sys.stdin.fileno()
    original = termios.tcgetattr(fd) if os.isatty(fd) else None
    try:
        if original is not None:
            settings = termios.tcgetattr(fd)
            settings[3] &= ~(termios.ICANON | termios.ECHO)
            settings[6][termios.VMIN] = 1
            settings[6][termios.VTIME] = 0
            termios.tcsetattr(fd, termios.TCSAFLUSH, settings)

        def read_key(timeout=0.0):
            if not select.select([fd], [], [], timeout)[0]:
                return ''
            char = os.read(fd, 1)
            if not char:
                return 'eof'
            return char.decode('ascii', errors='ignore').lower()

        yield read_key
    finally:
        if original is not None:
            termios.tcsetattr(fd, termios.TCSAFLUSH, original)


@contextmanager
def dagger_keys(*, pedal_pause_first=True):
    """Read both stdin commands and the exclusively-grabbed KM-key08 foot pedal."""
    with episode_keyboard() as keyboard, ExitStack() as devices:
        pedals = []
        try:
            for path in PEDAL_PORTS:
                try:
                    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
                except FileNotFoundError:
                    continue
                devices.callback(os.close, fd)
                fcntl.ioctl(fd, EVIOCGRAB, 1)
                pedals.append(fd)
        except OSError as exc:
            devices.close()
            pedals.clear()
            print(f'无法读取 KM-key08 踏板 {path}：{exc}', flush=True)

        if not pedals:
            print('踏板未启用，本轮请用空格暂停、键盘 I 接管、P 交还策略。', flush=True)
            emit_event('pedal', status='unavailable', text='踏板不可用 · 请用键盘')
            yield keyboard
            return

        instructions = ('第一次减速暂停，等 CONTROL paused 后第二次开始人工录制，第三次交还策略。'
                        if pedal_pause_first else '踩一次人工接管，再踩一次交还策略。')
        print(f'PEDAL_READY KM-key08：{instructions}可循环切换。空格暂停。', flush=True)
        emit_event('pedal', status='ready', text='踏板已连接')
        stdin = sys.stdin.fileno()
        held = set()

        def read_key(timeout=0.0):
            ready, _, _ = select.select([stdin, *pedals], [], [], timeout)
            pressed = False
            for fd in ready:
                if fd == stdin:
                    continue
                try:
                    data = os.read(fd, 64 * EVENT.size)
                except BlockingIOError:
                    continue
                except OSError as exc:
                    print(f'踏板读取失败：{exc}', flush=True)
                    data = b''
                if not data:
                    pedals.remove(fd)
                    held.difference_update({btn for btn in held if btn[0] == fd})
                    print('踏板接口断开，请改用键盘操作。', flush=True)
                    emit_event('pedal', status='unavailable', text='踏板不可用 · 请用键盘')
                    continue
                for _, _, kind, code, value in EVENT.iter_unpack(data):
                    if kind == 1 and value == 1:
                        if not held:
                            pressed = True
                        held.add((fd, code))
                    elif kind == 1 and value == 0:
                        held.discard((fd, code))
            key = keyboard() if stdin in ready else ''
            if key in ('s', 'f', 'eof', ' ', '!'):
                return key
            return 'pedal' if pressed else key

        yield read_key
