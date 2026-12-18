"""HTTP client for the GPU/CPU RTC policy server (bypasses HTTP_PROXY on loopback)."""
import io
import json
import time
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener, urlopen

from yam_dagger.policy.wire import read_message, write_message


class Policy:
    def __init__(self, url, timeout=5, expected_norm=None, *, rtc=False):
        self.url, self.timeout = url.rstrip('/'), timeout
        self._open = urlopen
        if urlsplit(self.url).hostname in ('127.0.0.1', 'localhost', '::1'):
            self._open = build_opener(ProxyHandler({})).open
        with self._open(self.url + '/health', timeout=timeout) as response:
            self.metadata = json.load(response)
        self.rtc_session = None
        if rtc:
            from yam_dagger.policy.models import validate_rtc_service
            validate_rtc_service(self.metadata)
            self.rtc_session = self.metadata['rtc_session']
        elif 'rtc_session' in self.metadata:
            raise ValueError('该服务使用独立 RTC 会话模式，请使用 client --rtc 连接')
        if expected_norm is not None and self.metadata.get('norm_sha256') != expected_norm:
            raise ValueError('模型服务的归一化统计与当前任务配置不匹配')
        if self.metadata.get('rtc_delay') != 4 or self.metadata.get('action_shape') != [50, 14]:
            raise ValueError('需要 YAM pi05 RTC d4 模型，输出形状为 (50, 14)')
        if self.metadata.get('rtc_overlap'):
            raise ValueError('不支持 rtc_overlap 服务，请使用标准 d4 RTC 模型')

    def infer(self, state, images, prefix=None):
        started = time.monotonic()
        arrays = dict(state=state, **images)
        if prefix is not None:
            arrays['prefix'] = prefix
        payload = io.BytesIO()
        request_meta = {'op': 'infer'}
        if self.rtc_session is not None:
            request_meta['rtc_session'] = self.rtc_session
        write_message(payload, request_meta, **arrays)
        request = Request(self.url + '/infer', data=payload.getvalue(),
                          headers={'Content-Type': 'application/octet-stream'})
        with self._open(request, timeout=self.timeout) as response:
            meta, arrays = read_message(response)
        if 'error' in meta:
            raise RuntimeError(meta['error'])
        if meta.get('rtc_session') != self.rtc_session:
            raise ValueError('RTC service changed during inference')
        return {**meta, **arrays, 'inference_seconds': time.monotonic() - started}

    def close(self):
        pass
