"""30 Hz asynchronous RTC chunk executor with 4-point committed prefix handoff."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import time
import numpy as np


def interpolate_targets(targets, initial, alpha=1.0):
    if not np.isfinite(alpha) or not 0 < alpha <= 1:
        raise ValueError('smoothing alpha must be finite and in (0, 1]')
    targets = np.asarray(targets, dtype=np.float64)
    previous = np.asarray(initial, dtype=np.float64).copy()
    if targets.ndim != 2 or previous.shape != targets.shape[1:]:
        raise ValueError('Expected (N, D) targets and a (D,) initial position')
    if not np.isfinite(targets).all() or not np.isfinite(previous).all():
        raise ValueError('Smoothing requires finite targets and initial position')
    if alpha == 1.0:
        return targets.copy()
    result = np.empty_like(targets)
    for i, target in enumerate(targets):
        previous = (1.0 - alpha) * previous + alpha * target
        result[i] = previous
    return result


@dataclass(frozen=True)
class PreparedChunk:
    raw: np.ndarray
    unsmoothed: np.ndarray
    target: np.ndarray
    previous_target: np.ndarray
    velocity: object
    acceleration: object
    record: dict
    action_offset: int


class RtcExecution:
    REVISION = 'async_chunk_prepare_v1'

    def __init__(self, policy, prepare_targets, execute_points=30, smoothing_alpha=1.0, planner=None):
        if not 5 <= execute_points <= 46:
            raise ValueError('execute_points must be in [5, 46] for the 50-point, d4 model')
        if not np.isfinite(smoothing_alpha) or not 0 < smoothing_alpha <= 1:
            raise ValueError('smoothing alpha must be finite and in (0, 1]')
        self.policy = policy
        self.prepare = prepare_targets
        self.count = execute_points
        self.smoothing_alpha = smoothing_alpha
        self.planner = planner
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='rtc-inference')
        self.future = None
        self.index = self.chunk = 0
        self.raw = self.target = self.prefix = None
        self.previous_target = self.unsmoothed_target = None
        self.velocity = self.acceleration = None
        self.action_offset = 0
        self.records = []

    def _request(self, state, images, cameras, prefix, observation_tick=None):
        state = state.copy()
        images = {k: v.copy() for k, v in images.items()}
        prefix = None if prefix is None else prefix.copy()
        previous_target = self.previous_target.copy()
        record = {'chunk_request': len(self.records), 'requested_monotonic': time.monotonic(),
                  'state': state, 'cameras': cameras, 'prefix': prefix,
                  'observation_tick': observation_tick, 'smoothing_alpha': self.smoothing_alpha,
                  'execution_revision': self.REVISION}
        self.records.append(record)

        def infer():
            try:
                result = self.policy.infer(state, images, prefix)
                actions = np.asarray(result['actions'])
                if actions.shape != (50, 14) or not np.isfinite(actions).all():
                    raise ValueError('Expected finite (50, 14) policy actions')
                record.update(finished_monotonic=time.monotonic(),
                              inference_seconds=result['inference_seconds'],
                              prefix_error=result['prefix_error'])
                if prefix is not None and not np.allclose(actions[:4], prefix, atol=5e-5, rtol=0):
                    raise ValueError('RTC result changed the committed four-point prefix')
                chunk = self._prepare(actions, 0 if prefix is None else 4, previous_target, record)
                record['chunk_ready_monotonic'] = time.monotonic()
                return chunk
            except BaseException as exc:
                record.setdefault('finished_monotonic', time.monotonic())
                record.update(failed_monotonic=time.monotonic(), error=repr(exc))
                raise

        return infer

    def _prepare(self, actions, offset, previous_target, record):
        preview = 0 if self.planner is None else self.planner.LOOKAHEAD_STEPS
        available = actions[offset:offset + self.count + preview]
        unsmoothed = self.prepare(available)
        if unsmoothed.shape != available.shape or not np.isfinite(unsmoothed).all():
            raise ValueError('Invalid SDK input targets')
        filtered = interpolate_targets(unsmoothed, previous_target, self.smoothing_alpha)
        next_previous = filtered[self.count - 1].copy()
        target = filtered[:self.count]
        velocity = acceleration = None
        if self.planner is not None:
            target, velocity, acceleration = self.planner.plan(target, lookahead=filtered[self.count:])
        return PreparedChunk(actions[offset:offset + self.count].copy(), unsmoothed[:self.count].copy(),
                             target, next_previous, velocity, acceleration, record, offset)

    def _install(self, chunk):
        self.raw, self.unsmoothed_target, self.target = chunk.raw, chunk.unsmoothed, chunk.target
        self.previous_target = chunk.previous_target
        self.velocity, self.acceleration = chunk.velocity, chunk.acceleration
        self.action_offset = chunk.action_offset
        chunk.record['installed_monotonic'] = time.monotonic()
        self.index = 0

    def start(self, state, images, cameras, velocity=None, reference_position=None, *, hold_prefix=False):
        initial = state if reference_position is None else reference_position
        self.previous_target = self.prepare(np.asarray(initial, dtype=float)[None])[0].copy()
        if self.planner is not None:
            self.planner.start(self.previous_target, velocity)
        prefix = np.repeat(self.previous_target[None], 4, axis=0) if hold_prefix else None
        self._install(self._request(state, images, cameras, prefix, observation_tick=-1)())

    def command(self, state, images, cameras, *, request_next=True, observation_tick=None):
        if self.raw is None:
            raise RuntimeError('Call start before scheduling the first command')
        if self.index == self.count:
            if self.future is None or not self.future.done():
                raise RuntimeError('RTC next chunk was not ready after the four committed points')
            chunk = self.future.result()
            self.future = None
            self._install(chunk)
            self.chunk += 1
        if self.index == self.count - 4 and request_next:
            self.prefix = self.target[-4:].copy()
            self.future = self.pool.submit(self._request(state, images, cameras, self.prefix, observation_tick))
        return self.raw[self.index].copy(), self.target[self.index].copy(), self.chunk, self.index

    def advance(self):
        self.index += 1

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
