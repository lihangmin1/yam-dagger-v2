"""Coordinate a deliberate follower stop, fixed two-arm leader alignment, and guide readiness."""
import numpy as np

from yam_dagger.hardware.trajectory import ARM
from yam_dagger.leaders.handoff import BIMANUAL_ALIGN_DEG, BIMANUAL_STALL_S, PAUSE_ALIGN_DEG_S


class PauseAlignment:
    """Single pause-alignment lifecycle owned exclusively by the foreground 30 Hz loop."""

    FOLLOWER_QUIET_S = 0.2
    FOLLOWER_QUIET_RAD = np.deg2rad(0.25)

    def __init__(self, parked, now):
        self.reference = parked
        self.target = None
        self.guiding = False
        self.still_since = None
        self.requested_at = now
        self.started_at = None
        self.guide_requested_at = None
        self.last_report = None

    def followers_quiet(self, now, q):
        if self.still_since is None:
            self.low = self.high = q.copy()
            self.still_since = now
        self.low = np.minimum(self.low, q)
        self.high = np.maximum(self.high, q)
        if np.max(self.high - self.low) > self.FOLLOWER_QUIET_RAD:
            self.low = self.high = q.copy()
            self.still_since = now
        return now - self.still_since >= self.FOLLOWER_QUIET_S

    @staticmethod
    def errors(leader, follower):
        delta = leader - follower[ARM]
        delta[:6] = np.arctan2(np.sin(delta[:6]), np.cos(delta[:6]))
        return np.rad2deg(np.max(abs(delta.reshape(2, 6)), axis=1))

    def at_stop(self, settled, follower):
        return (settled and self.target is not None
                and np.max(abs(follower[ARM] - self.target[ARM])) <= np.deg2rad(BIMANUAL_ALIGN_DEG))

    def valid(self, settled, follower, leader):
        return self.at_stop(settled, follower) and np.max(self.errors(leader, follower)) <= BIMANUAL_ALIGN_DEG

    def advance(self, now, settled, follower, leader, left, right):
        if self.target is None:
            if not settled:
                self.still_since = None
            if settled and self.followers_quiet(now, follower[ARM]):
                self.reference = self.target = follower.copy()
                left.begin_alignment(for_pause=True)
                right.begin_alignment(for_pause=True)
                self.started_at = now
                print(f'双从臂已停稳，双主臂开始对齐，左右 J1–J6 限速均为 {PAUSE_ALIGN_DEG_S:g}°/秒。'
                      '请保持路径净空。', flush=True)
            elif now - self.requested_at > BIMANUAL_STALL_S:
                raise RuntimeError('暂停时双从臂未能停稳，未启动主臂对齐')
            return
        if self.guiding:
            if now - self.guide_requested_at > BIMANUAL_STALL_S:
                raise RuntimeError('暂停对齐后等待双主臂手拖就绪超时')
            return
        errors = self.errors(leader, self.target)
        left_ready = left.ready_for_policy(leader[:6], self.target[:6])
        right_ready = right.ready_for_policy(leader[6:], self.target[7:13])
        if (left_ready and right_ready and max(errors) <= BIMANUAL_ALIGN_DEG
                and self.valid(settled, follower, leader)):
            self.guiding = True
            self.reference = None
            self.guide_requested_at = now
            return
        if self.last_report is None or now - self.last_report >= 2.0:
            left_status = '就绪' if left_ready else f'等待{left.alignment_wait}'
            right_status = '就绪' if right_ready else '等待对齐'
            print(f'暂停对齐，最大关节偏差 左 {errors[0]:.1f}°（{left_status}） / '
                  f'右 {errors[1]:.1f}°（{right_status}），按空格可中止对齐。', flush=True)
            self.last_report = now
