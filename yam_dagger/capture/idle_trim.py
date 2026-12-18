"""Motion-start trigger and removable initial-wait filter for direct-takeover pedal mode."""
import numpy as np

from yam_dagger.hardware.trajectory import ARM, GRIPPER, vector

SEARCH_FRAMES = 15
MAX_FRAMES = 150
MIN_IDLE_FRAMES = 16
KEEP_FRAMES = 4
IDLE_JOINT_DEG = 0.5
IDLE_GRIP = 0.01
JOIN_JOINT_DEG = 0.1
JOIN_GRIP = 0.005
JOIN_VELOCITY_DEG_S = 3.0
JOIN_ACCELERATION_DEG_S2 = 100.0


def filter_settings():
    return dict(
        search_frames=SEARCH_FRAMES, max_frames=MAX_FRAMES, min_idle_frames=MIN_IDLE_FRAMES,
        keep_each_end=KEEP_FRAMES, joint_range_deg=IDLE_JOINT_DEG, gripper_range=IDLE_GRIP,
        join_joint_deg=JOIN_JOINT_DEG, join_gripper=JOIN_GRIP,
        join_velocity_deg_s=JOIN_VELOCITY_DEG_S, join_acceleration_deg_s2=JOIN_ACCELERATION_DEG_S2,
    )


class HumanMotionStart:
    """Measure follower motion from the first human frame of each direct pedal takeover."""

    JOINT_THRESHOLD_DEG = 1.0
    JOINT_THRESHOLD_RAD = np.deg2rad(JOINT_THRESHOLD_DEG)
    GRIPPER_THRESHOLD = 0.02

    def __init__(self, *, allow_gripper_trigger=False):
        self.allow_gripper_trigger = allow_gripper_trigger
        self.reset()

    def reset(self):
        self.origin = None
        self.started = False

    def accept(self, row):
        if self.started:
            return True
        joints = vector(row.get('state'), 'state')[ARM]
        if self.origin is None:
            self.origin = joints
        self.started = bool(np.any(abs(joints - self.origin) >= self.JOINT_THRESHOLD_RAD - 1e-12))
        if self.allow_gripper_trigger and not self.started:
            opening_delta = vector(row.get('human_input_delta'), 'human_input_delta')[GRIPPER]
            self.started = bool(np.any(abs(opening_delta) >= self.GRIPPER_THRESHOLD - 1e-12))
        return self.started


def idle_span(rows):
    """Longest quiet prefix candidate [start, end) beginning within SEARCH_FRAMES."""
    if len(rows) < MIN_IDLE_FRAMES:
        return None
    values = np.asarray([(r['state'], r['action']) for r in rows], dtype=float)
    limit = np.full(14, np.deg2rad(IDLE_JOINT_DEG))
    limit[GRIPPER] = IDLE_GRIP
    best = None
    longest = MIN_IDLE_FRAMES - 1
    for start in range(min(SEARCH_FRAMES, len(rows) - MIN_IDLE_FRAMES + 1)):
        part = values[start:]
        width = np.maximum.accumulate(part) - np.minimum.accumulate(part)
        moving = np.flatnonzero(np.any(width > limit + 1e-12, axis=(1, 2)))
        length = int(moving[0]) if moving.size else len(part)
        if length > longest:
            longest = length
            best = start, start + length
    return best


def idle_cut(rows, span):
    """Return the middle slice to remove, or None if no smooth single-frame join exists."""
    if span is None:
        return None
    start, end = span
    if any(r.get('effort_limit_events') or r.get('planner_sync_brake') for r in rows[start:end]):
        return None
    left = np.arange(start + KEEP_FRAMES - 1, min(start + SEARCH_FRAMES, end))
    right = np.arange(max(start, end - SEARCH_FRAMES), end - KEEP_FRAMES + 1)
    removed = right[None, :] - left[:, None] - 1
    valid = removed > 0
    limits = np.full(14, np.deg2rad(JOIN_JOINT_DEG))
    limits[GRIPPER] = JOIN_GRIP
    for key in ('state', 'action'):
        values = np.asarray([r[key] for r in rows], dtype=float)
        valid &= np.all(abs(values[left, None] - values[right]) <= limits + 1e-12, axis=2)
    for key, max_step in (('command_velocity', JOIN_VELOCITY_DEG_S),
                          ('command_acceleration', JOIN_ACCELERATION_DEG_S2)):
        if any(key not in r for r in rows):
            return None
        values = np.asarray([r[key] for r in rows], dtype=float)[:, ARM]
        valid &= np.all(abs(values[left, None] - values[right]) <= np.deg2rad(max_step) + 1e-12, axis=2)
    if not valid.any():
        return None
    i, j = np.unravel_index(np.argmax(np.where(valid, removed, 0)), removed.shape)
    return slice(int(left[i]) + 1, int(right[j]))
