"""Bimanual DAgger controller supporting all 4 pedal modes with clean state handling."""
from concurrent.futures import ThreadPoolExecutor
import time
import numpy as np

from yam_dagger.capture.pause import PauseAlignment
from yam_dagger.hardware.trajectory import ARM, DT, GRIPPER, JointPlanner, Reference, limits_from_config
from yam_dagger.leaders.handoff import BIMANUAL_ALIGN_DEG, BIMANUAL_SETTLE_DEG_S, BIMANUAL_STALL_S, PAUSE_ALIGN_DEG_S
from yam_dagger.paths import FOLLOWER_EFFORT_LIMITS, RIGHT_BIMANUAL_EFFORT_LIMITS
from yam_dagger.policy.execution import RtcExecution
from yam_dagger.policy.models import check_startup_chunk
from yam_dagger.web.protocol import ALIGN_ON_PAUSE, PAUSE_FIRST, emit_phase

BOUND_MARGIN_DEG = 2.0
LEADER_STALE_S = 0.1
MAX_GRIPPER_STEP = 0.1
TRIGGER_DEADBAND = 0.01


def check_arm_effort(side, effort, limits):
    exceeded = np.flatnonzero(np.abs(effort) > limits)
    if exceeded.size:
        details = ', '.join(f'J{j + 1} feedback {effort[j]:.3f} N·m, limit ±{limits[j]:g} N·m' for j in exceeded)
        return f'{side} arm effort exceeds teleop limit: {details}'
    return None


class RelativeGrippers:
    """Follow each leader trigger incrementally from the gripper opening held at takeover."""

    def __init__(self, triggers, held):
        self.triggers = self._read(triggers)
        self.target = held.copy()

    @staticmethod
    def _read(triggers):
        values = np.asarray(triggers, dtype=float)
        if values.shape != (2,) or not np.isfinite(values).all():
            raise ValueError('双主臂夹爪读数无效')
        return np.clip(values, 0.0, 1.0)

    def update(self, triggers):
        current = self._read(triggers)
        delta = current - self.triggers
        moved = np.abs(delta) >= TRIGGER_DEADBAND
        self.triggers[moved] = current[moved]
        self.target = np.clip(self.target + np.where(moved, delta, 0.0), 0.0, 1.0)
        return self.target


class InterventionControl:
    """Single bimanual command stream: direct 30 Hz RTC policy + Ruckig planned pause/human."""

    def __init__(self, robot, policy, config, initial):
        self.robot = robot
        self.policy = policy
        self.config = config
        self.bounds = robot.joint_bounds()
        self.limits = config.get('planned_limits') or limits_from_config(config)
        self.planner = JointPlanner(self.limits, self.bounds)
        self.planner.start(robot.prepare_targets(initial))
        self.last = self.planner.state.copy()
        self.destination = 'policy'
        self.mode = 'transition'
        self.awaiting_guide = False
        self.brake = self.planner.brake(self.last)
        self.brake_steps = 0
        self.sync_brake = False
        self.lifecycle = ThreadPoolExecutor(max_workers=1, thread_name_prefix='dagger-policy')
        self.rtc = self.starting = self.retiring = None
        self.generation = 0

    def switch(self, destination, feedback=None):
        if self.destination == destination:
            return
        if self.mode == 'transition' and self.destination == 'paused' and destination == 'human':
            self.destination = destination
            return
        # Direct takeover from policy ends policy output immediately; wait only for guide ack.
        self.awaiting_guide = (self.mode == 'policy' and destination == 'human'
                               and not self.robot.trajectory_active)
        self.destination = destination
        if self.rtc is not None:
            self.retiring = self.lifecycle.submit(self.rtc.close)
            self.rtc = self.starting = None
        self.mode = 'transition'
        if self.awaiting_guide:
            return
        if not self.robot.trajectory_active:
            self._start_from_feedback(feedback)
        self.brake = self.planner.brake(self.last)
        self.brake_steps = 0

    def _start_from_feedback(self, feedback):
        self.planner.start(self.robot.prepare_targets(feedback['position']), feedback['velocity'])
        self.last = self.planner.state.copy()
        self.robot.begin_trajectory(self.last.position, self.last.velocity, self.config['velocity_feedforward'])

    def settled(self, feedback):
        return (self.brake_steps * DT >= self.brake.duration
                and np.max(np.abs(feedback['velocity'][ARM])) <= 0.1)

    def _anchor_human(self, leader, origin):
        self.leader_anchor = leader['position'].copy()
        self.follower_anchor = origin.copy()
        self.gripper_anchor = self.last.position[GRIPPER].copy()
        self.hand_grips = RelativeGrippers(leader['gripper'], self.gripper_anchor)
        self.mode = 'human'

    def step(self, feedback, images, cameras, leader, tick, *, leader_ready=True, human_on_anchor=False):
        proposal = None
        source = self.mode
        self.sync_brake = False
        if self.awaiting_guide:
            if not leader_ready:
                return source, self.last, None
            self._start_from_feedback(feedback)
            rest = self.planner.brake(self.last)
            self._anchor_human(leader, np.asarray(rest.at_time(rest.duration)[0]))
            self.awaiting_guide = False
            return 'human', self.last, None
        if self.mode == 'transition':
            if self.brake_steps * DT < self.brake.duration:
                self.brake_steps += 1
                self.last = self.planner.sample(self.brake, self.brake_steps * DT, self.last.position[GRIPPER])
            elif not leader_ready or not self.settled(feedback):
                pass
            elif self.destination == 'human':
                self.planner.start(self.last.position)
                self._anchor_human(leader, self.last.position[ARM])
                if human_on_anchor:
                    source = 'human'
            elif self.destination == 'paused':
                self.mode = 'paused'
            elif self.rtc is None and (self.retiring is None or self.retiring.done()):
                if self.retiring is not None:
                    self.retiring.result()
                self.rtc = RtcExecution(self.policy, self.robot.prepare_targets,
                                        self.config['execute_points'], smoothing_alpha=1.0, planner=None)
                self.generation += 1
                self.starting = self.lifecycle.submit(
                    self.rtc.start, feedback['position'].copy(), images, cameras, hold_prefix=True)
            elif self.starting is not None and self.starting.done():
                self.starting.result()
                self.mode = 'policy'
        elif self.mode == 'human':
            desired = self.last.position.copy()
            margin = np.deg2rad(BOUND_MARGIN_DEG)
            desired[ARM] = np.clip(self.follower_anchor + (leader['position'] - self.leader_anchor),
                                   self.bounds[:, 0] + margin, self.bounds[:, 1] - margin)
            opening = self.last.position[GRIPPER]
            target_grip = self.hand_grips.update(leader['gripper'])
            desired[GRIPPER] = np.clip(target_grip, opening - MAX_GRIPPER_STEP, opening + MAX_GRIPPER_STEP)
            self.sync_brake = self.planner.plan_teleop_step(self.robot.prepare_targets(desired))
            self.last = self.planner.state.copy()
        elif self.mode == 'policy':
            if self.robot.trajectory_active:
                check_startup_chunk(self.rtc.unsmoothed_target, feedback['position'], self.config)
                self.robot.stop_trajectory()
            proposal, q, _, _ = self.rtc.command(feedback['position'], images, cameras, observation_tick=tick)
            self.last = Reference(q, np.zeros(14), np.zeros(14))
            self.rtc.advance()
        return source, self.last, proposal

    def close(self):
        if self.rtc is not None:
            self.lifecycle.submit(self.rtc.close)
        self.lifecycle.shutdown(wait=True)


class BimanualCapture:
    """Clean 30 Hz bimanual DAgger session supporting all 4 pedal modes and push-to-release."""

    def __init__(self, robot, policy, config, left_leader, left_cal, right_leader,
                 cameras, recorder, read_key, interrupted, push_pair, *, pedal_mode=ALIGN_ON_PAUSE):
        self.robot = robot
        self.policy = policy
        self.config = config
        self.left = left_leader
        self.left_cal = left_cal
        self.right = right_leader
        self.cameras = cameras
        self.recorder = recorder
        self.read_key = read_key
        self.interrupted = interrupted
        self.push_pair = push_pair
        self.pedal_mode = pedal_mode
        self.align_on_pause = pedal_mode == ALIGN_ON_PAUSE
        self.pedal_pause_first = pedal_mode in (ALIGN_ON_PAUSE, PAUSE_FIRST)
        self.left_limits = np.asarray(FOLLOWER_EFFORT_LIMITS, dtype=float)
        self.right_limits = np.asarray(RIGHT_BIMANUAL_EFFORT_LIMITS, dtype=float)

    def _print_banner(self):
        print('操作：A 启动策略 | I 人工接管 | P 交还策略 | Space 暂停 | S 保存 | F 丢弃', flush=True)
        print(f'启动和恢复对齐容差 {BIMANUAL_ALIGN_DEG:g}°，左臂停稳限速 {BIMANUAL_SETTLE_DEG_S:g}°/秒，'
              f'无进展保护 {BIMANUAL_STALL_S:g} 秒。', flush=True)
        if self.align_on_pause:
            print(f'主臂保持模式：暂停时双从臂停稳后双主臂以 {PAUSE_ALIGN_DEG_S:g}°/秒 自动对齐，请保持路径净空。', flush=True)
        elif self.pedal_pause_first:
            print('主臂跟随 · 三步踏板模式：踩踏板依次减速暂停、开始人工录制、交还策略。按 I 可直接接管。', flush=True)
        else:
            print('直接接管模式：策略运行时双主臂跟随，踩踏板直接接管，达标后开始保存并自动裁剪初期停留帧。', flush=True)
        left = '渐入电流重力补偿' if self.push_pair[0].after_push == 'gravity' else '卸力'
        print(f'推动触发后左主臂{left}，右主臂卸力。请持续承托双主臂。', flush=True)

    def _wait_for_start(self):
        emit_phase('ready')
        while not self.interrupted():
            k = self.read_key(0.1)
            if k == 'a':
                return 'start'
            if k in ('eof', 'f', 's'):
                return 'discard'
        return 'unreviewed'

    def _read_sensors(self, now, left_angles):
        right = self.right.latest()
        if self.right.error or right is None or now - right['time'] > LEADER_STALE_S:
            raise RuntimeError(f'右主臂不可用或超时: {self.right.error}')
        images, meta = self.cameras.snapshot()
        if any(now - m['received_monotonic'] > 1.0 for m in meta.values()):
            raise RuntimeError('相机画面超时')
        fb = self.robot.feedback()
        counts, left_time = self.left.read()
        if self.left.error or counts is None or now - left_time > LEADER_STALE_S:
            detail = self.left.error or ('无编码器数据' if counts is None else f'延迟 {(now - left_time) * 1000:.0f} ms')
            raise RuntimeError(f'左主臂不可用或超时: {detail}')
        left_q = self.left_cal.to_joints(counts)
        delta = left_q[:6] - left_angles
        left_angles = left_angles + np.arctan2(np.sin(delta), np.cos(delta))
        left_q[:6] = left_angles
        human_leader = dict(position=np.r_[left_angles, right['position']],
                            gripper=np.array([left_q[6], right['gripper']]))
        efforts = [e for e in (
            check_arm_effort('Left', fb['effort'][:6], self.left_limits),
            check_arm_effort('Right', fb['effort'][7:13], self.right_limits),
        ) if e]
        return right, left_q, left_time, left_angles, human_leader, images, meta, fb, efforts

    def run(self):
        self._print_banner()
        ready = self._wait_for_start()
        if ready != 'start':
            return ready
        initial = self.robot.feedback()
        controller = InterventionControl(self.robot, self.policy, self.config, initial['position'])
        try:
            self.robot.begin_trajectory(controller.last.position, np.zeros(14), self.config['velocity_feedforward'])
            deadline = time.monotonic()
            previous_phase = None
            takeover_by_pedal = False
            zeroing = True
            zero = np.zeros(6)
            left_angles = np.zeros(6)
            parked = alignment = None
            align_started = best_error_deg = last_report = None

            while not self.interrupted():
                time.sleep(max(0.0, deadline - time.monotonic()))
                now = time.monotonic()
                k = self.read_key()
                if k in ('s', 'f', 'eof') or self.interrupted():
                    return {'s': 'save', 'f': 'discard'}.get(k, 'unreviewed')
                if now - deadline >= DT:
                    raise RuntimeError('控制循环超出 30 Hz 周期')
                self.recorder.ready()
                right, left_q, left_time, left_angles, human_leader, images, meta, fb, efforts = (
                    self._read_sensors(now, left_angles))

                # 1. Translate pedal & keyboard input according to selected pedal_mode.
                pedal_press = k == 'pedal'
                if pedal_press:
                    k = {'policy': ' ' if self.pedal_pause_first else 'i',
                         'paused': 'i', 'hold': ' ', 'human': 'p'}.get(previous_phase, '')
                    if self.pedal_pause_first and not k:
                        print('正在切换，已忽略此次踏板输入。请等待状态稳定后再踩。', flush=True)
                if self.align_on_pause:
                    if k in (' ', '!'):
                        if k == ' ' and previous_phase in ('policy', 'hold'):
                            alignment = PauseAlignment(parked if previous_phase == 'policy' else None, now)
                            print('已请求暂停对齐。请让开双主臂路径，等 CONTROL paused 后再接管。', flush=True)
                        else:
                            alignment = None
                        k = ' '
                    if alignment is not None and alignment.target is not None:
                        settled = controller.settled(fb)
                        valid = (alignment.valid(settled, fb['position'], human_leader['position'])
                                 if alignment.guiding else alignment.at_stop(settled, fb['position']))
                        if not valid:
                            alignment = None
                            print('停稳或对齐条件已失效，已暂停。请重新踩踏板对齐。', flush=True)
                    if k == 'i' and (previous_phase != 'paused' or alignment is None or not alignment.guiding):
                        print('尚未确认双主臂对齐，本次接管请求已忽略。', flush=True)
                        k = ''
                    if k in ('p', 'i'):
                        alignment = None
                elif k == '!':
                    k = ' '

                if k == ' ' and controller.destination != 'paused':
                    controller.switch('paused', fb)
                    if pedal_press and not self.align_on_pause:
                        print('踏板请求减速暂停。请等 CONTROL paused 后再踩一次开始人工录制。', flush=True)
                elif k == 'i':
                    if controller.destination != 'human':
                        takeover_by_pedal = pedal_press
                    zeroing = False
                    controller.switch('human', fb)
                    print('请托稳双主臂，看到 CONTROL human 后开始拖动，左右独立渐进卸力。', flush=True)
                elif k == 'p':
                    if controller.destination in ('paused', 'human'):
                        self.right.begin_alignment()
                        self.left.begin_alignment()
                    controller.switch('policy', fb)

                # 2. Coordinate leader readiness, startup zeroing, and pause alignment.
                left_goal = zero if zeroing else fb['position'][:6]
                right_goal = zero if zeroing else fb['position'][7:13]
                fixed_ref = None
                if self.align_on_pause and controller.mode == 'policy':
                    fixed_ref = parked
                    left_goal, right_goal = parked[:6], parked[7:13]
                if alignment is not None:
                    if not alignment.guiding or previous_phase != 'paused':
                        alignment.advance(now, controller.settled(fb), fb['position'],
                                          human_leader['position'], self.left, self.right)
                    fixed_ref = alignment.reference

                if alignment is not None and fixed_ref is not None:
                    leader_ready = False
                elif controller.destination == 'human':
                    paused_flag = controller.mode != 'human'
                    right_ready = self.right.hand_guide(paused=paused_flag,
                                                        gripper=fb['position'][13] if paused_flag else None)
                    left_ready = self.left.hand_guide(paused=paused_flag)
                    leader_ready = right_ready and left_ready
                elif controller.destination == 'paused':
                    right_ready = self.right.hand_guide(paused=True, gripper=fb['position'][13])
                    left_ready = self.left.hand_guide(paused=True)
                    leader_ready = right_ready and left_ready
                else:
                    right_ready = self.right.ready_for_policy(right['position'], right_goal)
                    left_ready = self.left.ready_for_policy(left_angles, left_goal)
                    leader_ready = right_ready and left_ready
                    if controller.mode == 'transition' and not leader_ready:
                        l_err = np.rad2deg(np.abs(np.arctan2(np.sin(left_angles - left_goal),
                                                             np.cos(left_angles - left_goal))).max())
                        r_err = np.rad2deg(np.abs(right['position'] - right_goal).max())
                        err_deg = max(l_err, r_err)
                        if best_error_deg is None or err_deg <= best_error_deg - 0.5:
                            best_error_deg, align_started = err_deg, now
                        stalled = now - align_started > BIMANUAL_STALL_S
                        if last_report is None or now - last_report >= 2.0 or stalled:
                            l_st = '就绪' if left_ready else f'等待{self.left.alignment_wait}'
                            r_st = '就绪' if right_ready else '等待对齐'
                            stage = '主臂回零' if zeroing else '主臂对齐从臂'
                            report = f'最大关节偏差 左 {l_err:.1f}°（{l_st}） / 右 {r_err:.1f}°（{r_st}）'
                            if stalled:
                                raise RuntimeError(f'{stage}连续 {BIMANUAL_STALL_S:g} 秒无进展，{report}')
                            print(f'{stage}中，{report}', flush=True)
                            last_report = now
                    else:
                        align_started = best_error_deg = last_report = None
                    if zeroing and leader_ready:
                        zeroing = False
                        leader_ready = False
                        self.right.begin_alignment()
                        self.left.begin_alignment()
                        left_goal, right_goal = fb['position'][:6], fb['position'][7:13]
                        print('双主臂 J1–J6 回零已确认，开始对齐从臂实测姿态。', flush=True)

                if alignment is not None and not alignment.guiding:
                    leader_ready = False
                if self.align_on_pause and k == 'i' and not leader_ready:
                    controller.switch('paused', fb)
                    print('主臂手拖尚未就绪，已取消接管。请重新对齐。', flush=True)

                # 3. Step follower controller and publish follower & leader references.
                source, ref, proposal = controller.step(
                    fb, images, meta, human_leader, self.recorder.control_ticks,
                    leader_ready=leader_ready,
                    human_on_anchor=self.align_on_pause or (self.pedal_pause_first and takeover_by_pedal),
                )
                if self.interrupted():
                    return 'unreviewed'
                if time.monotonic() - deadline >= DT:
                    raise RuntimeError('拒绝下发过期控制帧')
                if controller.awaiting_guide or source == 'policy':
                    calls = self.robot.command(ref.position)
                else:
                    calls = self.robot.command_trajectory(ref.position, ref.velocity, ref.acceleration)
                if self.align_on_pause and controller.mode == 'policy' and source != 'policy':
                    parked = fb['position'].copy()

                right_ref = left_ref = gripper_ref = None
                if fixed_ref is not None:
                    left_ref, right_ref = fixed_ref[:6].copy(), fixed_ref[7:13].copy()
                    gripper_ref = float(np.clip(fixed_ref[13], 0.0, 1.0))
                elif controller.destination == 'policy':
                    left_ref = (self.robot.last_target[:6] if source == 'policy' else left_goal).copy()
                    right_ref = (self.robot.last_target[7:13] if source == 'policy' else right_goal).copy()
                    gripper_ref = float(np.clip(fb['position'][13], 0.0, 1.0))
                elif controller.destination == 'paused':
                    gripper_ref = float(np.clip(fb['position'][13], 0.0, 1.0))

                if right_ref is not None:
                    self.right.follow(right_ref, gripper=gripper_ref, paused=controller.destination == 'paused')
                if left_ref is not None:
                    self.left.follow(left_ref)

                # 4. Record active frame & emit UI phase transitions.
                row = dict(
                    time=now, control_source=source, intervention=source == 'human',
                    takeover_by_pedal=source == 'human' and takeover_by_pedal,
                    leader_reference_rad=right_ref, leader_gripper_reference=gripper_ref,
                    leader_torque_enabled=self.right.enabled.is_set(),
                    left_leader_reference_rad=left_ref,
                    left_leader_torque_enabled=self.left.enabled.is_set(),
                    policy_generation=controller.generation, policy_action=proposal,
                    state=fb['position'], action=ref.position,
                    command_velocity=ref.velocity, command_acceleration=ref.acceleration,
                    leader_time=right['time'], left_leader_time=left_time,
                    leader_joints=right['joints'][:6], leader_gripper=right['gripper'],
                    leader_state=np.r_[left_q, right['joints'][:6], right['gripper']],
                    leader_release_stage=[m.stage for m in self.push_pair],
                    leader_gravity_fraction=[m.gravity_fraction for m in self.push_pair],
                    leader_fade_limit_ma=[m.limits for m in self.push_pair],
                    leader_stiffness_fraction=[m.stiffness_fraction for m in self.push_pair],
                    leader_measured_current_ma=[m.measured_ma for m in self.push_pair],
                    state_read_started=min(a['read_started'] for a in fb['arms'].values()),
                    state_read_finished=max(a['read_finished'] for a in fb['arms'].values()),
                    command_call_started=min(c['call_started'] for c in calls.values()),
                    command_call_finished=max(c['call_finished'] for c in calls.values()),
                    sent=True,
                )
                if source == 'human':
                    delta = np.zeros(14)
                    delta[ARM] = human_leader['position'] - controller.leader_anchor
                    delta[GRIPPER] = ref.position[GRIPPER] - controller.gripper_anchor
                    row['human_input_delta'] = delta
                if controller.sync_brake:
                    row['planner_sync_brake'] = True
                if efforts:
                    row['effort_limit_events'] = efforts
                first_saved = self.recorder.record(row, images, meta)

                phase = source
                if self.align_on_pause and controller.destination == 'paused':
                    if alignment is None and source == 'paused':
                        phase = 'hold'
                    elif alignment is not None and (source != 'paused' or not leader_ready):
                        phase = 'aligning' if alignment.target is not None else 'transition'
                if phase != previous_phase:
                    if phase == 'paused' and self.align_on_pause and alignment is not None:
                        print(f'双主臂已对齐。从臂停稳 {alignment.started_at - alignment.requested_at:.2f} 秒，'
                              f'主臂对齐 {now - alignment.started_at:.2f} 秒。托稳后踩踏板或按 I 开始人工录制。', flush=True)
                    print(f'CONTROL {phase}', flush=True)
                    emit_phase(phase, now)
                    previous_phase = phase
                if first_saved is not None:
                    print(f'踏板接管保存条件达标，已从控制帧 {first_saved} 开始保留双从臂轨迹和三路图像。', flush=True)
                deadline += DT
            return 'unreviewed'
        finally:
            emit_phase('ended')
            self.left.release()
            self.right.release()
            try:
                self.robot.stop_trajectory()
            finally:
                controller.close()
            if not self.right.released.wait(1.0):
                raise RuntimeError(f'右主臂卸力未确认: {self.right.error}')
            if not self.left.released.wait(1.0):
                raise RuntimeError(f'左主臂卸力未确认: {self.left.error}')
