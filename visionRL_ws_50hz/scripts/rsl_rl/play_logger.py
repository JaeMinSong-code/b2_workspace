"""play_b2.py 재생 데이터 로깅 + 종료 시 PNG와 원시 NPZ 저장.

실시간 플롯이 아니라, 재생 루프 동안 값만 쌓아뒀다가 종료 시점에
한 번에 그려서 PNG로 저장한다.

주의: 이 파일 이름을 logging.py로 바꾸면 파이썬 표준 logging 모듈을
가려서 isaaclab 내부 import가 깨진다. play_logger 이름을 유지할 것.
"""

import os
from datetime import datetime

import matplotlib

matplotlib.use("Agg")  # 창 없이 파일로만 저장 (headless 안전)
import matplotlib.pyplot as plt
import numpy as np

FOOT_NAMES = ["FL", "FR", "RL", "RR"]


def _quat_to_roll_pitch(q) -> tuple[float, float]:
    """(w, x, y, z) 쿼터니언 → roll, pitch [rad]."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
    return roll, pitch


def _quat_rotate_inverse(q, v):
    """World vector to body coordinates; Isaac Lab quaternions are (w, x, y, z)."""
    cross = np.cross(q[1:], v)
    return v - 2.0 * q[0] * cross + 2.0 * np.cross(q[1:], cross)


class PlayLogger:
    """B2LabEnv에서 매 스텝 상태를 기록하고 종료 시 PNG로 플롯."""

    def __init__(self, env, env_idx: int = 0):
        self.env = env  # B2LabEnv (unwrapped)
        self.idx = env_idx
        if not 0 <= env_idx < env.num_envs:
            raise ValueError(f"env_idx must be in [0, {env.num_envs}), got {env_idx}")
        self.joint_names = list(env._robot.data.joint_names)  # [12] 관절 이름
        self.t = []
        self.cmd = []           # goal velocity in body xy
        self.lin_vel = []       # body frame [vx, vy] actual
        self.ang_vel_z = []     # actual yaw rate
        self.roll_pitch = []    # [roll, pitch] (rad)
        self.body_height = []   # 지형 기준 몸통 높이 (height scanner)
        self.contact_des = []   # [4] desired contact (0~1, gait 위상 smoothing)
        self.contact_act = []   # [4] actual contact (0/1)
        self.foot_height = []   # [4] 발 world z
        self.foot_clearance = []  # [4] foot bottom above ground directly beneath it [m]
        self.foot_speed_xy = []  # [4] world horizontal speed [m/s]
        self.reset = []         # selected environment reset on this step
        self.joint_pos = []     # [12] 관절 각도 (rad)
        self.joint_vel = []     # [12] 관절 각속도 (rad/s)
        self.joint_torque = []  # [12] 인가 토크 (Nm, applied_torque = 클리핑 후)

    def log_step(self, sim_time: float, dones=None):
        env, i = self.env, self.idx
        robot = env._robot
        quat = robot.data.root_quat_w[i].detach().cpu().numpy()
        # Read the current goal and pose, including immediately after auto-reset.
        # Cached goal headings and foot/contact buffers can belong to the previous step.
        goal_idx = min(int(env.cur_goal_idx[i]), env.num_goals - 1)
        direction = (env.goal_positions[i, goal_idx, :2] - robot.data.root_pos_w[i, :2]).detach().cpu().numpy()
        command_w = np.zeros(3)
        command_w[:2] = direction / (np.linalg.norm(direction) + 1e-5) * float(env.cmd_vel[i])
        foot_pos = robot.data.body_pos_w[i, env._feet_ids].detach().cpu().numpy()
        foot_vel = robot.data.body_lin_vel_w[i, env._feet_ids].detach().cpu().numpy()
        forces = env._contact_sensor.data.net_forces_w_history[i][:, env._feet_ids_contact].detach().cpu().numpy()
        contact = (np.linalg.norm(forces, axis=-1).max(axis=0) > 1.0).astype(float)
        ground_z = []
        for scanner in (env._foot_scanner_fl, env._foot_scanner_fr, env._foot_scanner_rl, env._foot_scanner_rr):
            hits = scanner.data.ray_hits_w[i]
            # The odd, symmetric 5x5 ray grid has its central ray under the foot.
            ground_z.append(float(hits[hits.shape[0] // 2, 2]))
        ground_z = np.asarray(ground_z)
        clearance = foot_pos[:, 2] - env.cfg.foot_radius - ground_z
        clearance[~np.isfinite(ground_z)] = np.nan
        # Construct the whole row first: a failed read must not leave partial data.
        row = {
            "t": sim_time,
            "cmd": _quat_rotate_inverse(quat, command_w)[:2],
            "lin_vel": robot.data.root_lin_vel_b[i, :2].detach().cpu().numpy().copy(),
            "ang_vel_z": float(robot.data.root_ang_vel_b[i, 2]),
            "roll_pitch": _quat_to_roll_pitch(quat),
            "body_height": float(env.com_height[i, 0]),
            "contact_des": env.desired_contact_states[i].detach().cpu().numpy().copy(),
            "contact_act": contact,
            "foot_height": foot_pos[:, 2].copy(),
            "foot_clearance": clearance,
            "foot_speed_xy": np.linalg.norm(foot_vel[:, :2], axis=-1),
            "reset": bool(env.reset_buf[i] if dones is None else dones[i]),
            "joint_pos": robot.data.joint_pos[i].detach().cpu().numpy().copy(),
            "joint_vel": robot.data.joint_vel[i].detach().cpu().numpy().copy(),
            "joint_torque": robot.data.applied_torque[i].detach().cpu().numpy().copy(),
        }
        for key, value in row.items():
            getattr(self, key).append(value)

    def save(self, out_dir: str, target_height: float | None = None) -> str | None:
        """플롯을 항목별로 각각 PNG 한 장씩, 한 폴더 안에 저장. 폴더 경로 반환.

        모든 그래프는 선(line)만 사용 — 색 채우기 없음.
        데이터가 없으면 None.
        """
        if len(self.t) < 2:
            return None

        # 이번 재생 결과를 담을 폴더 (타임스탬프)
        run_dir = os.path.join(out_dir, datetime.now().strftime("play_%Y-%m-%d_%H-%M-%S_%f"))
        os.makedirs(run_dir, exist_ok=True)

        fields = ("t", "cmd", "lin_vel", "ang_vel_z", "roll_pitch", "body_height",
                  "contact_des", "contact_act", "foot_height", "foot_clearance",
                  "foot_speed_xy", "reset", "joint_pos", "joint_vel", "joint_torque")
        raw = {name: np.asarray(getattr(self, name)) for name in fields}
        np.savez_compressed(os.path.join(run_dir, "data.npz"), **raw,
                            env_idx=self.idx, joint_names=self.joint_names, foot_names=FOOT_NAMES,
                            sample_timing="after env.step; reset samples contain the new episode state")
        # Auto-reset teleports the robot. Break lines at those samples instead of
        # drawing a large motion across two different episodes; retain raw values above.
        plot = {name: values.astype(float, copy=True) for name, values in raw.items()}
        for name, values in plot.items():
            if name not in ("t", "reset"):
                values[raw["reset"]] = np.nan
        t, cmd, lin_vel = plot["t"], plot["cmd"], plot["lin_vel"]
        ang_vel_z, body_height = plot["ang_vel_z"], plot["body_height"]
        roll_pitch = np.rad2deg(plot["roll_pitch"])
        contact_des, contact_act = plot["contact_des"], plot["contact_act"]
        foot_height, foot_clearance = plot["foot_height"], plot["foot_clearance"]
        foot_speed_xy = plot["foot_speed_xy"]

        def _save(name: str, plot_fn, ylabel: str, title: str):
            """단일 항목 플롯 한 장 저장."""
            fig, ax = plt.subplots(figsize=(10, 4))
            plot_fn(ax)
            ax.set_xlabel("time [s]")
            ax.set_ylabel(ylabel)
            ax.set_title(title)
            ax.grid(True, lw=0.3, alpha=0.5)
            ax.legend(loc="upper right")
            fig.tight_layout()
            fig.savefig(os.path.join(run_dir, name), dpi=150)
            plt.close(fig)

        # 1) 몸통 선속도 vx (ref vs actual)
        def _vx(ax):
            ax.plot(t, cmd[:, 0], "k--", label="ref")
            ax.plot(t, lin_vel[:, 0], "b-", label="actual")
        _save("01_lin_vel_x.png", _vx, "vx [m/s]", "Body linear velocity x")

        # 2) 몸통 선속도 vy (ref vs actual)
        def _vy(ax):
            ax.plot(t, cmd[:, 1], "k--", label="ref")
            ax.plot(t, lin_vel[:, 1], "b-", label="actual")
        _save("02_lin_vel_y.png", _vy, "vy [m/s]", "Body linear velocity y")

        # Parkour tracks goal heading, not a commanded yaw rate.
        def _wz(ax):
            ax.plot(t, ang_vel_z, "b-", label="actual")
        _save("03_ang_vel_z.png", _wz, "wz [rad/s]", "Body angular velocity (yaw)")

        # 4) 자세 (roll, pitch)
        def _ori(ax):
            ax.plot(t, roll_pitch[:, 0], "b-", label="roll")
            ax.plot(t, roll_pitch[:, 1], "r-", label="pitch")
            ax.axhline(0.0, color="k", lw=0.5)
        _save("04_orientation.png", _ori, "angle [deg]", "Body orientation (roll/pitch)")

        # 5) 몸통 높이
        def _bh(ax):
            ax.plot(t, body_height, "b-", label="actual")
            if target_height is not None:
                ax.axhline(target_height, color="k", ls="--", label=f"target {target_height:.2f}")
        _save("05_body_height.png", _bh, "height [m]", "Body height")

        # 6) 발별 contact (desired vs actual) — 발마다 개별 PNG
        for f in range(4):
            def _ct(ax, f=f):
                ax.plot(t, contact_des[:, f], "k--", lw=1.0, label="desired")
                ax.plot(t, contact_act[:, f], "b-", lw=1.0, label="actual")
                ax.set_ylim(-0.05, 1.05)
            _save(f"06_contact_{FOOT_NAMES[f]}.png", _ct,
                  "contact (0/1)", f"Foot contact {FOOT_NAMES[f]}")

        # 7) 발 높이 (world z) — 발마다 개별 PNG
        for f in range(4):
            def _fh(ax, f=f):
                ax.plot(t, foot_height[:, f], "b-", label=FOOT_NAMES[f])
            _save(f"07_foot_height_{FOOT_NAMES[f]}.png", _fh,
                  "foot z [m]", f"Foot height {FOOT_NAMES[f]}")

        # 8~10) 관절 각도/각속도/토크 — 다리별로 묶어서 (다리당 hip/thigh/calf 3선)
        joint_pos = plot["joint_pos"]        # [T, 12]
        joint_vel = plot["joint_vel"]        # [T, 12]
        joint_torque = plot["joint_torque"]  # [T, 12]
        names = self.joint_names

        # 관절 이름 접두사(FL/FR/RL/RR)로 인덱스 그룹핑. 못 맞추면 전체를 한 그룹으로.
        leg_groups: dict[str, list[int]] = {}
        for j, nm in enumerate(names):
            leg = nm.split("_")[0]
            leg_groups.setdefault(leg, []).append(j)

        def _joint_plot(prefix: str, data: np.ndarray, ylabel: str, title: str):
            for leg, idxs in leg_groups.items():
                def _p(ax, idxs=idxs):
                    for j in idxs:
                        ax.plot(t, data[:, j], "-", lw=1.0, label=names[j])
                _save(f"{prefix}_{leg}.png", _p, ylabel, f"{title} — {leg}")

        _joint_plot("08_joint_pos", joint_pos, "angle [rad]", "Joint position")
        _joint_plot("09_joint_vel", joint_vel, "vel [rad/s]", "Joint velocity")
        _joint_plot("10_joint_torque", joint_torque, "torque [Nm]", "Joint torque")

        for f in range(4):
            def _clearance(ax, f=f):
                ax.plot(t, foot_clearance[:, f], "b-", label="foot bottom above local ground")
                ax.axhline(0.0, color="k", lw=0.5)
            _save(f"11_foot_clearance_{FOOT_NAMES[f]}.png", _clearance,
                  "clearance [m]", f"Foot clearance {FOOT_NAMES[f]}")

            def _speed(ax, f=f):
                speed = foot_speed_xy[:, f]
                ax.plot(t, speed, color="0.6", label="horizontal speed")
                ax.plot(t, np.where(contact_act[:, f] > 0.5, speed, np.nan),
                        "r-", label="horizontal speed during contact")
            _save(f"12_foot_speed_{FOOT_NAMES[f]}.png", _speed,
                  "speed [m/s]", f"Foot horizontal speed {FOOT_NAMES[f]}")

        return run_dir
