"""Bounded-memory CSV recording for environment zero."""
import csv
from pathlib import Path


class Recorder:
    def __init__(self, path, env):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = path.open("w", newline="")
        self.writer = csv.writer(self.file)
        fields = ["step", "time_s"]
        fields += [f"command_{k}" for k in ("vx", "vy", "wz")]
        fields += [f"world_{v}_{axis}" for v in ("lin_vel", "ang_vel") for axis in "xyz"]
        fields += ["base_z"]
        fields += [f"{kind}_{name}" for kind in ("action", "joint_pos", "joint_vel", "torque") for name in env._robot.joint_names]
        self.writer.writerow(fields)

    def record(self, step, env, command, actions):
        data = env._robot.data
        row = [step, step * env.step_dt, *command]
        for tensor in (data.root_lin_vel_w, data.root_ang_vel_w):
            row.extend(tensor[0].tolist())
        row.append(data.root_pos_w[0, 2].item())
        for tensor in (actions, data.joint_pos, data.joint_vel, data.applied_torque):
            row.extend(tensor[0].tolist())
        self.writer.writerow(row)

    def close(self):
        self.file.close()
