"""Sequential teacher training with bounded OOM retries, evaluation, and durable status.

Run with the IsaacLab Python interpreter. This parent process does not load Kit.
Each profile gets its own simulator process and separate checkpoints.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/rsl_rl"))
from _support.biped import latest_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--state_bank", type=Path)
    parser.add_argument("--resume_from", type=Path, help="A prior supervisor output containing profile checkpoint folders")
    parser.add_argument("--recovery_resume_from", type=Path, help="Override the fall_recovery source supervisor output")
    parser.add_argument("--profiles", nargs="+", choices=("quad_walk", "fall_recovery"), default=("quad_walk", "fall_recovery"))
    parser.add_argument("--require_completed_source", action="store_true", help="Gate each profile on a completed prior training/play/evaluation suite")
    parser.add_argument("--num_envs", type=int, default=2048)
    parser.add_argument("--iterations", type=int, default=10000)
    parser.add_argument("--evaluation_envs", type=int, default=64)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.num_envs < 64 or args.iterations < 1 or args.evaluation_envs < 1:
        parser.error("Need >=64 training environments and positive iterations/evaluation environments")
    if not args.resume_from and not args.state_bank:
        parser.error("Supply --state_bank or --resume_from")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    status_path = args.output / "status.json"
    if status_path.exists():
        parser.error("Output already contains status.json; use a new output directory")
    status = {"state": "running", "supervisor_pid": os.getpid(), "started_utc": datetime.now(timezone.utc).isoformat(),
              "python": sys.executable, "profiles": {}}

    def persist():
        status["updated_utc"] = datetime.now(timezone.utc).isoformat()
        temp = status_path.with_suffix(".tmp")
        temp.write_text(json.dumps(status, indent=2))
        temp.replace(status_path)

    def execute(command, logfile, marker, record):
        record.update(command=command, log=str(logfile), state="running")
        persist()
        print(f"[SUPERVISOR] {command}", flush=True)
        started = time.monotonic()
        with logfile.open("w") as stream:
            process = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
            record["pid"] = process.pid
            persist()
            while True:
                try:
                    code = process.wait(timeout=30)
                    break
                except subprocess.TimeoutExpired:
                    record["elapsed_seconds"] = time.monotonic() - started
                    persist()
        output = logfile.read_text(errors="replace")
        record.update(exit_code=code, seconds=time.monotonic() - started,
                      state="passed" if code == 0 and marker in output else "failed")
        persist()
        return record["state"] == "passed", output

    persist()
    for profile in args.profiles:
        item = status["profiles"][profile] = {"state": "running", "attempts": []}
        persist()
        try:
            source_root = args.recovery_resume_from if profile == "fall_recovery" and args.recovery_resume_from else args.resume_from
            if args.require_completed_source:
                if source_root is None:
                    raise ValueError("--require_completed_source requires --resume_from")
                previous = json.loads((source_root / "status.json").read_text())
                if previous.get("profiles", {}).get(profile, {}).get("state") != "completed":
                    raise RuntimeError("Source profile has not passed training, playback, and evaluation")
            source = latest_checkpoint(source_root / profile) if source_root else None
            num_envs = args.num_envs
            succeeded = False
            for attempt in range(3):
                command = [sys.executable, "-u", "scripts/rsl_rl/train_modes.py", "--training_profile", profile,
                           "--num_envs", str(num_envs), "--max_iterations", str(args.iterations), "--headless",
                           "--device", args.device, "--log_root", str(args.output / profile)]
                if source:
                    command += ["--resume_path", str(source)]
                elif profile == "fall_recovery":
                    command += ["--state_bank", str(args.state_bank.resolve())]
                record = {"num_envs": num_envs}
                item["attempts"].append(record)
                ok, output = execute(command, args.output / f"{profile}_train_{attempt}.log", "[TRAIN COMPLETE]", record)
                if ok:
                    succeeded = True
                    break
                if any(term in output.lower() for term in ("out of memory", "cuda_error_out_of_memory", "failed to allocate")) and num_envs > 64:
                    num_envs = max(64, num_envs // 2)
                    try:
                        source = latest_checkpoint(args.output / profile)
                    except FileNotFoundError:
                        pass
                else:
                    break
            if not succeeded:
                raise RuntimeError("Training failed; see attempt logs")
            checkpoint = latest_checkpoint(args.output / profile)
            # Require real, finite checkpoint tensors, even if Kit exits successfully after an error.
            import torch
            saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
            if any(not torch.isfinite(v).all() for v in saved["model_state_dict"].values()):
                raise RuntimeError("Nonfinite checkpoint weights")
            item["checkpoint"] = str(checkpoint)
            for name, extra, marker in (
                ("play", ["--steps", "50"], "[PLAY COMPLETE]"),
                ("evaluation", ["--evaluate", "--evaluation_seconds", "15", "--evaluation_output", str(args.output / f"{profile}_evaluation.json")], "[EVALUATION COMPLETE]"),
            ):
                command = [sys.executable, "-u", "scripts/rsl_rl/play_modes.py", "--training_profile", profile,
                           "--checkpoint", str(checkpoint), "--num_envs", str(args.evaluation_envs), "--headless",
                           "--device", args.device, *extra]
                record = item[name] = {}
                ok, _ = execute(command, args.output / f"{profile}_{name}.log", marker, record)
                if not ok:
                    raise RuntimeError(f"{name} failed; see log")
            item["state"] = "completed"
        except Exception as exc:
            item.update(state="failed", error=str(exc))
        persist()
    status["state"] = "completed" if all(p["state"] == "completed" for p in status["profiles"].values()) else "failed"
    persist()
    print(f"[SUPERVISOR COMPLETE] {status_path}; state={status['state']}", flush=True)
    if status["state"] != "completed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
