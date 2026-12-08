"""Export a trained elevation policy as an ONNX deployment bundle (no Isaac Sim needed).

Writes <run>/model_<iter>_export/ with policy.onnx, policy.pt, the deployment
contract (params/env.yaml) and golden.npz; see deploy_bundle.py.
"""

import argparse
from pathlib import Path

import common
from deploy_bundle import export_deploy_bundle
from policy_io import load_policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common.add_run_args(parser)
    parser.add_argument("--output-dir", default=None, help="Default: <run>/<checkpoint stem>_export.")
    args = parser.parse_args()
    checkpoint = common.resolve_checkpoint(args.checkpoint, args.experiment_name, args.load_run)
    env_yaml = checkpoint.parent / "params" / "env.yaml"
    if not env_yaml.is_file():
        parser.error(f"{env_yaml} not found; export needs the run's params/ folder beside the checkpoint")
    output_dir = Path(args.output_dir).expanduser() if args.output_dir else checkpoint.parent / f"{checkpoint.stem}_export"
    output_dir, error = export_deploy_bundle(load_policy(checkpoint), output_dir, env_yaml, checkpoint=checkpoint)
    print(f"[INFO] Checkpoint: {checkpoint}")
    print(f"[INFO] Deployment bundle: {output_dir.resolve()}")
    print(f"[INFO] ONNX vs PyTorch over the golden set: max_abs_error={error:.3e}")


if __name__ == "__main__":
    main()
