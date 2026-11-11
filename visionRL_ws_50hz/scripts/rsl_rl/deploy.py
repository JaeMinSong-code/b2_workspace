"""Export a parkour teacher or depth student to TorchScript and optionally ONNX."""

import argparse
from pathlib import Path

from policy_io import export_policy, load_policy_bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=None, help="Teacher .pt; defaults to the latest b2_parkour run.")
    parser.add_argument("--depth_checkpoint", default=None, help="Optional depth student .pt.")
    parser.add_argument("--hist_encoding", action="store_true", help="Use the RMA history encoder.")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--onnx", action="store_true", help="Also export ONNX (requires onnx).")
    args = parser.parse_args()
    bundle = load_policy_bundle(args.checkpoint, args.depth_checkpoint, hist_encoding=args.hist_encoding)
    source = bundle.model_path
    output_dir = Path(args.output_dir).expanduser() if args.output_dir else source.parent / f"{source.stem}_export"
    export_policy(bundle.teacher, output_dir, hist_encoding=bundle.hist_encoding, depth=bundle.depth, onnx=args.onnx)
    print(f"[INFO] Exported parkour policy: {output_dir.resolve()}")
    print("[INFO] TorchScript parity passed; input/action contract is recorded in policy.json")


if __name__ == "__main__":
    main()
