"""Unified training entrypoint; see README.md for --training_profile choices."""
import sys
import traceback
from cli_args import unified_parser, validate_unified_args
from isaaclab.app import AppLauncher


def main():
    parser = unified_parser(training=True)
    args = parser.parse_args()
    validate_unified_args(parser, args, training=True)
    if args.training_profile in ("quad_return", "biped"):
        from _support.quad_return import prepare_training
        prepare_training(args)
    elif args.training_profile == "fall_recovery":
        from _support.quadruped import prepare_training
        prepare_training(args)
    app = AppLauncher(args).app
    failed = False
    try:
        from _support.profiles import configure_imports
        configure_imports(args)
        from _support.training import train
        train(args)
    except Exception:
        failed = True
        traceback.print_exc()
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        app.close(skip_cleanup=False)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
