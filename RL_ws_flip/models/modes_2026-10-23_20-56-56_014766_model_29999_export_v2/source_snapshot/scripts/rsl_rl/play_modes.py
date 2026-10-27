"""Unified playback entrypoint; see README.md for profiles and options."""
import sys
import traceback
from cli_args import unified_parser, validate_unified_args
from isaaclab.app import AppLauncher


def main():
    parser = unified_parser()
    args = parser.parse_args()
    validate_unified_args(parser, args)
    app = AppLauncher(args).app
    failed = False
    try:
        from _support.profiles import configure_imports
        configure_imports(args)
        from _support.playback import play
        play(args, app)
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
