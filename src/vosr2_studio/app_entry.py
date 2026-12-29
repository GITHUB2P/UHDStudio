"""Entry point shared by the package, CLI and packaged Windows executable."""

from __future__ import annotations

import argparse
import sys

from . import APP_NAME, __version__


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "--worker":
        from .worker import worker_cli

        return worker_cli(args[1:])
    if args and args[0] == "--worker-loop":
        from .worker import worker_loop_cli

        return worker_loop_cli()
    if args and args[0] == "--cli":
        from .cli import cli_main

        return cli_main(args[1:])
    parser = argparse.ArgumentParser(prog="vosr2-studio", description=APP_NAME)
    parser.add_argument("--data-dir", help="自定义用户数据目录（便携模式）")
    parser.add_argument("--page", choices=["workspace", "queue", "models", "history", "settings"], default="workspace")
    parser.add_argument("--version", action="store_true")
    parsed = parser.parse_args(args)
    if parsed.version:
        print(f"超清工坊 {__version__}")
        return 0

    from .single_instance import acquire_single_instance, activate_existing_window

    if not acquire_single_instance():
        # Repeated launches (desktop shortcut, Start menu, pinned taskbar)
        # must surface the window that is already open instead of creating a
        # second one.
        activate_existing_window(APP_NAME)
        return 0

    from .ui.app import run_app

    return run_app(home=parsed.data_dir, initial_page=parsed.page)


if __name__ == "__main__":
    raise SystemExit(main())
