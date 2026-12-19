"""LocalCode launcher: `localcode [project]` starts the agent runtime."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="localcode",
        description="LocalCode: an AI coding assistant that runs on your Mac",
        epilog="Other commands: localcode doctor diagnoses installation (--report saves a support report to send us); localcode api shows connection details; localcode run TASK --dir FOLDER runs one task with the agent and prints the answer; localcode mcp serve lets other agents call LocalCode over MCP; localcode bench measures model speed; localcode serve serves this Mac to your phone or another computer (--install keeps it running); localcode remote pairs and manages those devices. Use localcode monitor to watch a log.",
    )
    parser.add_argument("--version", action="store_true", help="Print the version and exit")
    # Decisions mode is hidden for now (not in help or the menus); the option still works for existing scripts.
    parser.add_argument("--mode", choices=["chat", "decisions"], default="chat", help=argparse.SUPPRESS)
    parser.add_argument("--trust-project", action="store_true", help="Allow this project's configuration, plugins and MCP startup commands to load")
    parser.add_argument("--context", choices=["minimal", "full"], default=os.environ.get("LOCALCODE_CONTEXT", "minimal"),
                        help="Minimal context by default; full includes project instructions, skills and complete tool history")
    parser.add_argument("--model", help="Model alias to load (otherwise the picker asks)")
    parser.add_argument("--resume", dest="resume", metavar="SESSION_ID", nargs="?", const="last",
                        help="Resume the latest chat or a specific session ID in its saved folder")
    parser.add_argument("project", nargs="?", default=None,
                        help="Project directory (defaults to the current directory)")
    return parser


def _unsupported_platform_message() -> str:
    import platform
    from .diagnostics import platform_problem
    detail = platform_problem() or ""
    return (
        f"localcode: this release runs on Apple silicon Macs (macOS 13 or newer); "
        f"this machine reports {platform.system()} {platform.machine()}.\n"
        f"{detail}\n"
        "Earlier releases installed on other platforms but bundled an Apple silicon "
        "model server, so they did not work there either."
    )


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "monitor":
        from .monitor import main as monitor_main
        sys.exit(monitor_main(argv[1:]))
    if argv[:1] == ["doctor"] and argv[1:] in (["--help"], ["-h"]):
        print("usage: localcode doctor [--report]\n\nlocalcode doctor shows how this Mac and install are set up.\n"
              "--report saves a support report you can send us.")
        sys.exit(0)
    if argv == ["doctor"]:
        from .diagnostics import main as doctor_main
        sys.exit(doctor_main())
    if argv == ["doctor", "--report"]:
        from .support_report import main as report_main
        sys.exit(report_main())
    if argv and argv[0] == "decide":
        from .decision import main as decide_main
        sys.exit(decide_main(argv[1:]))
    if argv and argv[0] == "api":
        from .ui.api import main as api_main
        sys.exit(api_main(argv[1:]))
    if argv and argv[0] == "bench":
        from .bench import main as bench_main
        sys.exit(bench_main(argv[1:]))
    if argv and argv[0] == "run":
        from .ui.headless import run_main
        sys.exit(run_main(argv[1:]))
    if argv[:2] == ["mcp", "serve"]:
        from .ui.headless import mcp_serve
        sys.exit(mcp_serve())
    if argv and argv[0] == "mcp":
        from .ui.launch import mcp_main
        sys.exit(mcp_main(argv[1:]))
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    # macOS malloc-warning silencer: these variables make every subprocess
    # print "can't turn off malloc stack logging" into stderr.
    for var in ("MallocStackLogging", "MallocStackLoggingNoCompact", "MallocNanoZone"):
        os.environ.pop(var, None)
    if argv and argv[0] == "remote":
        from .ui.remote import main as remote_main
        sys.exit(remote_main(argv[1:]))
    if argv and argv[0] == "serve":
        from .ui import platform_supported
        if not platform_supported():
            print(_unsupported_platform_message(), file=sys.stderr)
            sys.exit(1)
        from .ui.serve import main as serve_main
        sys.exit(serve_main(argv[1:]))

    args = build_parser().parse_args(argv)
    # For the UI only (plugin modes.ts opens decisions mode from it). config.load_config does not read
    # it, so "chat" never becomes runtime.mode or reaches config.toml.
    os.environ["LOCALCODE_MODE"] = args.mode
    os.environ["LOCALCODE_CONTEXT"] = args.context

    if args.version:
        from . import __version__
        print(__version__)
        return

    project = args.project
    if args.model:
        # A relative model file is relative to where the user typed it, not the project.
        typed = Path(args.model).expanduser()
        if typed.is_file():
            args.model = str(typed.resolve())
    if project:
        project_dir = Path(project).expanduser().resolve()
        if not project_dir.is_dir():
            print(f"localcode: directory not found: {project}", file=sys.stderr)
            sys.exit(1)
        os.chdir(project_dir)
        project = str(project_dir)   # already inside it: a relative path would resolve twice

    from .ui import platform_supported, ui_binary_path
    if not platform_supported():
        print(_unsupported_platform_message(), file=sys.stderr)
        sys.exit(1)
    if ui_binary_path() is None:
        print("localcode: the UI binary is missing from this install. "
              "Reinstall with `uv tool install --reinstall localcode`.", file=sys.stderr)
        sys.exit(1)
    from .ui.launch import main as ui_main
    sys.exit(ui_main(args.model, project=project, resume=args.resume, trust_project=args.trust_project))


if __name__ == "__main__":
    main()
