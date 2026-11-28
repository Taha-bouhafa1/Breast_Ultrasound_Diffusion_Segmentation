from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--config", default="configs/conditional_ddpm.yaml")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--log", default=None)
    parser.add_argument("--pid-file", default=None)
    parser.add_argument("--resume-latest", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    project_root = Path(args.project_root).resolve()
    log_path = (
        Path(args.log).resolve()
        if args.log
        else project_root / "results" / "ddpm" / "training.log"
    )
    pid_path = (
        Path(args.pid_file).resolve()
        if args.pid_file
        else project_root / "results" / "ddpm" / "training.pid"
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    pid_path.parent.mkdir(parents=True, exist_ok=True)

    command = [
        sys.executable,
        str(project_root / "training" / "train_conditional_ddpm.py"),
        "--project-root",
        str(project_root),
        "--config",
        args.config,
    ]
    if args.data_root:
        command.extend(["--data-root", str(Path(args.data_root).resolve())])
    if args.resume_latest:
        command.append("--resume-latest")
    if args.smoke_test:
        command.append("--smoke-test")

    log_handle = log_path.open("a", buffering=1)
    process = subprocess.Popen(
        command,
        cwd=project_root,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    log_handle.close()
    pid_path.write_text(str(process.pid))
    print(f"detached_pid={process.pid}", flush=True)
    print(f"log={log_path}", flush=True)
    print(f"pid_file={pid_path}", flush=True)


if __name__ == "__main__":
    main()
