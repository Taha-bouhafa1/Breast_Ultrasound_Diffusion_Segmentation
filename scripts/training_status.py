from __future__ import annotations

import argparse
import os
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--pid-file", default=None)
    parser.add_argument("--log", default=None)
    parser.add_argument("--lines", type=int, default=30)
    return parser.parse_args()


def process_alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def main():
    args = parse_args()
    project_root = Path(args.project_root).resolve()
    pid_path = (
        Path(args.pid_file).resolve()
        if args.pid_file
        else project_root / "results" / "ddpm" / "training.pid"
    )
    log_path = (
        Path(args.log).resolve()
        if args.log
        else project_root / "results" / "ddpm" / "training.log"
    )
    heartbeat_path = project_root / "results" / "ddpm" / "heartbeat.txt"

    if not pid_path.exists():
        print(f"no_pid_file={pid_path}", flush=True)
        return
    pid = int(pid_path.read_text().strip())
    print(f"pid={pid} running={process_alive(pid)}", flush=True)
    if heartbeat_path.exists():
        print("heartbeat=" + heartbeat_path.read_text().strip(), flush=True)
    if log_path.exists():
        lines = log_path.read_text().splitlines()
        for line in lines[-max(1, int(args.lines)) :]:
            print(line, flush=True)


if __name__ == "__main__":
    main()
