"""Measure one Linux child using wait4; not an aggregate serving-memory metric."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not sys.platform.startswith("linux") or not hasattr(os, "wait4") or not command:
        parser.error("Linux wait4 and a child command are required")
    if args.output.exists() or args.output.with_suffix(args.output.suffix + ".tmp").exists():
        parser.error("A fresh measurement output is required")
    started = time.monotonic()
    pid = os.fork()
    if pid == 0:
        try:
            os.execvpe(command[0], command, os.environ)
        except BaseException as error:
            os.write(2, ("Measured child could not start: " + str(error) + "\n").encode())
            os._exit(127)
    while True:
        try:
            _, status, usage = os.wait4(pid, 0)
            break
        except InterruptedError:
            continue
    returncode = os.waitstatus_to_exitcode(status)
    data = dict(source="linux_wait4_ru_maxrss_kib", child_returncode=returncode,
                max_process_rss_kib=int(usage.ru_maxrss),
                measured_wall_seconds=time.monotonic() - started,
                child_user_cpu_seconds=usage.ru_utime, child_system_cpu_seconds=usage.ru_stime,
                recorded_utc=datetime.now(timezone.utc).isoformat(),
                scope="Kernel child maximum RSS, not simultaneous total process-tree memory or GPU memory")
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")
    temporary.replace(args.output)
    return returncode if returncode >= 0 else 128 - returncode


if __name__ == "__main__":
    sys.exit(main())
