"""Launch the independent convergence experiment without a terminal dependency."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("options", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if any(option == "--output-dir" or option.startswith("--output-dir=") for option in args.options):
        parser.error("pass the output directory as the first argument")
    directory = args.output_dir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    command = [sys.executable, "-u", "-m", "experiments.local_solver_convergence",
               "--output-dir", str(directory), *args.options]
    environment = os.environ.copy()
    environment.setdefault("MPLCONFIGDIR", str(directory / ".matplotlib"))
    with (directory / "launcher.log").open("ab", buffering=0) as stream:
        process = subprocess.Popen(command, cwd=root, env=environment, stdin=subprocess.DEVNULL,
                                   stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    (directory / "job.json").write_text(json.dumps({"pid": process.pid, "command": command}, indent=2) + "\n")
    print(f"PID {process.pid}\nLog {directory / 'experiment.log'}\nResults {directory / 'summary.md'}")


if __name__ == "__main__":
    main()
