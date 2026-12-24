"""Launch a trainer with a file-backed log and no terminal dependency."""

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("options", nargs=argparse.REMAINDER, help="extra arguments for the training CLI")
    args = parser.parse_args()
    if any(option == "--run-dir" or option.startswith("--run-dir=") for option in args.options):
        parser.error("pass the run directory as the first argument")
    directory = args.run_dir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    logfile = directory / "train.log"
    with logfile.open("ab", buffering=0) as stream:
        process = subprocess.Popen(
            [sys.executable, "-u", "-m", "residual_transformer.train",
             "--run-dir", str(directory), *args.options],
            cwd=root, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    print(f"PID {process.pid}\nLog {logfile}\nFinal model {directory / 'model.pt'}")


if __name__ == "__main__":
    main()
