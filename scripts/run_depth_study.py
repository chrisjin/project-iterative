"""Run and resume the full-corpus depth study on Apple Silicon."""
from __future__ import annotations

import argparse
import fcntl
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "runs/full-corpus-30-blocks"
DEPTHS = (30, 60, 120, 240)


def log(message: str) -> None:
    print(f"{datetime.now():%Y-%m-%d %H:%M:%S} {message}", flush=True)


def run_study(destination: Path, device: str) -> None:
    with (destination / ".study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous = BASE / "model.pt"
        for depth in DEPTHS:
            directory = destination / f"L{depth}"
            if depth != 30:
                model = directory / "model.pt"
                checkpoint = directory / "checkpoint.pt"
                if not model.is_file():
                    resume = checkpoint if checkpoint.is_file() else previous
                    log(f"L={depth}: training from {resume}; log {directory / 'train.log'}")
                    with (directory / "train.log").open("ab", buffering=0) as stream:
                        subprocess.run(
                            [sys.executable, "-u", "-m", "residual_transformer.train",
                             "--resume", str(resume), "--run-dir", str(directory),
                             "--num-transformer-blocks", str(depth), "--device", device],
                            cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                            check=True,
                        )
                previous = model
                log(f"L={depth}: model saved at {model}")

            result = directory / "fits.json"
            if not result.is_file():
                command = [sys.executable, "-u", "-m", "residual_transformer.depth_study", str(previous),
                           "--output-dir", str(directory), "--device", device]
                if depth == 30:
                    command += ["--alignment", str(BASE / "residual_alignment.csv")]
                log(f"L={depth}: evaluating frozen model; log {directory / 'analysis.log'}")
                with (directory / "analysis.log").open("ab", buffering=0) as stream:
                    analysis = subprocess.run(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                                              stdout=stream, stderr=subprocess.STDOUT)
                if analysis.returncode:
                    log(f"L={depth}: evaluation failed with code {analysis.returncode}; continuing training")
                    continue
            report = json.loads(result.read_text())
            start = report["primary_start"]
            exponents = " ".join(f"{f['split']}/{f['module']}={f['p']}" for f in report["alignment_fits"]
                                 if f["start"] == start)
            log(f"L={depth}: p on blocks {start}–{depth}: {exponents}; report {result}")
        log("Depth study training complete")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--background", action="store_true")
    args = parser.parse_args()
    directory = args.destination.resolve()
    for depth in DEPTHS:
        child = directory / f"L{depth}"
        child.mkdir(parents=True, exist_ok=True)
        (child / "train.log").touch()
    if args.background:
        logfile = directory / "study.log"
        print(logfile, flush=True)
        for depth in DEPTHS[1:]:
            print(directory / f"L{depth}" / "train.log", flush=True)
        with logfile.open("ab", buffering=0) as stream:
            job = subprocess.Popen([sys.executable, "-u", __file__, str(directory), "--device", args.device],
                                   cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stream,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        print(f"Background worker PID {job.pid}")
    else:
        run_study(directory, args.device)


if __name__ == "__main__":
    main()
