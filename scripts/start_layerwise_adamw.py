"""Start an already verified experiment-seven directory in a detached session."""
import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--data-dir", type=Path)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    if not (run / "verification.json").is_file():
        parser.error("run experiment preparation first (--prepare)")
    log = run / "experiment.log"
    verification = json.loads((run / "verification.json").read_text())
    if verification.get("data", {}).get("path"):
        data_dir = args.data_dir or Path(verification["data"]["path"]).parent
    else:
        parser.error("verification data path is missing")
    command = [sys.executable, "-u", "-m", "experiments.layerwise_adamw", "--run-dir", str(run),
               "--device", args.device, "--data-dir", str(data_dir), "--resume", "--quiet-console"]
    print(f"Experiment log: {log}", flush=True)
    root = Path(__file__).resolve().parents[1]
    with (run / "launcher.log").open("ab") as output:
        process = subprocess.Popen(command, cwd=root, stdin=subprocess.DEVNULL, stdout=output,
                                   stderr=subprocess.STDOUT, start_new_session=True)
    if sys.platform == "darwin":
        subprocess.Popen(["/usr/bin/caffeinate", "-i", "-w", str(process.pid)], stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    record = {"pid": process.pid, "command": command, "device": args.device, "log": str(log), "output": str(run)}
    pid_tmp = run / ".worker.json.tmp"
    pid_tmp.write_text(json.dumps(record, indent=2) + "\n")
    pid_tmp.replace(run / "worker.json")
    print(json.dumps(record, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
