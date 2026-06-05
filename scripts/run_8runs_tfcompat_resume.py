
import os
import re
import sys
import time
import argparse
import subprocess
from pathlib import Path
from datetime import datetime

import pandas as pd


RUNS_PRIORITY = [
    {"model": "selfgnn", "freq_mode": "none", "gnn_layer": 2},
    {"model": "selfgnn", "freq_mode": "none", "gnn_layer": 3},
    {"model": "selfgnn_fft_dwt", "freq_mode": "fft_dwt", "gnn_layer": 2},
    {"model": "selfgnn_fft_dwt", "freq_mode": "fft_dwt", "gnn_layer": 3},
]

RUNS_REMAINING = [
    {"model": "selfgnn_fft", "freq_mode": "fft", "gnn_layer": 2},
    {"model": "selfgnn_fft", "freq_mode": "fft", "gnn_layer": 3},
    {"model": "selfgnn_dwt", "freq_mode": "dwt", "gnn_layer": 2},
    {"model": "selfgnn_dwt", "freq_mode": "dwt", "gnn_layer": 3},
]


def append_csv(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([row])
    if path.exists():
        df.to_csv(path, mode="a", header=False, index=False)
    else:
        df.to_csv(path, mode="w", header=True, index=False)


def parse_metrics_from_log(text):
    result = {}
    best_epoch = None

    pattern = re.compile(r"Epoch\s+(\d+)/\d+,\s+max:\s+(.+)")
    matches = pattern.findall(text)

    if matches:
        best_epoch, metric_str = matches[-1]
        best_epoch = int(best_epoch)
        pairs = re.findall(r"([A-Za-z0-9]+)\s*=\s*([0-9.]+)", metric_str)
        for key, value in pairs:
            result[key] = float(value)

    if not result:
        pattern_test = re.compile(r"Epoch\s+(\d+)/\d+,\s+Test:\s+(.+)")
        matches = pattern_test.findall(text)
        if matches:
            best_epoch, metric_str = matches[-1]
            best_epoch = int(best_epoch)
            pairs = re.findall(r"([A-Za-z0-9]+)\s*=\s*([0-9.]+)", metric_str)
            for key, value in pairs:
                result[key] = float(value)

    return best_epoch, result


def is_completed(result_path, run_name):
    result_path = Path(result_path)
    if not result_path.exists():
        return False

    try:
        df = pd.read_csv(result_path)
    except Exception:
        return False

    if df.empty or "run_name" not in df.columns:
        return False

    sub = df[df["run_name"] == run_name]
    if sub.empty:
        return False

    if "return_code" in sub.columns:
        return int(sub.iloc[-1]["return_code"]) == 0

    return True


def has_resume_files(repo_dir, run_name):
    repo_dir = Path(repo_dir)
    model_prefix = repo_dir / "Models" / run_name
    history_file = repo_dir / "History" / f"{run_name}.his"

    has_model = (
        Path(str(model_prefix) + ".index").exists()
        and Path(str(model_prefix) + ".meta").exists()
    )
    has_history = history_file.exists()

    return has_model and has_history


def run_one(repo_dir, project_dir, run, epochs, seed, skip_completed=True):
    repo_dir = Path(repo_dir)
    project_dir = Path(project_dir)

    log_dir = project_dir / "tf_logs"
    result_dir = project_dir / "tf_results"
    log_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    run_name = f"yelp_{run['model']}_{run['gnn_layer']}hop_seed{seed}"
    log_path = log_dir / f"{run_name}.log"
    result_path = result_dir / "main_8runs_tfcompat_results.csv"

    if skip_completed and is_completed(result_path, run_name):
        print(f"[SKIP] Already completed: {run_name}")
        return None

    cmd = [
        sys.executable, "main.py",
        "--data", "yelp",
        "--reg", "1e-2",
        "--temp", "0.1",
        "--ssl_reg", "1e-7",
        "--save_path", run_name,
        "--epoch", str(epochs),
        "--batch", "512",
        "--sslNum", "40",
        "--graphNum", "12",
        "--gnn_layer", str(run["gnn_layer"]),
        "--att_layer", "2",
        "--test", "True",
        "--testSize", "1000",
        "--ssldim", "32",
        "--sampNum", "40",
        "--uid", "-1",
        "--freq_mode", run["freq_mode"],
        "--freq_gamma_init", "0.0",
        "--freq_keep", "0.9",
    ]

    if has_resume_files(repo_dir, run_name):
        cmd.extend(["--load_model", run_name])
        resume_status = "resume_from_checkpoint"
    else:
        resume_status = "start_from_scratch"

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["TF_USE_LEGACY_KERAS"] = "1"
    env["TF_CPP_MIN_LOG_LEVEL"] = "2"
    env["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"

    print("\n" + "=" * 100)
    print("RUN:", run_name)
    print("STATUS:", resume_status)
    print("CMD:", " ".join(cmd))
    print("=" * 100)

    start = time.time()

    with open(log_path, "a") as log_f:
        log_f.write("\n\n" + "=" * 100 + "\n")
        log_f.write(f"RESUME RUN START: {datetime.now().isoformat(timespec='seconds')}\n")
        log_f.write(f"STATUS: {resume_status}\n")
        log_f.write("CMD: " + " ".join(cmd) + "\n")
        log_f.write("=" * 100 + "\n")

        proc = subprocess.Popen(
            cmd,
            cwd=str(repo_dir),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env
        )

        full_text = []
        for line in proc.stdout:
            print(line, end="")
            log_f.write(line)
            log_f.flush()
            full_text.append(line)

        ret = proc.wait()

    elapsed = time.time() - start
    text = "".join(full_text)

    best_epoch, metrics = parse_metrics_from_log(text)

    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "run_name": run_name,
        "dataset": "Yelp",
        "model": run["model"],
        "freq_mode": run["freq_mode"],
        "hop": run["gnn_layer"],
        "seed": seed,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "return_code": ret,
        "elapsed_sec": elapsed,
        "resume_status": resume_status,
        "log_path": str(log_path),
    }
    row.update(metrics)

    append_csv(result_path, row)

    print("\nFinished:", run_name)
    print("Return code:", ret)
    print("Parsed metrics:", metrics)
    print("Result CSV:", result_path)

    if ret != 0:
        raise RuntimeError(f"Run failed: {run_name}. Check log: {log_path}")

    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_dir", type=str, required=True)
    parser.add_argument("--run_set", type=str, choices=["priority", "remaining", "all"], default="priority")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--skip_completed", type=int, default=1)
    args = parser.parse_args()

    repo_dir = Path(__file__).resolve().parent

    if args.run_set == "priority":
        runs = RUNS_PRIORITY
    elif args.run_set == "remaining":
        runs = RUNS_REMAINING
    else:
        runs = RUNS_PRIORITY + RUNS_REMAINING

    print("Run set:", args.run_set)
    for r in runs:
        print(r)

    for r in runs:
        run_one(
            repo_dir=repo_dir,
            project_dir=args.project_dir,
            run=r,
            epochs=args.epochs,
            seed=args.seed,
            skip_completed=bool(args.skip_completed)
        )


if __name__ == "__main__":
    main()
