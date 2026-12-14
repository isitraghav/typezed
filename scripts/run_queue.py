"""Training queue for the paper's KVC runs: train, validate, summarise, and recover from failures on its own.

    python scripts/run_queue.py            # run (or continue) the queue; safe to start again at any time
    python scripts/run_queue.py --status   # print the summary table

Per job: train (scripts/train.py), then score on the validation users (scripts/fewshot_val.py), then write a
DONE marker and a row of runs/queue/summary.md. A finished job is skipped, so a restart continues where it
stopped. Recovery:
* the training process exits with an error -> restart, resuming from runs/<run>/last.pt when it exists
  (checkpoints hold no optimiser state: AdamW restarts; each resume is logged);
* no new line in runs/<run>/log.jsonl for STALL_MIN minutes (hung process) -> kill it and resume;
* the computer restarts -> the scheduled task "typezed-queue" (at log-on) starts this script again;
* a job that fails MAX_TRIES times is marked FAILED and skipped, and the queue moves on.
One instance at a time (runs/queue/lock.json holds the PID). Log: runs/queue/queue.log.
"""

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
QDIR = ROOT / "runs" / "queue"
STALL_MIN, MAX_TRIES = 15, 4

# Every training run behind the paper's tables, in run order: (config, what it tests, options).
# options {"id": True}: also run the 1:N identification test against the 40k held-out training people.
ID = {"id": True}
JOBS = [
    # ablations (paper/ours/ABLATIONS.md): 12k steps from scratch, each vs abl_d_ref / abl_m_ref
    ("configs/ablation_kvc/d_ref.yaml", "desktop reference: SupCon, 32 x 8 single sentences", {}),
    ("configs/ablation_kvc/d_old_recipe.yaml", "desktop old recipe (AP, 1-3 sentences, 85 x 3)", {}),
    ("configs/ablation_kvc/d_supcon_oldsamp.yaml", "desktop SupCon loss, old sampling", {}),
    ("configs/ablation_kvc/d_ap_newsamp.yaml", "desktop AP loss, new sampling", {}),
    ("configs/ablation_kvc/d_nocurr.yaml", "desktop no hard-negative curriculum", {}),
    ("configs/ablation_kvc/d_typenet.yaml", "desktop TypeNet LSTM backbone", {}),
    ("configs/ablation_kvc/d_noconv.yaml", "desktop no convolution module", {}),
    ("configs/ablation_kvc/d_statspool.yaml", "desktop mean+std pooling", {}),
    ("configs/ablation_kvc/d_noresid.yaml", "desktop no population-relative features", {}),
    ("configs/ablation_kvc/d_trope.yaml", "desktop time-aware RoPE (2 of 4 heads)", {}),
    ("configs/ablation_kvc/d_mfa.yaml", "desktop MFA pooling (all 6 blocks)", {}),
    ("configs/ablation_kvc/d_rel.yaml", "desktop session-relative timing inputs", {}),
    ("configs/ablation_kvc/m_ref.yaml", "mobile reference: SupCon", {}),
    ("configs/ablation_kvc/m_old_recipe.yaml", "mobile old recipe", {}),
    ("configs/ablation_kvc/m_dinit.yaml", "mobile reference started from the desktop model", {}),
    # per-person loss for identification (paper/ours/ID_SCALING.md): 6k-step fine-tunes of the desktop SupCon model
    ("configs/ft_id/A_supcon.yaml", "desktop ft: SupCon only (control)", ID),
    ("configs/ft_id/B_supcon_aam.yaml", "desktop ft: SupCon + per-person AAM loss", ID),
]
GROUPS = {"paper": JOBS}

def now():
    return dt.datetime.now().strftime("%Y-%m-%d %I:%M:%S %p")


def log(msg):
    QDIR.mkdir(parents=True, exist_ok=True)
    line = f"{now()}  {msg}"
    print(line, flush=True)
    with open(QDIR / "queue.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run_name(cfg):
    sys.path.insert(0, str(ROOT))
    from keyembed.config import load_config
    return load_config(ROOT / cfg)["name"]


def pid_alive(pid):
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
    return str(pid) in out


def kill_tree(pid):
    subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)


def take_lock():
    lock = QDIR / "lock.json"
    if lock.exists():
        try:
            pid = json.loads(lock.read_text())["pid"]
            if pid != os.getpid() and pid_alive(pid):
                print(f"queue already running (PID {pid})")
                return False
        except Exception:
            pass
    QDIR.mkdir(parents=True, exist_ok=True)
    lock.write_text(json.dumps({"pid": os.getpid(), "started": now()}))
    return True


def watch(cmd, logfile, progress_file):
    """Run cmd; kill it if progress_file (or logfile) has not changed for STALL_MIN minutes. Returns exit code."""
    with open(logfile, "a", encoding="utf-8") as out:
        out.write(f"\n===== {now()}: {' '.join(cmd)}\n")
        out.flush()
        p = subprocess.Popen(cmd, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT)
        last = time.time()
        while p.poll() is None:
            time.sleep(30)
            m = max((f.stat().st_mtime for f in (progress_file, Path(logfile)) if f.exists()), default=0)
            last = max(last, m)
            if time.time() - last > STALL_MIN * 60:
                log(f"  no progress for {STALL_MIN} min: killing PID {p.pid}")
                kill_tree(p.pid)
                p.wait()
                return -9
        return p.returncode


def summary_row(name, what):
    f = ROOT / "runs" / name / "kvc_val.json"
    if not f.exists():
        return None
    n = json.loads(f.read_text(encoding="utf-8"))["norms"]
    pct = lambda x: f"{100 * x:.3f}"
    return (f"| {name} | {what} | {pct(n['none']['1']['global_eer'])} | {pct(n['qcal']['1']['global_eer'])} | "
            f"{pct(n['qcal']['1']['per_subject_eer'])} | {pct(n['qcal']['5']['per_subject_eer'])} |")


def write_summary(jobs=None):
    rows = ["# Training queue: validation results (2,000 held-out dev users)", "",
            "G = 1 global EER %, raw cosine and calibrated (qcal, cross-fitted); per-person EER % at G = 1 and 5.",
            "Ablations: 12k steps, one run each; compare each arm with its reference (abl_d_ref / abl_m_ref).", "",
            "| run | tests | G1 global raw | G1 global qcal | G1 per-person qcal | G5 per-person qcal |",
            "|---|---|---|---|---|---|"]
    status = []
    for cfg, what, *_ in (jobs or JOBS):
        name = run_name(cfg)
        d = ROOT / "runs" / name
        r = summary_row(name, what) if (d / "DONE").exists() else None
        if r:
            rows.append(r)
        state = "done" if (d / "DONE").exists() else "FAILED" if (d / "FAILED").exists() else \
            "running/partial" if (d / "log.jsonl").exists() else "waiting"
        status.append(f"| {name} | {state} |")
    rows += ["", "## Status", "", "| run | state |", "|---|---|"] + status
    (QDIR / "summary.md").write_text("\n".join(rows) + "\n", encoding="utf-8")


def run_job(cfg, what, opts=None, jobs=None):
    opts = opts or {}
    name = run_name(cfg)
    d = ROOT / "runs" / name
    if (d / "DONE").exists() or (d / "FAILED").exists():
        return
    logfile = QDIR / f"{name}.log"
    for attempt in range(1, MAX_TRIES + 1):
        if (d / "results.json").exists():
            break
        # 8 workers exhausted the Windows commit limit (error 1455); 2 train as fast as 4 here, with less RAM
        cmd = [PY, "scripts/train.py", "--config", cfg, "--set", "data.num_workers=2"]
        if (d / "last.pt").exists():
            cmd += ["--set", f"resume_from=runs/{name}/last.pt"]
            log(f"{name}: resuming from last.pt (attempt {attempt})")
        else:
            log(f"{name}: training ({what}), attempt {attempt}")
        rc = watch(cmd, logfile, d / "log.jsonl")
        if rc == 0 and (d / "results.json").exists():
            log(f"{name}: training finished")
            break
        log(f"{name}: training stopped with code {rc}")
        time.sleep(60)
    else:
        log(f"{name}: FAILED after {MAX_TRIES} attempts; moving on")
        d.mkdir(parents=True, exist_ok=True)
        (d / "FAILED").write_text(now())
        return
    for attempt in range(1, 3):
        rc = watch([PY, "scripts/fewshot_val.py", "--runs", f"runs/{name}", "--force"], logfile, d / "kvc_val.json")
        if rc == 0 and (d / "kvc_val.json").exists():
            break
        log(f"{name}: validation stopped with code {rc} (attempt {attempt})")
    if not (d / "kvc_val.json").exists():
        log(f"{name}: FAILED in validation; moving on")
        (d / "FAILED").write_text(now())
        return
    if opts.get("id") and not (d / "id_heldout.json").exists():
        rc = watch([PY, "-u", "scripts/id_scaling.py", "--run", f"runs/{name}", "--decoys", "heldout_train",
                    "--exclude-train", "40000",
                    "--out", f"runs/{name}/id_heldout.json"], logfile, d / "id_heldout.json")
        if rc != 0:
            log(f"{name}: id test stopped with code {rc} (kept going)")
    (d / "DONE").write_text(now())
    log(f"{name}: done. {summary_row(name, what)}")
    write_summary(jobs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--group", default="paper", choices=sorted(GROUPS))
    a = ap.parse_args()
    jobs = GROUPS[a.group]
    if a.status:
        write_summary(jobs)
        print((QDIR / "summary.md").read_text(encoding="utf-8"))
        return
    if not take_lock():
        return
    log(f"queue started (PID {os.getpid()})")
    try:
        for cfg, what, *opts in jobs:
            run_job(cfg, what, opts[0] if opts else None, jobs)
        write_summary(jobs)
        log("queue finished")
        startup = Path(os.environ.get("APPDATA", "")) / "Microsoft/Windows/Start Menu/Programs/Startup/typezed-queue.cmd"
        startup.unlink(missing_ok=True)   # nothing left to restart after a reboot
    finally:
        (QDIR / "lock.json").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
