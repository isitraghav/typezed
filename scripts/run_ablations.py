"""Run the ablation and seed queue unattended, one job at a time.

Every ablation arm is configs/ablation.yaml (main model, 12k-step schedule) with one
design choice switched off. The reference arm is trained with three seeds so the table
can say which differences exceed seed noise. Two more seeds of the full 24k-step main
model give error bars for the headline numbers (seed 0 is runs/aalto_conformer_24k).

After each training run, the model is also scored zero-shot on the seven public
datasets (cross-session, 1 and 3 windows of 50 keys), because some choices
(augmentation, residual timings) target other devices and datasets more than Aalto.

The queue is restartable: a job whose output already exists is skipped. A job that
crashes (CUDA or RAM out of memory included), or prints nothing for --stall-min minutes
(a hung DataLoader), is killed with its whole process tree, its run folder is renamed
*_failed<N>, and it is retried; attempts are counted across restarts
(tmp/ablations/attempts.json, at most --max-attempts per job). Only one runner can run
at a time (lock file); a new runner first kills jobs orphaned by a runner that died.
`--install-task` registers a Windows scheduled task that starts the runner every 5
minutes and at logon (a no-op while one is running), so the queue comes back if it is
killed; the task removes itself when the queue is finished. Jobs run at high priority,
and the PC is kept awake while the queue runs.

    python scripts/run_ablations.py                 # everything, in order
    python scripts/run_ablations.py --dry-run       # list the jobs and what is done
    python scripts/run_ablations.py --only abl_ref,abl_no_augment
    python scripts/run_ablations.py --install-task  # self-restarting (Windows)
"""

import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = str(Path(sys.executable).with_name("python.exe"))   # not pythonw: torch.compile workers hang without a console
TASK = "keyembed_ablations"
LOG_DIR = ROOT / "tmp" / "ablations"
NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
STORES = ["banerjee_review", "banerjee_gay", "banerjee_gun", "keyrecs", "neuroqwerty", "cmu_laser", "lsia"]

# name -> overrides on configs/ablation.yaml
ARMS = {
    "abl_ref": [],
    "abl_no_residuals": ["model.use_residuals=false"],             # population-prior residual timings
    "abl_no_curriculum": ["curriculum.hard_frac=0"],                # nearest-neighbour hard-negative batches
    "abl_no_augment": ["data.augment.enabled=false"],               # tempo / jitter / quantisation / drops
    "abl_one_sentence": ["data.sentences_per_sample=[1,1]"],        # samples of 1 sentence instead of 1-3
    "abl_set_margin": ["loss.type=set_margin", "loss.margin=1.0",   # Type2Branch's loss on our backbone
                       "loss.beta=0.05", "loss.margin_warmup_steps=0"],
    "abl_typenet_backbone": ["model.type=typenet", "model.hidden=128",  # TypeNet LSTM with our recipe
                             "model.dropout=0.5", "optim.compile=false"],
    "abl_small": ["model.d_model=128", "model.n_layers=4"],          # 1.16M parameters instead of 3.61M
    "abl_ref_s1": ["seed=1"],
    "abl_ref_s2": ["seed=2"],
}
FULL_SEEDS = {   # main model, full schedule
    "aalto_conformer_24k_s1": ["seed=1"],
    # seed 2 dropped: the 12k reference seeds showed ~2% seed noise, so a third full run adds little
}


SEED0_FULL = "aalto_conformer_24k"   # already trained; only its zero-shot scores are added


def jobs():
    out = []
    for name, sets in [*ARMS.items(), (SEED0_FULL, None), *FULL_SEEDS.items()]:
        if sets is not None:
            cfg = "configs/ablation.yaml" if name in ARMS else "configs/aalto_conformer.yaml"
            extra = [] if name in ARMS else ["optim.total_steps=24000", "curriculum.embed_workers=2"]
            cmd = [PY, "scripts/train.py", "--config", cfg, "--set", f"name={name}"]
            for s in [*sets, *extra]:
                cmd += ["--set", s]
            out.append({"name": name, "kind": "train", "run": f"runs/{name}", "cmd": cmd,
                        "creates": f"runs/{name}/results.json"})
        xd = [PY, "scripts/cross_dataset.py", "--run", f"runs/{name}", "--protocol", "cross_session",
              "--enroll", "1,3", "--probe", "1,3", "--out", f"runs/{name}/cross_dataset_ablation.json"]
        for s in STORES:
            xd += ["--store", f"data/processed/{s}"]
        out.append({"name": name, "kind": "zero-shot", "run": f"runs/{name}", "cmd": xd,
                    "creates": f"runs/{name}/cross_dataset_ablation.json"})
    return out


def keep_awake(on: bool):
    if os.name == "nt":   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | (0x00000001 if on else 0))


def kill_tree(pid: int):
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)], capture_output=True)
    else:
        os.killpg(os.getpgid(pid), 9)


def set_aside(run_dir: Path):
    """Rename an unfinished run folder to <name>_failed<N> (kept as evidence)."""
    if not run_dir.exists():
        return
    n = 1
    while run_dir.with_name(f"{run_dir.name}_failed{n}").exists():
        n += 1
    run_dir.rename(run_dir.with_name(f"{run_dir.name}_failed{n}"))


def lock_single_instance():
    """Hold an exclusive lock on runner.lock for the life of this process (the OS releases
    it if the process dies). Returns None if another runner holds it."""
    f = open(LOG_DIR / "runner.lock", "a+")
    try:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        return None
    return f


def orphans():
    """PIDs of queue jobs (training / zero-shot of our run names) left alive by a dead runner."""
    if os.name != "nt":
        return []
    ps = ("Get-CimInstance Win32_Process -Filter \"name like 'python%'\" | "
          "ForEach-Object { \"$($_.ProcessId)`t$($_.CommandLine)\" }")
    r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True,
                       creationflags=NOWIN)
    names = [*ARMS, SEED0_FULL, *FULL_SEEDS]
    out = []
    for line in r.stdout.splitlines():
        pid, _, cmd = line.partition("\t")
        cmd = cmd.replace("\\", "/") + " "
        if pid.strip().isdigit() and int(pid) != os.getpid() and (
                ("scripts/train.py" in cmd and any(f"name={n} " in cmd for n in names))
                or ("scripts/cross_dataset.py" in cmd and "cross_dataset_ablation.json" in cmd)):
            out.append(int(pid))
    return out


def raise_priority(pid: int):
    """High priority for a job's whole process tree (the venv launcher does not pass a
    priority class on to the real interpreter, so it is set after start)."""
    if os.name != "nt":
        return
    ps = (f"$ids=@({pid}); $all=Get-CimInstance Win32_Process; do {{ $n=$ids.Count; "
          "$ids=@(@($ids) + @($all | Where-Object { $ids -contains $_.ParentProcessId } | "
          "ForEach-Object { $_.ProcessId }) | Select-Object -Unique) } while ($ids.Count -gt $n); "
          "$ids | ForEach-Object { try { (Get-Process -Id $_ -ErrorAction Stop).PriorityClass='High' } catch {} }")
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, creationflags=NOWIN)


def install_task():
    pyw = Path(PY).with_name("pythonw.exe")   # the runner itself needs no window
    ps = f"""
$a = New-ScheduledTaskAction -Execute '{pyw}' -Argument '"{ROOT / 'scripts' / 'run_ablations.py'}"' -WorkingDirectory '{ROOT}'
$t1 = New-ScheduledTaskTrigger -Once -At (Get-Date).AddSeconds(20) -RepetitionInterval (New-TimeSpan -Minutes 5)
$t2 = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
$s = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable `
     -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew -Priority 4
Register-ScheduledTask -TaskName '{TASK}' -Action $a -Trigger $t1,$t2 -Settings $s -Force | Out-Null
"""
    r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True)
    print(r.stdout, r.stderr, f"task {TASK}: {'installed' if r.returncode == 0 else 'FAILED'}")


def remove_task(qlog: Path):
    if os.name == "nt":
        r = subprocess.run(["schtasks", "/Delete", "/TN", TASK, "/F"], capture_output=True, creationflags=NOWIN)
        if r.returncode == 0:
            log(f"scheduled task {TASK} removed", qlog)


def log(msg: str, path: Path):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
    print(line, flush=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run_job(job: dict, log_dir: Path, stall_s: float, qlog: Path) -> str:
    out_path = log_dir / f"{job['name']}.{job['kind']}.log"
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    with open(out_path, "a", encoding="utf-8") as out:
        p = subprocess.Popen(job["cmd"], cwd=ROOT, stdout=out, stderr=subprocess.STDOUT, env=env,
                             creationflags=NOWIN)
        watched = [out_path, ROOT / job["run"] / "log.jsonl"]
        polls = 0
        while p.poll() is None:
            time.sleep(30)
            polls += 1
            if polls == 2 or polls % 10 == 0:   # after start, then every 5 min (refresh workers come later)
                raise_priority(p.pid)
            last = max((w.stat().st_mtime for w in watched if w.exists()), default=0.0)
            if time.time() - last > stall_s:
                log(f"  no output for {stall_s / 60:.0f} min: killing {job['name']} ({job['kind']})", qlog)
                kill_tree(p.pid)
                p.wait()
                return "stalled"
    return "ok" if p.returncode == 0 and (ROOT / job["creates"]).exists() else f"exit {p.returncode}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="comma-separated run names")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--stall-min", type=float, default=30.0)
    ap.add_argument("--max-attempts", type=int, default=4, help="per job, counted across restarts")
    ap.add_argument("--retry-wait", type=float, default=60.0, help="seconds before a retry (lets RAM/VRAM free)")
    ap.add_argument("--install-task", action="store_true")
    a = ap.parse_args()

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    qlog = LOG_DIR / "queue.log"
    if a.install_task:
        install_task()
        return
    todo = [j for j in jobs() if a.only is None or j["name"] in a.only.split(",")]
    att_path = LOG_DIR / "attempts.json"
    attempts = json.loads(att_path.read_text()) if att_path.exists() else {}
    if a.dry_run:
        for j in todo:
            k = f"{j['name']}:{j['kind']}"
            print(f"{'done' if (ROOT / j['creates']).exists() else 'todo'}  {j['name']:<24} {j['kind']:<9} "
                  f"attempts {attempts.get(k, 0)}")
        return

    lock = lock_single_instance()
    if lock is None:
        return   # another runner is active
    left = [j for j in todo if not (ROOT / j["creates"]).exists()
            and attempts.get(f"{j['name']}:{j['kind']}", 0) < a.max_attempts]
    if not left:
        if a.only is None:
            remove_task(qlog)
        return
    dead = orphans()
    for pid in dead:
        log(f"killing a job orphaned by a previous runner: pid {pid}", qlog)
        kill_tree(pid)
    if dead:
        time.sleep(a.retry_wait)

    keep_awake(True)
    status = {}
    try:
        log(f"queue start (pid {os.getpid()}): {len(left)} of {len(todo)} jobs left", qlog)
        for j in todo:
            key = f"{j['name']}:{j['kind']}"
            if (ROOT / j["creates"]).exists():
                status[key] = "done before"
                continue
            if j["kind"] == "zero-shot" and not (ROOT / j["run"] / "best.pt").exists():
                status[key] = "skipped (no checkpoint)"
                log(f"skip {key}: no checkpoint", qlog)
                continue
            res = "not run"
            while attempts.get(key, 0) < a.max_attempts:
                attempts[key] = attempts.get(key, 0) + 1
                att_path.write_text(json.dumps(attempts, indent=1))
                if j["kind"] == "train":
                    set_aside(ROOT / j["run"])   # leftover of an interrupted run: start clean
                log(f"start {key} (attempt {attempts[key]} of {a.max_attempts})", qlog)
                t0 = time.time()
                res = run_job(j, LOG_DIR, a.stall_min * 60, qlog)
                log(f"end   {key}: {res} after {(time.time() - t0) / 60:.1f} min", qlog)
                if res == "ok":
                    break
                if j["kind"] == "train":
                    set_aside(ROOT / j["run"])
                time.sleep(a.retry_wait)
            if res != "ok" and not (ROOT / j["creates"]).exists():
                log(f"give up {key} after {attempts.get(key, 0)} attempts", qlog)
            status[key] = res
            (LOG_DIR / "status.json").write_text(json.dumps(status, indent=1), encoding="utf-8")
        log("queue finished", qlog)
        if a.only is None:
            remove_task(qlog)
    finally:
        (LOG_DIR / "status.json").write_text(json.dumps(status, indent=1), encoding="utf-8")
        keep_awake(False)

if __name__ == "__main__":
    main()
