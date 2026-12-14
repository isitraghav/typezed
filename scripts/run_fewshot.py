"""Few-shot (low-G) enrolment experiments: an unattended, restartable job queue.

Goal: lower global EER at G = 1-2 enrolment sentences in the KVC protocol without
losing ground at G >= 5. Every setting is configs/ablation.yaml (12k steps) plus ONE
change, trained with two seeds and compared with the baseline seeds (abl_ref, abl_ref_s1,
abl_ref_s2: the same config and code, trained earlier by scripts/run_ablations.py).

Selection uses validation users only: every run is scored by scripts/fewshot_val.py
(KVC rules, G = 1, 2, 5, 7, 10, on the 2,000 validation users), and training's own
end-of-run test evaluation is switched off (eval.test=[]), so no setting ever sees the
15k test users. Only the final recipe goes to scripts/kvc_compare.py.

    python scripts/run_fewshot.py --dry-run          # jobs and what is done
    python scripts/run_fewshot.py                    # run everything not done yet
    python scripts/run_fewshot.py --stage 1,2        # only these stages
    python scripts/run_fewshot.py --only fs_k4_s0    # only these runs
    python scripts/fewshot_val.py --report           # the table (runs/fewshot_val.md)
    python scripts/run_fewshot.py --stage 0,1,2 --extra data.num_workers=6 --install-task

``--extra`` adds overrides that do not change results (e.g. data.num_workers: every sample
carries its own seed from the sampler, so the loader's worker count only changes speed and
RAM). ``--install-task`` registers a Windows scheduled task that starts this runner now and
every 5 minutes (a no-op while one runs), independent of any terminal or Claude Code
session; the runner removes the task when its queue is finished. A new runner first kills
jobs left behind by a runner that died.

A crashed or stalled job (no output for --stall-min minutes) is killed, its run folder is
renamed *_failed<N>, and it is retried (at most --max-attempts times, counted across
restarts in tmp/fewshot/attempts.json).
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from run_ablations import NOWIN, keep_awake, kill_tree, log, run_job, set_aside

TASK = "keyembed_fewshot"

ROOT = Path(__file__).resolve().parents[1]
PY = str(Path(sys.executable).with_name("python.exe"))
LOG_DIR = ROOT / "tmp" / "fewshot"
NO_TEST = ["eval.test=[]"]   # selection never looks at the test users
EXTRA_FILE = LOG_DIR / "extra.txt"   # result-neutral overrides (one per line), read at every job start


def live_extra() -> list[str]:
    if not EXTRA_FILE.exists():
        return []
    return [x.strip() for x in EXTRA_FILE.read_text(encoding="utf-8").splitlines()
            if x.strip() and not x.strip().startswith("#")]

MS = ["data.batch.users_per_batch=85", "data.batch.samples_per_user=3", "loss.shots=[1,2]"]   # k3_ms
# setting -> (stage, description, base config, overrides). Runs: fs_<setting>_s<seed>.
SETTINGS = {
    "ref": (0, "baseline: AP loss, 128 users x 2 samples", "configs/ablation.yaml", []),
    "ref24k": (0, "baseline recipe on the 24k-step schedule (the current typezed model; for stage 3)",
               "configs/aalto_conformer.yaml", ["optim.total_steps=24000"]),
    # 1. EERLoss (official code, ported: keyembed/losses EERLoss)
    "eer_main": (1, "EERLoss as the main loss (beta 0.85, 16 search steps)", "configs/ablation.yaml",
                 ["loss.type=eerloss"]),
    "eer_aux": (1, "AP + EERLoss auxiliary, weight 1 (equal gradient norms at the baseline checkpoint)",
                "configs/ablation.yaml", ["loss.aux={type: eerloss}", "loss.aux_weight=1.0"]),
    # 2. asymmetric batches: more samples per user, same 256 samples per batch (same compute per step)
    "k3": (2, "3 samples per user (85 users x 3)", "configs/ablation.yaml",
           ["data.batch.users_per_batch=85", "data.batch.samples_per_user=3"]),
    "k4": (2, "4 samples per user (64 users x 4)", "configs/ablation.yaml",
           ["data.batch.users_per_batch=64", "data.batch.samples_per_user=4"]),
    "k5": (2, "5 samples per user (51 users x 5)", "configs/ablation.yaml",
           ["data.batch.users_per_batch=51", "data.batch.samples_per_user=5"]),
    # 2b. follow-up (after seed 0 of k3/k4/k5): more samples per user helped G >= 2 but cost G = 1, more so
    # as K grows (K=2 trains exactly the 1-vs-1 comparison of G = 1); K=3 was the best base.
    # Multi-shot prototypes train 1- and 2-sample enrolment in the same batch (one change vs k3).
    "k3_ms": (2, "3 samples per user + multi-shot prototypes (1 and 2 samples; one change vs k3)",
              "configs/ablation.yaml",
              ["data.batch.users_per_batch=85", "data.batch.samples_per_user=3", "loss.shots=[1,2]"]),
    # 3. the winner of stages 1-2 (k3_ms) on the full 60k-step schedule of configs/aalto_conformer.yaml
    "final60k": (3, "k3_ms on the full 60k-step schedule", "configs/aalto_conformer.yaml",
                 ["data.batch.users_per_batch=85", "data.batch.samples_per_user=3", "loss.shots=[1,2]"]),
    # attribution control for stage 3 (not used for selection): the baseline recipe on the same 60k steps,
    # so final60k - ref60k is the recipe and ref60k - ref24k the longer schedule
    "ref60k": (3, "baseline recipe on the full 60k-step schedule (attribution control, 1 seed)",
               "configs/aalto_conformer.yaml", []),
    # 4. better features on top of the stage-1/2 winner (k3_ms, 12k steps): one change each vs k3_ms
    "ms_pairlog": (4, "k3_ms + pair-logistic auxiliary loss (one global threshold for all users, weight 1)",
                   "configs/ablation.yaml", [*MS, "loss.aux={type: pair_logistic}", "loss.aux_weight=1.0"]),
    # stopped after seed 0 collapsed (val EER 26% at step 5k, all scores near cosine 0.94): with the memory
    # fixed, the loss falls fastest by moving every current embedding away from the stale ones
    "ms_xbm": (4, "k3_ms + cross-batch memory: the last 8,192 embeddings as extra negatives from step 3k",
               "configs/ablation.yaml", [*MS, "loss.memory=8192", "loss.memory_start=3000"]),
    # not run: already answered by abl_one_sentence (runs/ablation_summary.md: 1 vs 1 EER +7%, 3 seeds)
    "ms_1sent": (4, "k3_ms with one sentence per training sample (as in KVC scoring) instead of 1-3",
                 "configs/ablation.yaml", [*MS, "data.sentences_per_sample=[1,1]"]),
    # abl_no_augment: -25% val EER, -26% 1 vs 1 in-domain (zero-shot 3+3 +11%); KVC desktop is in-domain
    "ms_noaug": (4, "k3_ms without training augmentation (tempo, jitter, timer quantisation, event/key drop)",
                 "configs/ablation.yaml", [*MS, "data.augment.enabled=false"]),
    # 5. the stage-4 winner on the full schedule: does no-augmentation hold over 60k steps? (vs final60k)
    "final60k_noaug": (5, "final60k without training augmentation (60k steps)", "configs/aalto_conformer.yaml",
                       [*MS, "data.augment.enabled=false"]),
    # 6. model and loss changes on top of ms_noaug (12k steps; one change each, compared with ms_noaug),
    # chosen because they are untried here and helped speaker verification, the closest field
    "nm_mfa": (6, "ms_noaug + multi-scale feature aggregation: pool the outputs of all 6 blocks (MFA-Conformer)",
               "configs/ablation.yaml", [*MS, "data.augment.enabled=false", "model.mfa=true"]),
    "nm_margin": (6, "ms_noaug + additive cosine margin 0.1 on the own prototype (AM-prototypical)",
                  "configs/ablation.yaml", [*MS, "data.augment.enabled=false", "loss.ap_margin=0.1"]),
    "nm_w256": (6, "ms_noaug with width 256 instead of 192 (6.3M instead of 3.6M parameters)",
                "configs/ablation.yaml", [*MS, "data.augment.enabled=false", "model.d_model=256"]),
}
# runs that already exist for a setting (same config and code), by seed
EXISTING = {"ref": {0: "abl_ref", 1: "abl_ref_s1", 2: "abl_ref_s2"},
            "ref24k": {0: "aalto_conformer_24k", 1: "aalto_conformer_24k_s1"}}
SEEDS = (0, 1)
SEEDS_OF = {"ref60k": (0,), "ms_xbm": (), "ms_1sent": (),
            "nm_mfa": (0,), "nm_margin": (0,), "nm_w256": (0,)}   # stage 6: one-seed screening; borderline -> seed 1 later   # settings with other seeds than SEEDS
# queue order: seed 0 of every stage-1/2 setting first, so each setting gets an early read
ORDER = ["eer_main", "eer_aux", "k4", "k3", "k5"]


def runs_of(setting: str) -> dict[int, str]:
    """seed -> run name."""
    out = dict(EXISTING.get(setting, {}))
    if setting not in EXISTING:
        out.update({s: f"fs_{setting}_s{s}" for s in SEEDS_OF.get(setting, SEEDS)})
    return out


def jobs(stages=None, extra=()):
    out = []
    later = [st for st in SETTINGS if st not in ORDER and st not in EXISTING]
    order = [(st, seed) for st in EXISTING for seed in EXISTING[st]]          # baseline scores first
    order += [(st, seed) for seed in SEEDS for st in ORDER + later if seed in SEEDS_OF.get(st, SEEDS)]
    for st, seed in order:
        name = runs_of(st)[seed]
        stage, _, cfg, sets = SETTINGS[st]
        if stages is not None and stage not in stages:
            continue
        if st not in EXISTING:
            cmd = [PY, "scripts/train.py", "--config", cfg, "--set", f"name={name}", "--set", f"seed={seed}"]
            for s in [*sets, *NO_TEST, *extra]:
                cmd += ["--set", s]
            out.append({"name": name, "kind": "train", "run": f"runs/{name}", "cmd": cmd,
                        "creates": f"runs/{name}/results.json"})
        out.append({"name": name, "kind": "val", "run": f"runs/{name}",
                    "cmd": [PY, "scripts/fewshot_val.py", "--runs", f"runs/{name}"],
                    "creates": f"runs/{name}/kvc_val.json"})
    return out


def lock_single_instance():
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
    """PIDs of this queue's jobs (training of fs_* runs, validation scoring) left alive by a dead runner."""
    if os.name != "nt":
        return []
    ps = ("Get-CimInstance Win32_Process -Filter \"name like 'python%'\" | "
          "ForEach-Object { \"$($_.ProcessId)`t$($_.CommandLine)\" }")
    r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True,
                       creationflags=NOWIN)
    out = []
    for line in r.stdout.splitlines():
        pid, _, cmd = line.partition("	")
        cmd = cmd.replace("\\", "/")
        if pid.strip().isdigit() and int(pid) != os.getpid() and (
                ("scripts/train.py" in cmd and "name=fs_" in cmd) or "scripts/fewshot_val.py" in cmd):
            out.append(int(pid))
    return out


def install_task(args: list[str], task: str = TASK):
    pyw = Path(PY).with_name("pythonw.exe")   # the runner needs no window; its jobs get python.exe
    argline = " ".join([f'"{ROOT / "scripts" / "run_fewshot.py"}"', *args]).replace("'", "''")
    ps = f"""
$a = New-ScheduledTaskAction -Execute '{pyw}' -Argument '{argline}' -WorkingDirectory '{ROOT}'
$t1 = New-ScheduledTaskTrigger -Once -At (Get-Date).AddSeconds(15) -RepetitionInterval (New-TimeSpan -Minutes 5)
$t2 = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
$s = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable `
     -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew -Priority 4
Register-ScheduledTask -TaskName '{task}' -Action $a -Trigger $t1,$t2 -Settings $s -Force | Out-Null
"""
    r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True)
    print(r.stdout, r.stderr, f"task {task}: {'installed' if r.returncode == 0 else 'FAILED'} ({argline})")


def remove_task(qlog: Path, task: str = TASK):
    if os.name == "nt":
        r = subprocess.run(["schtasks", "/Delete", "/TN", task, "/F"], capture_output=True, creationflags=NOWIN)
        if r.returncode == 0:
            log(f"scheduled task {task} removed", qlog)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default=None, help="comma-separated stage numbers")
    ap.add_argument("--only", default=None, help="comma-separated run names")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--stall-min", type=float, default=30.0)
    ap.add_argument("--max-attempts", type=int, default=3)
    ap.add_argument("--retry-wait", type=float, default=60.0)
    ap.add_argument("--extra", action="append", default=[], help="override that does not change results")
    ap.add_argument("--first", default="", help="comma-separated run names to run before the rest (in this order)")
    ap.add_argument("--install-task", action="store_true")
    ap.add_argument("--task", default=TASK, help="scheduled-task name (a second queue can wait for the first: "
                    "one runner at a time, by lock)")
    a = ap.parse_args()
    if a.install_task:
        fwd = [x for x in sys.argv[1:] if x != "--install-task"]
        install_task(fwd, a.task)
        return
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    qlog = LOG_DIR / "queue.log"
    stages = {int(s) for s in a.stage.split(",")} if a.stage else None
    todo = [j for j in jobs(stages, a.extra) if a.only is None or j["name"] in a.only.split(",")]
    first = [n for n in a.first.split(",") if n]
    todo = sorted(todo, key=lambda j: first.index(j["name"]) if j["name"] in first else len(first))   # stable
    att_path = LOG_DIR / "attempts.json"
    attempts = json.loads(att_path.read_text()) if att_path.exists() else {}
    if a.dry_run:
        for j in todo:
            k = f"{j['name']}:{j['kind']}"
            print(f"{'done' if (ROOT / j['creates']).exists() else 'todo'}  {j['name']:<20} {j['kind']:<6} "
                  f"attempts {attempts.get(k, 0)}  {' '.join(j['cmd'][2:])}")
        return
    lock = lock_single_instance()
    if lock is None:
        print("another runner is active")
        return
    left = [j for j in todo if not (ROOT / j["creates"]).exists()
            and attempts.get(f"{j['name']}:{j['kind']}", 0) < a.max_attempts]
    if not left:
        remove_task(qlog, a.task)
        return
    dead = orphans()
    for pid in dead:
        log(f"killing a job orphaned by a previous runner: pid {pid}", qlog)
        kill_tree(pid)
    if dead:
        time.sleep(a.retry_wait)
    keep_awake(True)
    try:
        left = [j for j in todo if not (ROOT / j["creates"]).exists()]
        log(f"queue start (pid {os.getpid()}): {len(left)} of {len(todo)} jobs left", qlog)
        for j in todo:
            key = f"{j['name']}:{j['kind']}"
            if (ROOT / j["creates"]).exists():
                continue
            if j["kind"] == "val" and not (ROOT / j["run"] / "best.pt").exists():
                log(f"skip {key}: no checkpoint", qlog)
                continue
            res = "not run"
            while attempts.get(key, 0) < a.max_attempts:
                attempts[key] = attempts.get(key, 0) + 1
                att_path.write_text(json.dumps(attempts, indent=1))
                if j["kind"] == "train":
                    set_aside(ROOT / j["run"])   # leftover of an interrupted run: start clean
                job = dict(j)
                if j["kind"] == "train":
                    job["cmd"] = j["cmd"] + [y for x in live_extra() for y in ("--set", x)]
                log(f"start {key} (attempt {attempts[key]} of {a.max_attempts})"
                    + (f" extra {live_extra()}" if j["kind"] == "train" and live_extra() else ""), qlog)
                t0 = time.time()
                res = run_job(job, LOG_DIR, a.stall_min * 60, qlog)
                log(f"end   {key}: {res} after {(time.time() - t0) / 60:.1f} min", qlog)
                if res == "ok":
                    break
                if j["kind"] == "train":
                    set_aside(ROOT / j["run"])
                time.sleep(a.retry_wait)
            if res != "ok":
                log(f"give up {key} after {attempts.get(key, 0)} attempts", qlog)
        log("queue finished", qlog)
        remove_task(qlog, a.task)
    finally:
        keep_awake(False)


if __name__ == "__main__":
    main()
