"""Training loop.

Tasks
  embed  supervised metric learning on user identity (AAM-softmax or a metric loss),
         optional adversarial domain head, hard-negative curriculum.
  mtm    self-supervised masked timing modelling: hide spans of keystroke timings
         and regress them from context (no user labels needed).
"""

from __future__ import annotations

import math
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from .data.augment import AugmentConfig
from .data.dataset import Corpus, EvalDataset, PKBatchSampler, TrainDataset, collate
from .data.features import TIMING_COLS, TimingPrior
from .data.forgery import ForgeryConfig
from .eval.protocol import embed_items, run_protocol
from .losses import build_loss, forgery_hard_negative
from .models import DomainHead, MTMHead, build_model, count_parameters
from .models.common import LivenessHead
from .utils import JsonlLogger, dump_json, resolve, seed_everything, setup_tmp


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------


def get_prior(cfg: dict, corpus: Corpus, run_dir: Path) -> TimingPrior | None:
    pcfg = cfg["data"].get("prior", {"fit_sessions": 50000})
    if pcfg is None or pcfg is False:
        return None
    out = run_dir / "prior.npz"
    if pcfg.get("path"):
        prior = TimingPrior.load(resolve(pcfg["path"]))
    elif out.exists():
        prior = TimingPrior.load(out)
    else:
        t0 = time.time()
        prior = TimingPrior.fit(corpus.iter_train_sessions(int(pcfg.get("fit_sessions", 50000)), seed=cfg.get("seed", 0)),
                                k=float(pcfg.get("smoothing", 20.0)))
        print(f"fitted timing prior on {pcfg.get('fit_sessions', 50000)} training sessions in {time.time() - t0:.1f}s")
    prior.save(out)
    return prior


def span_masks(mask: torch.Tensor, ratio: float, span: tuple[int, int], gen: torch.Generator | None = None):
    """Random spans covering ~ratio of valid tokens.

    Returns (mtm_mask, lat_mask): tokens whose features are hidden and targets,
    and the token right after each span whose latencies (which would leak the
    hidden hold time) are hidden too.
    """
    B, L = mask.shape
    lo, hi = span
    p_start = ratio / ((lo + hi) / 2.0)
    starts = (torch.rand(B, L, generator=gen, device=mask.device) < p_start) & mask
    lens = torch.randint(lo, hi + 1, (B, L), generator=gen, device=mask.device)
    mtm = torch.zeros_like(mask)
    for off in range(hi):
        hit = starts & (lens > off)
        if off == 0:
            mtm |= hit
        else:
            mtm[:, off:] |= hit[:, :-off]
    mtm &= mask
    lat = torch.zeros_like(mask)
    lat[:, 1:] = mtm[:, :-1]
    lat &= ~mtm & mask
    return mtm, lat


@torch.no_grad()
def neighbors_from_centers(centers: torch.Tensor, m: int, chunk: int = 1024) -> np.ndarray:
    c = F.normalize(centers.float(), dim=1).half()
    n = c.shape[0]
    m = min(m, n - 1)
    out = []
    for a in range(0, n, chunk):
        s = c[a:a + chunk] @ c.t()
        r = torch.arange(s.shape[0], device=s.device)
        s[r, a + r] = -float("inf")
        out.append(s.topk(m, dim=1).indices.cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def centroids_by_embedding(model, corpus: Corpus, prior, device, max_len: int, sentences: int = 1,
                           batch_size: int = 1024, num_workers: int = 6) -> torch.Tensor:
    """One-sample centroid per training user (for metric losses without class weights).
    Big models need a smaller ``batch_size``: on Windows, VRAM overflow silently spills
    into system RAM (it took a 16M-parameter run to 10 GB of host memory)."""
    rng = np.random.default_rng(0)
    items = []
    for si, u in corpus.splits["train"]:
        sess = corpus.user_sessions(int(si), int(u))
        pick = np.sort(rng.choice(sess, size=min(sentences, len(sess)), replace=False))
        items.append((int(si), int(u), tuple(int(s) for s in pick)))
    if device.type == "cuda":
        torch.cuda.empty_cache()   # release training activations' cache before the big pass
    emb = embed_items(model, corpus, items, prior, max_len, device, batch_size=batch_size, num_workers=num_workers)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return emb.to(device)


def param_groups(modules: list[nn.Module], weight_decay: float):
    decay, no_decay = [], []
    for mod in modules:
        for name, p in mod.named_parameters():
            if not p.requires_grad:
                continue
            (no_decay if p.ndim < 2 or "norm" in name.lower() or name.endswith("mask_token") else decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def lr_at(step: int, base: float, warmup: int, total: int, min_ratio: float) -> float:
    if step < warmup:
        return base * (step + 1) / max(warmup, 1)
    t = min(1.0, (step - warmup) / max(total - warmup, 1))
    return base * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * t)))


def save_checkpoint(path: Path, model, heads, cfg, step, metrics):
    torch.save({"model": model.state_dict(), "heads": heads.state_dict(), "config": cfg,
                "step": step, "metrics": metrics}, path)


def load_init(cfg: dict, model: nn.Module, heads: nn.ModuleDict) -> None:
    init = cfg.get("init_from")
    if not init:
        return
    ckpt = torch.load(resolve(init), map_location="cpu", weights_only=False)
    missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
    print(f"init_from {init}: loaded encoder (missing={len(missing)}, unexpected={len(unexpected)})")
    if cfg.get("init_heads", True) and "heads" in ckpt:
        own = heads.state_dict()
        ok = {k: v for k, v in ckpt["heads"].items() if k in own and own[k].shape == v.shape}
        heads.load_state_dict(ok, strict=False)
        print(f"init_from: loaded {len(ok)}/{len(own)} head tensors")


# ----------------------------------------------------------------------------
# main entry
# ----------------------------------------------------------------------------


def train(cfg: dict) -> dict:
    setup_tmp()
    name = cfg["name"]
    run_dir = resolve(cfg.get("run_dir", f"runs/{name}"))
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    seed_everything(int(cfg.get("seed", 0)))
    device = torch.device("cuda" if torch.cuda.is_available() and cfg.get("device", "auto") != "cpu" else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    log = JsonlLogger(run_dir / "log.jsonl")

    dcfg = cfg["data"]
    corpus = Corpus(dcfg["stores"], dcfg.get("split"), int(dcfg.get("min_train_sessions", 2)))
    log.log({"event": "corpus", **corpus.summary()})
    prior = get_prior(cfg, corpus, run_dir)

    model = build_model(cfg["model"]).to(device)
    task = cfg.get("task", "embed")
    lcfg = cfg.get("loss", {"type": "aam"})
    heads = nn.ModuleDict()
    if task == "embed":
        heads["loss"] = build_loss(lcfg, model.emb_dim, corpus.n_train)
        if lcfg.get("aux"):
            aux_cfg = lcfg["aux"] if isinstance(lcfg["aux"], dict) else {"type": lcfg["aux"]}
            heads["aux"] = build_loss(aux_cfg, model.emb_dim, corpus.n_train)
        for h in heads.values():  # remember the configured margin for warm-up
            if hasattr(h, "margin"):
                h.margin_target = h.margin
        if float(lcfg.get("domain_adv_weight", 0.0)) > 0 and corpus.n_domains > 1:
            heads["domain"] = DomainHead(model.emb_dim, corpus.n_domains)
        if float(lcfg.get("liveness_weight", 0.0)) > 0:
            heads["liveness"] = LivenessHead(model.emb_dim)
    elif task == "mtm":
        if not getattr(model, "supports_mtm", False):
            raise ValueError(f"model {cfg['model']['type']} does not support MTM pre-training")
        heads["mtm"] = MTMHead(model.d_model, len(TIMING_COLS))
    else:
        raise ValueError(f"unknown task {task!r}")
    heads.to(device)
    load_init(cfg, model, heads)
    if task == "embed" and lcfg.get("aux_init") == "centroids" and "aux" in heads and hasattr(heads["aux"], "weight"):
        # start every class vector at the person's current centroid (mean of up to 3 single-sentence
        # embeddings): a random class matrix would send large gradients into a pretrained encoder
        rng = np.random.default_rng(0)
        items, owner = [], []
        for j, (si, u) in enumerate(corpus.splits["train"]):
            sess = corpus.user_sessions(int(si), int(u))
            for s in rng.choice(sess, size=min(3, len(sess)), replace=False):
                items.append((int(si), int(u), (int(s),)))
                owner.append(j)
        e = F.normalize(embed_items(model, corpus, items, prior, int(dcfg.get("max_len", 256)), device,
                                    batch_size=512, num_workers=4), dim=-1)
        cent = torch.zeros(corpus.n_train, e.shape[1]).index_add_(0, torch.as_tensor(owner), e)
        w = heads["aux"].weight
        with torch.no_grad():
            w.copy_(F.normalize(cent, dim=-1).repeat_interleave(w.shape[0] // corpus.n_train, 0).to(w.device))
        print(f"aux_init: {corpus.n_train} class vectors set to embedding centroids", flush=True)
        if device.type == "cuda":
            torch.cuda.empty_cache()
    metric = getattr(heads["loss"], "metric", "cosine") if task == "embed" else "cosine"
    log.log({"event": "model", "type": cfg["model"]["type"], "params": count_parameters(model),
             "head_params": count_parameters(heads), "device": str(device), "metric": metric})

    ocfg = cfg["optim"]
    total = int(ocfg["total_steps"])
    base_lr = float(ocfg["lr"])
    # class-weight matrices (AAM) can get their own SGD optimiser: Adam's per-parameter
    # normalisation moves every class vector by ~lr each step, even with ~zero gradient
    head_sgd = ocfg.get("head_optimizer", "adamw") == "sgd"
    class_heads = [h for h in heads.values() if getattr(h, "needs_classes", False)] if head_sgd else []
    other_heads = [h for h in heads.values() if h not in class_heads]
    opt = torch.optim.AdamW(param_groups([model, *other_heads], float(ocfg.get("weight_decay", 0.05))), lr=base_lr,
                            betas=tuple(ocfg.get("betas", (0.9, 0.98))))
    head_lr = float(ocfg.get("head_lr", 0.1))
    opt_head = (torch.optim.SGD([p for h in class_heads for p in h.parameters()], lr=head_lr, momentum=0.9,
                                weight_decay=float(ocfg.get("head_weight_decay", 5e-4)))
                if class_heads else None)
    # optim.amp: bf16 (default), fp16 (GPUs without bf16 tensor cores, e.g. T4: with a GradScaler) or off
    if device.type == "cuda" and ocfg.get("vram_fraction"):
        # Cap PyTorch's cache below physical VRAM: on a WDDM (Windows) GPU that also drives the display, the
        # driver otherwise lets the cache grow past physical memory and spills to system RAM (2-3x slower);
        # with a cap the allocator frees cached blocks and retries instead.
        torch.cuda.set_per_process_memory_fraction(float(ocfg["vram_fraction"]), device.index or 0)
    amp_mode = str(ocfg.get("amp", "bf16"))
    amp = device.type == "cuda" and amp_mode in ("bf16", "fp16")
    amp_dtype = torch.float16 if amp_mode == "fp16" else torch.bfloat16
    scaler = torch.amp.GradScaler("cuda", enabled=amp and amp_mode == "fp16")

    bcfg = dcfg["batch"]
    ccfg = cfg.get("curriculum", {})
    steps_per_epoch = int(dcfg.get("steps_per_epoch", 2000))
    fcfg = ForgeryConfig.from_dict(dcfg.get("forgery"))
    forge_n = int(round(fcfg.frac * int(bcfg["users_per_batch"]))) if fcfg.enabled else 0
    sampler = PKBatchSampler(corpus, bcfg["users_per_batch"], bcfg["samples_per_user"],
                             tuple(dcfg.get("sentences_per_sample", (1, 3))), steps_per_epoch,
                             seed=int(cfg.get("seed", 0)), hard_frac=float(ccfg.get("hard_frac", 0.0)),
                             forge_per_batch=forge_n)
    ds = TrainDataset(corpus, prior, tuple(dcfg.get("crop", (32, 160))), int(dcfg.get("max_len", 256)),
                      AugmentConfig.from_dict(dcfg.get("augment")), forgery=fcfg)
    nw = int(dcfg.get("num_workers", 4))
    use_compile = bool(ocfg.get("compile", False)) and device.type == "cuda"
    fwd = model
    if use_compile:
        # static shapes + length buckets of 32: a handful of compiled graphs, ~1.4x faster on small GPUs
        fwd = torch.compile(model, dynamic=False)
    pad_multiple = int(dcfg.get("pad_multiple", 32 if use_compile else 1))   # fewer distinct shapes
    loader = DataLoader(ds, batch_sampler=sampler, collate_fn=partial(collate, pad_multiple=pad_multiple),
                        num_workers=nw,
                        pin_memory=device.type == "cuda", persistent_workers=nw > 0,
                        prefetch_factor=4 if nw > 0 else None)

    ecfg = cfg.get("eval", {})
    val_protocol = ecfg.get("val", {"name": "kvc_like", "max_users": 2000})
    margin_final = float(lcfg.get("margin", 0.2))
    margin_warm = int(lcfg.get("margin_warmup_steps", 0))
    aux_w = float(lcfg.get("aux_weight", 0.0))
    dom_w = float(lcfg.get("domain_adv_weight", 0.0))
    live_w = float(lcfg.get("liveness_weight", 0.0))
    hn_w = float(lcfg.get("forgery_hn_weight", 0.0))
    hn_margin = float(lcfg.get("forgery_hn_margin", 0.05))
    mcfg = cfg.get("mtm", {})
    log_every = int(cfg.get("log_every", 100))
    eval_every_epochs = int(ecfg.get("every_epochs", 1))

    step, epoch = 0, 0
    best = {"val_eer": float("inf"), "step": -1}
    if cfg.get("resume_from"):
        # weights only (checkpoints hold no optimiser state, so Adam's moments restart); the step,
        # the LR schedule and the sampler epoch continue, so the batches are those the
        # uninterrupted run would have drawn
        ck = torch.load(resolve(cfg["resume_from"]), map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        heads.load_state_dict(ck["heads"])
        step = int(ck["step"])
        epoch = step // steps_per_epoch
        sampler.epoch = epoch
        if (run_dir / "best.pt").exists():
            b = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
            best = {"val_eer": float(b["metrics"].get("val_eer", float("inf"))), "step": int(b["step"])}
        log.log({"event": "resume", "from": str(cfg["resume_from"]), "step": step, "epoch": epoch, "best": best})
    model.train()
    heads.train()
    t_last, n_last = time.time(), 0
    while step < total:
        epoch += 1
        # hard-negative curriculum refresh
        if task == "embed" and ccfg.get("hard_frac", 0) > 0 and step >= int(ccfg.get("start_step", 0)):
            if hasattr(heads["loss"], "centers"):
                centers = heads["loss"].centers()
            else:
                centers = centroids_by_embedding(model, corpus, prior, device, int(dcfg.get("max_len", 256)),
                                                 batch_size=int(ccfg.get("embed_batch", 1024)),
                                                 num_workers=int(ccfg.get("embed_workers", 6)))
            sampler.set_neighbors(neighbors_from_centers(centers, int(ccfg.get("neighbors", 16))))
        for batch in loader:
            if step >= total:
                break
            if ocfg.get("schedule") == "step":     # x gamma every step_size steps (Momeni & BabaAli)
                lr = base_lr * float(ocfg.get("gamma", 0.1)) ** (step // int(ocfg["step_size"]))
            else:
                lr = lr_at(step, base_lr, int(ocfg.get("warmup_steps", 1000)), total,
                           float(ocfg.get("min_lr_ratio", 0.02)))
            for g in opt.param_groups:
                g["lr"] = lr
            if opt_head is not None:
                for g in opt_head.param_groups:
                    g["lr"] = head_lr * lr / base_lr
            keys = batch["keys"].to(device, non_blocking=True)
            cont = batch["cont"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            stats: dict = {}
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp):
                if task == "embed":
                    labels = batch["label"].to(device, non_blocking=True)
                    if margin_warm > 0:
                        for h in heads.values():
                            if hasattr(h, "margin_target"):
                                h.margin = h.margin_target * min(1.0, step / margin_warm)
                    emb_all = fwd(keys, cont, mask)["emb"]
                    forged = batch["is_forged"].to(device, non_blocking=True)
                    gen = ~forged
                    emb, glabels = emb_all[gen], labels[gen]   # identity losses: genuine rows only
                    loss, st = heads["loss"](emb, glabels)
                    stats.update(st)
                    if "aux" in heads and aux_w > 0:
                        aux_loss, _ = heads["aux"](emb, glabels)
                        loss = loss + aux_w * aux_loss
                        stats["aux"] = aux_loss.detach()
                    if "domain" in heads:
                        lam = min(1.0, step / max(total * 0.1, 1))
                        dl = F.cross_entropy(heads["domain"](emb.float(), lam), batch["domain"].to(device)[gen])
                        loss = loss + dom_w * dl
                        stats["dom"] = dl.detach()
                    if forged.any():
                        if "liveness" in heads:
                            logit = heads["liveness"](emb_all.float())
                            ll = F.binary_cross_entropy_with_logits(logit, gen.float())
                            loss = loss + live_w * ll
                            stats["live"] = ll.detach()
                            stats["live_acc"] = ((logit > 0) == gen).float().mean().detach()
                        if hn_w > 0:
                            hn = forgery_hard_negative(emb_all, labels, forged, hn_margin)
                            loss = loss + hn_w * hn
                            stats["forge_hn"] = hn.detach()
                else:
                    mtm, lat = span_masks(mask, float(mcfg.get("ratio", 0.15)), tuple(mcfg.get("span", (2, 5))))
                    if mtm.sum() == 0:
                        continue
                    out = model(keys, cont, mask, mtm_mask=mtm, lat_mask=lat, return_frames=True)
                    pred = heads["mtm"](out["frames"]).float()
                    target = cont[..., list(TIMING_COLS)]
                    loss = F.smooth_l1_loss(pred[mtm], target[mtm], beta=0.1)
            if not torch.isfinite(loss):
                log.log({"event": "nonfinite_loss", "step": step})
                opt.zero_grad(set_to_none=True)
                step += 1
                continue
            opt.zero_grad(set_to_none=True)
            if opt_head is not None:
                opt_head.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()          # a disabled scaler (bf16 / fp32) is a no-op
            scaler.unscale_(opt)
            if opt_head is not None:
                scaler.unscale_(opt_head)
            gn = torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(heads.parameters()),
                                                float(ocfg.get("grad_clip", 5.0)))
            scaler.step(opt)
            if opt_head is not None:
                scaler.step(opt_head)
            scaler.update()
            step += 1
            n_last += keys.shape[0]
            if step % log_every == 0:
                dt = time.time() - t_last
                rec = {"step": step, "epoch": epoch, "loss": float(loss.detach()), "lr": lr, "gnorm": float(gn),
                       "samples_per_s": n_last / max(dt, 1e-6)}
                rec.update({k: float(v) for k, v in stats.items()})
                if "loss" in heads and hasattr(heads["loss"], "margin"):
                    rec["margin"] = heads["loss"].margin
                if device.type == "cuda":
                    reserved = torch.cuda.memory_reserved() / torch.cuda.get_device_properties(device).total_memory
                    rec["vram"] = round(reserved, 3)
                    rec["vram_peak"] = round(torch.cuda.max_memory_allocated() / torch.cuda.get_device_properties(device).total_memory, 3)
                    torch.cuda.reset_peak_memory_stats()
                    if reserved > 0.9 and not getattr(train, "_vram_warned", False):
                        train._vram_warned = True
                        print("WARNING: >90% of VRAM reserved. On Windows the driver silently spills into shared "
                              "system memory (several times slower); reduce data.batch or data.crop.", flush=True)
                log.log(rec)
                t_last, n_last = time.time(), 0

        # end of epoch: validate + checkpoint
        if epoch % eval_every_epochs == 0 or step >= total:
            ck_metrics = {}
            if task == "embed" and len(corpus.splits["val"]) >= 3:
                r = run_protocol(model, corpus, "val", prior, val_protocol,
                                 device, metric=metric)
                if device.type == "cuda":
                    # release the validation pass's cached blocks: on Windows, a reserved pool above the
                    # physical VRAM spills into shared system memory and training runs ~3x slower
                    # (kvc_desktop_w256_long_s1: vram 0.78 -> 1.01 after the step-2500 val, 950 -> 310 samples/s)
                    torch.cuda.empty_cache()
                ck_metrics = {f"val_{k}": v for k, v in r.items() if isinstance(v, (int, float))}
                log.log({"event": "val", "step": step, **ck_metrics})
                if r.get("eer", float("inf")) < best["val_eer"]:
                    best = {"val_eer": r["eer"], "step": step}
                    save_checkpoint(run_dir / "best.pt", model, heads, cfg, step, ck_metrics)
            elif task == "mtm":
                save_checkpoint(run_dir / "best.pt", model, heads, cfg, step, {"loss": float(loss)})
            save_checkpoint(run_dir / "last.pt", model, heads, cfg, step, ck_metrics)

    # final test on the best checkpoint
    results = {"name": name, "best": best, "steps": step}
    if task == "embed":
        if (run_dir / "best.pt").exists():
            ckpt = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model"])
        results["test"] = []
        per_store = range(len(corpus.stores)) if len(corpus.stores) > 1 else [None]
        for prot in ecfg.get("test", ["kvc_like", "three_sentence"]):
            for si in per_store:
                p = {"name": prot} if isinstance(prot, str) else dict(prot)
                p["store"] = si
                r = run_protocol(model, corpus, "test", prior, p, device, metric=metric)
                if si is not None:
                    r["store_name"] = corpus.names[si]
                results["test"].append(r)
                log.log({"event": "test", **{k: v for k, v in r.items() if isinstance(v, (int, float, str))}})
    dump_json(results, run_dir / "results.json")
    return results
