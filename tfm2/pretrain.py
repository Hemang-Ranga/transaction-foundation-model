"""Causal next-token pretraining on one or more tokenised datasets.

Windows start at a row (transaction) boundary and are prefixed with <BOS>. Tables are
sampled with temperature alpha over token counts (alpha=0.5 tempers corpus skew).
Loss is reported per token class (field / value / <EOF> / <EOT>) so that trivially
predictable delimiter tokens cannot hide poor value modelling.

Usage:
  python -m tfm2.pretrain --data runs/data/ieee_open --out runs/models/ieee_open --steps 6000
  python -m tfm2.pretrain --data runs/data/corpus_open --init runs/models/corpus_open/model.pt ...
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .model import ModelConfig, TabLM
from .tokenizer import BOS, PAD, TOKEN_CLASSES, TabTokenizer


class WindowSampler:
    def __init__(self, data_dir, max_len, alpha=0.5, seed=0, split_rows=None):
        d = Path(data_dir)
        meta = json.load(open(d / "meta.json"))
        self.L = max_len
        self.rng = np.random.default_rng(seed)
        self.tables = []
        for m in meta["tables"]:
            z = np.load(d / f"{m['table']}.npz")
            toks, offs = z["tokens"], z["offs"]
            starts = offs[:-1]
            if split_rows is not None and m["table"] in split_rows:   # restrict to rows allowed for pretraining
                starts = starts[split_rows[m["table"]]]
            stream = np.concatenate([toks, np.full(max_len, PAD, np.int32)])
            self.tables.append((m["table"], stream, starts))
        w = np.array([len(t[2]) * m["tokens_per_row"] for t, m in zip(self.tables, meta["tables"])], float) ** alpha
        self.p = w / w.sum()

    def batch(self, B):
        which = self.rng.choice(len(self.tables), size=B, p=self.p)
        out = np.empty((B, self.L), np.int64)
        out[:, 0] = BOS
        ar = np.arange(self.L - 1)
        for ti in np.unique(which):
            rows = np.where(which == ti)[0]
            _, stream, starts = self.tables[ti]
            s = starts[self.rng.integers(0, len(starts), len(rows))]
            out[rows, 1:] = stream[s[:, None] + ar]
        return torch.from_numpy(out)


def train(args):
    torch.manual_seed(args.seed)
    dev = torch.device("cuda")
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    tok = TabTokenizer.load(Path(args.data) / "tokenizer.json")
    split_rows = None
    rows_file = Path(args.data) / "ieee_rows.parquet"
    if rows_file.exists():   # never pretrain on val/test transactions
        import pandas as pd
        split_rows = {"ieee": np.where(pd.read_parquet(rows_file).split.values == "train")[0]}
    sampler = WindowSampler(args.data, args.max_len, args.alpha, args.seed, split_rows)
    cfg = ModelConfig(vocab_size=tok.vocab_size, d_model=args.d_model, n_layers=args.layers,
                      n_heads=args.heads, ffn=args.ffn, max_len=args.max_len)
    model = TabLM(cfg).to(dev)
    if args.init:   # continued pretraining from a corpus checkpoint (same tokenizer required)
        ck = torch.load(args.init, map_location=dev)
        assert ck["tokenizer"]["id2tok"] == tok.id2tok, "init checkpoint must share the tokenizer"
        model.load_state_dict(ck["model"])
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1, fused=True)
    warm = max(1, min(500, args.steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, s / max(1, args.steps))))))
    tok_class = torch.tensor(tok.tok_class, device=dev)
    print(f"params={model.n_params():,} vocab={tok.vocab_size} tables={len(sampler.tables)}", flush=True)
    log, t0, ntok = [], time.time(), 0
    model.train()
    for step in range(1, args.steps + 1):
        x = sampler.batch(args.batch).to(dev, non_blocking=True)
        inp, tgt = x[:, :-1], x[:, 1:]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(inp)
        loss_tok = F.cross_entropy(logits.float().reshape(-1, cfg.vocab_size), tgt.reshape(-1), reduction="none")
        mask = (tgt.reshape(-1) != PAD).float()
        loss = (loss_tok * mask).sum() / mask.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        ntok += int(mask.sum())
        if step % args.log_every == 0 or step == 1 or step == args.steps:
            with torch.no_grad():
                cls = tok_class[tgt.reshape(-1)]
                per = {TOKEN_CLASSES[c]: round(float((loss_tok * mask)[cls == c].sum() / mask[cls == c].sum().clamp(min=1)), 4)
                       for c in range(len(TOKEN_CLASSES)) if (cls == c).any()}
            rec = {"step": step, "loss": round(loss.item(), 4), **{f"loss_{k}": v for k, v in per.items()},
                   "lr": sched.get_last_lr()[0], "tok_per_s": int(ntok / (time.time() - t0))}
            log.append(rec)
            print(json.dumps(rec), flush=True)
    torch.save({"model": model.state_dict(), "model_cfg": model.config_dict(),
                "tokenizer": json.load(open(Path(args.data) / "tokenizer.json")), "args": vars(args)},
               out / "model.pt")
    json.dump({"args": vars(args), "params": model.n_params(), "log": log,
               "minutes": (time.time() - t0) / 60}, open(out / "train_log.json", "w"), indent=1)
    print("saved", out / "model.pt", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", default=None)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--d_model", type=int, default=512)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--ffn", type=int, default=1376)
    ap.add_argument("--log_every", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0)
    train(ap.parse_args())
