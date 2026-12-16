"""Extract transaction embeddings from a pretrained TabLM.

Each transaction r is encoded as  <BOS> + (up to K previous transactions of the same
customer, chronological) + r, truncated from the left to fit max_len. Because attention
is causal, the embedding of r depends only on r and its past: no look-ahead leakage.

Pooling (all from one forward pass):
  eot   hidden state at the transaction's final token (<EOT>; for `fused` the last field,
        i.e. NVIDIA last-token pooling)
  mean  mean hidden state over the transaction's own tokens
  prev  hidden state at the token before the final one

Usage: python -m tfm2.embed --model runs/models/x/model.pt --data runs/data/ieee_x --hist 15 --out runs/emb/x_h15
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .model import ModelConfig, TabLM
from .tokenizer import BOS, PAD


def context_spans(offs, doc, hist, max_len):
    """For every row: token span [seq_start, seq_end) = up to `hist` previous rows of the same doc + the row,
    left-truncated (whole rows) to fit max_len-1 tokens. seq_len includes the leading <BOS>."""
    n = len(offs) - 1
    first = np.ones(n, bool); first[1:] = doc[1:] != doc[:-1]
    start_row = np.arange(n)
    doc_start = np.maximum.accumulate(np.where(first, np.arange(n), 0))
    budget = max_len - 1
    for k in range(1, hist + 1):
        cand = np.arange(n) - k
        ok = (cand >= doc_start) & (offs[np.arange(n) + 1] - offs[np.maximum(cand, 0)] <= budget)
        start_row = np.where(ok & (start_row == np.arange(n) - k + 1), cand, start_row)
    seq_end = offs[1:]
    seq_start = np.maximum(offs[start_row], seq_end - budget)   # a single over-long row keeps its last tokens
    return seq_start, seq_end, seq_end - seq_start + 1


def make_batch(tokens, seq_start, seq_end, idx):
    L = int((seq_end[idx] - seq_start[idx]).max()) + 1
    x = np.full((len(idx), L), PAD, np.int64)
    x[:, 0] = BOS
    for j, r in enumerate(idx):
        seg = tokens[seq_start[r]:seq_end[r]]
        x[j, 1:1 + len(seg)] = seg
    return x


@torch.no_grad()
def extract(model, tokens, offs, doc, hist, max_len, batch_tokens=131072, dev="cuda"):
    n = len(offs) - 1
    lens = np.diff(offs)
    seq_start, seq_end, seq_len = context_spans(offs, doc, hist, max_len)
    order = np.argsort(seq_len, kind="stable")
    D = model.cfg.d_model
    res = {k: np.zeros((n, D), np.float16) for k in ("eot", "mean", "prev")}
    nll_flat = np.full(len(tokens), np.nan, np.float32)   # -log p(token | row prefix + history)
    W = model.emb.weight
    i = 0
    while i < n:
        L = int(seq_len[order[min(n - 1, i)]])
        bs = max(1, batch_tokens // max(L, 1))
        idx = order[i:i + bs]
        x = make_batch(tokens, seq_start, seq_end, idx)
        L = x.shape[1]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = model.hidden(torch.from_numpy(x).to(dev)).float()
        sl = torch.as_tensor(seq_len[idx], device=dev)
        rl = torch.as_tensor(np.minimum(lens[idx], seq_len[idx] - 1), device=dev)
        ar = torch.arange(len(idx), device=dev)
        last = sl - 1
        res["eot"][idx] = h[ar, last].cpu().numpy()
        res["prev"][idx] = h[ar, (last - 1).clamp(min=0)].cpu().numpy()
        pos = torch.arange(L, device=dev)[None]
        m = ((pos > (last - rl)[:, None]) & (pos <= last[:, None])).float()
        res["mean"][idx] = ((h * m[..., None]).sum(1) / m.sum(1, keepdim=True)).cpu().numpy()
        # surprisal of each of the row's own tokens under the generative model
        k = torch.arange(int(rl.max()), device=dev)
        tpos = ((last - rl + 1)[:, None] + k[None]).clamp(max=L - 1)
        xt = torch.from_numpy(x).to(dev)
        logp = torch.log_softmax(h[ar[:, None], tpos - 1] @ W.float().T, -1)
        nll = (-logp.gather(-1, xt[ar[:, None], tpos][..., None]).squeeze(-1)).cpu().numpy()
        rl_np = rl.cpu().numpy()
        for j, r in enumerate(idx):
            nll_flat[offs[r + 1] - rl_np[j]:offs[r + 1]] = nll[j, :rl_np[j]]
        i += len(idx)
    res["nll"] = nll_flat
    return res, seq_len


def main(a):
    dev = torch.device("cuda")
    ck = torch.load(a.model, map_location=dev)
    model = TabLM(ModelConfig(**ck["model_cfg"])).to(dev).eval()
    model.load_state_dict(ck["model"])
    d = Path(a.data)
    tok_ck, tok_data = ck["tokenizer"]["id2tok"], json.load(open(d / "tokenizer.json"))["id2tok"]
    assert tok_ck == tok_data, "dataset must be encoded with the model's tokenizer"
    z = np.load(d / "ieee.npz")
    res, seq_len = extract(model, z["tokens"], z["offs"], z["doc"], a.hist, ck["model_cfg"]["max_len"])
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "emb.npz", **res)
    json.dump({"model": a.model, "data": a.data, "hist": a.hist, "mean_seq_len": float(seq_len.mean())},
              open(out / "meta.json", "w"))
    print("saved", out, "mean ctx tokens", seq_len.mean())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--hist", type=int, default=15)
    ap.add_argument("--out", required=True)
    main(ap.parse_args())
