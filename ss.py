"""3-state secondary structure prediction from frozen ESM-2 embeddings.

A linear probe is trained on the model's own last-layer residue embeddings and
evaluated per-residue on CB513. The probe is retrained for each precision, so
what is measured is whether the *representation* still carries the information,
not whether an old probe's coordinates still line up. Chance is ~38% (all-coil).
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForMaskedLM

import tern
import vep

BASE = ("https://huggingface.co/datasets/proteinea/secondary_structure_prediction/"
        "resolve/main/{}.csv")
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
CLASSES = {"H": 0, "E": 1, "C": 2}
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ss_results.jsonl")


def load_split(name, n=None, max_len=400, seed=0):
    os.makedirs(CACHE, exist_ok=True)
    p = os.path.join(CACHE, f"ss_{name}.parquet")
    if not os.path.exists(p):
        pd.read_csv(BASE.format(name)).to_parquet(p)
    df = pd.read_parquet(p)
    df = df[df.input.str.len() <= max_len]
    df = df[df.input.str.len() == df.dssp3.str.len()]
    if n and len(df) > n:
        df = df.sample(n, random_state=seed)
    return df.reset_index(drop=True)


@torch.no_grad()
def embed(model, tok, seqs, batch_size=4):
    """Returns (X [n_residues, d], index list of (seq_i, pos))."""
    feats, idx = [], []
    for i in range(0, len(seqs), batch_size):
        chunk = seqs[i:i + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True)
        h = model.esm(input_ids=enc["input_ids"],
                      attention_mask=enc["attention_mask"]).last_hidden_state
        for r, s in enumerate(chunk):
            feats.append(h[r, 1:len(s) + 1].float().numpy())
            idx.extend((i + r, p) for p in range(len(s)))
    return np.concatenate(feats, 0), idx


def labels_for(df):
    return np.array([CLASSES.get(c, 2) for s in df.dssp3 for c in s])


def train_probe(X, y, epochs=12, lr=0.02, wd=1e-4, seed=0):
    torch.manual_seed(seed)
    mu, sd = X.mean(0, keepdims=True), X.std(0, keepdims=True) + 1e-6
    Xt = torch.from_numpy((X - mu) / sd).float()
    yt = torch.from_numpy(y).long()
    lin = torch.nn.Linear(Xt.shape[1], 3)
    opt = torch.optim.AdamW(lin.parameters(), lr=lr, weight_decay=wd)
    n = len(Xt)
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, 4096):
            b = perm[i:i + 4096]
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(lin(Xt[b]), yt[b])
            loss.backward()
            opt.step()
    return lin, mu, sd


def evaluate(lin, mu, sd, X, y):
    Xt = torch.from_numpy((X - mu) / sd).float()
    with torch.no_grad():
        pred = lin(Xt).argmax(1).numpy()
    return float((pred == y).mean())


def build(model_name, quant, calib_n, tok):
    model = AutoModelForMaskedLM.from_pretrained(model_name)
    model.eval()
    if quant == "none":
        return model
    method, gs = quant.split(":")
    gs = None if gs == "none" else int(gs)
    if method.startswith("gptq"):
        import gptq
        nbits = None if method == "gptq" else int(method[4:])
        ids = [tok(s, return_tensors="pt")["input_ids"]
               for s in vep.calib_sequences(calib_n)]
        gptq.quantize_esm(model, ids, group_size=gs, nbits=nbits, verbose=False)
    else:
        tern.quantize_model(model, group_size=gs, method=method)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--quants", nargs="+", required=True)
    ap.add_argument("--n-train", type=int, default=1200)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--calib", type=int, default=8)
    args = ap.parse_args()

    tr = load_split("training_hhblits", args.n_train)
    te = load_split("CB513")
    ytr, yte = labels_for(tr), labels_for(te)
    print(f"train residues {len(ytr)}, test residues {len(yte)}, "
          f"majority-class baseline {max(np.bincount(yte))/len(yte):.3f}",
          flush=True)

    done = set()
    if os.path.exists(OUT):
        for line in open(OUT):
            r = json.loads(line)
            done.add((r["model"], r["quant"]))

    for model_name in args.models:
        tok = AutoTokenizer.from_pretrained(model_name)
        short = model_name.split("/")[-1]
        for quant in args.quants:
            if (short, quant) in done:
                continue
            t0 = time.time()
            model = build(model_name, quant, args.calib, tok)
            Xtr, _ = embed(model, tok, tr.input.tolist(), args.batch_size)
            Xte, _ = embed(model, tok, te.input.tolist(), args.batch_size)
            lin, mu, sd = train_probe(Xtr, ytr)
            acc = evaluate(lin, mu, sd, Xte, yte)
            rec = {"model": short, "quant": quant, "task": "ss3",
                   "accuracy": round(acc, 4), "secs": round(time.time() - t0, 1)}
            with open(OUT, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"{short:22s} {quant:12s} acc={acc:.4f} "
                  f"({rec['secs']}s)", flush=True)
            del model


if __name__ == "__main__":
    main()
