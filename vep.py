"""Zero-shot variant effect prediction with ESM-2, masked-marginals scoring.

For each mutated position we mask that position and read the model's
distribution over amino acids, scoring a variant as
    log p(mutant aa | masked context) - log p(wild-type aa | masked context).
Correlation (Spearman) with the measured DMS score is the metric.
This is the standard ESM protocol (Meier et al. 2021).
"""

import argparse
import json
import os
import time

import pandas as pd
import torch
from scipy.stats import spearmanr
from transformers import AutoTokenizer, AutoModelForMaskedLM

import tern

HF_DMS = ("https://huggingface.co/datasets/GleghornLab/ProteinGym_DMS/"
          "resolve/main/by_dms_id/{}.parquet")
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def load_assay(dms_id, max_variants=None, seed=0):
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, dms_id + ".parquet")
    if not os.path.exists(path):
        pd.read_parquet(HF_DMS.format(dms_id)).to_parquet(path)
    df = pd.read_parquet(path)
    df = df[(df.num_mutations == 1) & (~df.is_indel)].copy()
    if max_variants and len(df) > max_variants:
        df = df.sample(max_variants, random_state=seed)
    wt = df.target_seq.iloc[0]
    return df.reset_index(drop=True), wt


CALIB_ASSAYS = [  # wild-type sequences used only for quantization calibration
    "AMIE_PSEAE_Wrenbeck_2017", "DLG4_RAT_McLaughlin_2012",
    "HIS7_YEAST_Pokusaeva_2019", "KKA2_KLEPN_Melnikov_2014",
    "MTH3_HAEAESTABILIZED_Rocklin_2017", "NUD15_HUMAN_Suiter_2020",
    "SUMO1_HUMAN_Weile_2017", "TPK1_HUMAN_Weile_2017",
    "UBC9_HUMAN_Weile_2017", "YAP1_HUMAN_Araya_2012",
    "RASH_HUMAN_Bandaru_2017", "F7YBW8_MESOW_Aakre_2015",
]


def calib_sequences(n):
    """Wild-type sequences from held-out assays, truncated for speed."""
    seqs = []
    for a in CALIB_ASSAYS:
        if len(seqs) >= n:
            break
        try:
            _, wt = load_assay(a, max_variants=1)
        except Exception as e:                      # assay id not in this mirror
            print(f"  [calib] skip {a}: {type(e).__name__}")
            continue
        seqs.append(wt[:512])
    if not seqs:
        raise RuntimeError("no calibration sequences available")
    return seqs


@torch.no_grad()
def masked_marginals(model, tok, wt, positions, batch_size=8, window=1022):
    """positions: 0-based indices into wt. Returns {pos: logprob vector over vocab}."""
    enc = tok(wt, return_tensors="pt")
    ids = enc["input_ids"]          # [1, L+2] with <cls> ... <eos>
    offset = 1                      # token index of wt[0]
    out = {}
    positions = sorted(positions)
    for i in range(0, len(positions), batch_size):
        chunk = positions[i:i + batch_size]
        batch = ids.repeat(len(chunk), 1).clone()
        for row, p in enumerate(chunk):
            batch[row, p + offset] = tok.mask_token_id
        logits = model(input_ids=batch,
                       attention_mask=torch.ones_like(batch)).logits
        lp = torch.log_softmax(logits.float(), dim=-1)
        for row, p in enumerate(chunk):
            out[p] = lp[row, p + offset].clone()
    return out


def score_assay(model, tok, df, wt, batch_size=8):
    muts = df.mutant.tolist()
    parsed = []
    for m in muts:
        frm, pos, to = m[0], int(m[1:-1]), m[-1]
        parsed.append((frm, pos - 1, to))      # ProteinGym positions are 1-based
    positions = {p for _, p, _ in parsed}
    # sanity: wild-type letters must match the reference sequence
    bad = [(f, p, wt[p]) for f, p, _ in parsed if p >= len(wt) or wt[p] != f]
    if bad:
        raise ValueError(f"wild-type mismatch, e.g. {bad[:3]}")
    lps = masked_marginals(model, tok, wt, positions, batch_size)
    scores = []
    for frm, p, to in parsed:
        v = lps[p]
        scores.append((v[tok.convert_tokens_to_ids(to)]
                       - v[tok.convert_tokens_to_ids(frm)]).item())
    # signed Spearman, matching the ProteinGym convention; taking |rho|
    # would turn a quantized model's anti-correlation into apparent skill
    rho = spearmanr(scores, df.DMS_score.values).statistic
    return rho, scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="facebook/esm2_t12_35M_UR50D")
    ap.add_argument("--assays", nargs="+", required=True)
    ap.add_argument("--max-variants", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--quant", default="none",
                    help="none | <method>:<group_size>, e.g. search:128, absmean:none")
    ap.add_argument("--calib", type=int, default=8)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForMaskedLM.from_pretrained(args.model)
    model.eval()

    label = args.quant
    if args.quant != "none":
        method, gs = args.quant.split(":")
        gs = None if gs == "none" else int(gs)
        t0 = time.time()
        if method.startswith("gptq"):
            import gptq
            nbits = None if method == "gptq" else int(method[4:])
            ids = [tok(s, return_tensors="pt")["input_ids"]
                   for s in calib_sequences(args.calib)]
            n_w = gptq.quantize_esm(model, ids, group_size=gs, nbits=nbits,
                                    verbose=False)
            print(f"[quant] {method} group={gs}: {n_w/1e6:.1f}M weights, "
                  f"{len(ids)} calibration sequences, {time.time()-t0:.1f}s")
        else:
            n_lay, n_w = tern.quantize_model(model, group_size=gs, method=method)
            print(f"[quant] {method} group={gs}: {n_lay} linear layers, "
                  f"{n_w/1e6:.1f}M weights, {time.time()-t0:.1f}s")

    results = {}
    for a in args.assays:
        t0 = time.time()
        df, wt = load_assay(a, args.max_variants)
        rho, _ = score_assay(model, tok, df, wt, args.batch_size)
        results[a] = {"spearman": rho, "n": len(df), "len": len(wt),
                      "secs": round(time.time() - t0, 1)}
        print(f"{a:42s} n={len(df):6d} L={len(wt):5d} "
              f"rho={rho:.4f}  ({time.time()-t0:.0f}s)", flush=True)

    payload = {"model": args.model, "quant": label, "results": results}
    if args.out:
        with open(args.out, "w") as f:
            json.dump(payload, f, indent=2)


if __name__ == "__main__":
    main()
