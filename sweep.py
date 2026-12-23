"""Sweep ESM-2 checkpoints x weight precisions over a panel of DMS assays.

Writes one JSON line per (model, quant, assay) to results.jsonl so partial
runs are still usable.
"""

import argparse
import json
import os
import time

import torch
from transformers import AutoTokenizer, AutoModelForMaskedLM

import tern
import vep

# selection_type is ProteinGym's own label for what the assay measured
PANEL = [
    ("BLAT_ECOLX_Stiffler_2015", "activity"),
    ("CALM1_HUMAN_Weile_2017", "fitness"),
    ("TRPC_THEMA_Chan_2017", "activity"),
    ("SPG1_STRSG_Olson_2014", "binding"),
    ("GRB2_HUMAN_Faure_2021", "binding"),
    ("TPMT_HUMAN_Matreyek_2018", "expression"),
    ("VKOR1_HUMAN_Chiasson_2020_abundance", "expression"),
    ("UBE4B_HUMAN_Tsuboyama_2023_3L1X", "stability"),
    ("RPC1_BP434_Tsuboyama_2023_1R69", "stability"),
    ("NUSG_MYCTU_Tsuboyama_2023_2MI6", "stability"),
]

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.jsonl")


def build(model_name, quant, calib_n, tok):
    model = AutoModelForMaskedLM.from_pretrained(model_name)
    model.eval()
    if quant == "none":
        return model, 0.0
    t0 = time.time()
    method, gs = quant.split(":")
    gs = None if gs == "none" else int(gs)
    if method.startswith("gptq"):
        import gptq
        outer_nbits, n_outer, ffn_only = None, 0, False
        if method == "gptqmix":          # ternary inside, 4-bit outermost block
            nbits, outer_nbits, n_outer = None, 4, 1
        elif method == "gptqasym":       # PT2-LLM style asymmetric ternary
            nbits = "asym"
        elif method == "gptqasymmix":
            nbits, outer_nbits, n_outer = "asym", 4, 1
        elif method == "gptqffn":        # ternary on FFN only, attention left fp32
            nbits, ffn_only = None, True
        else:
            nbits = None if method == "gptq" else int(method[4:])
        ids = [tok(s, return_tensors="pt")["input_ids"]
               for s in vep.calib_sequences(calib_n)]
        gptq.quantize_esm(model, ids, group_size=gs, nbits=nbits, verbose=False,
                          outer_nbits=outer_nbits, n_outer=n_outer,
                          ffn_only=ffn_only)
    else:
        tern.quantize_model(model, group_size=gs, method=method)
    return model, round(time.time() - t0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--quants", nargs="+", required=True)
    ap.add_argument("--assays", nargs="*", default=None)
    ap.add_argument("--max-variants", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--calib", type=int, default=8)
    args = ap.parse_args()

    panel = PANEL if not args.assays else [(a, "?") for a in args.assays]

    done = set()
    if os.path.exists(OUT):
        for line in open(OUT):
            r = json.loads(line)
            done.add((r["model"], r["quant"], r["assay"]))

    for model_name in args.models:
        tok = AutoTokenizer.from_pretrained(model_name)
        short = model_name.split("/")[-1]
        for quant in args.quants:
            todo = [(a, s) for a, s in panel if (short, quant, a) not in done]
            if not todo:
                continue
            model, qsecs = build(model_name, quant, args.calib, tok)
            print(f"== {short} {quant} (quantized in {qsecs}s)", flush=True)
            for assay, sel in todo:
                t0 = time.time()
                try:
                    df, wt = vep.load_assay(assay, args.max_variants)
                    rho, _ = vep.score_assay(model, tok, df, wt, args.batch_size)
                except Exception as e:
                    print(f"  {assay}: FAILED {type(e).__name__}: {e}", flush=True)
                    continue
                rec = {"model": short, "quant": quant, "assay": assay,
                       "selection": sel, "spearman": round(rho, 4),
                       "n": len(df), "len": len(wt),
                       "quant_secs": qsecs, "eval_secs": round(time.time() - t0, 1)}
                with open(OUT, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"  {assay:40s} rho={rho:.4f}  ({rec['eval_secs']}s)", flush=True)
            del model


if __name__ == "__main__":
    main()
