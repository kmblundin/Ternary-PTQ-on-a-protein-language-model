"""Aggregate results.jsonl / ss_results.jsonl into recovery tables."""

import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SIZES = {"esm2_t6_8M_UR50D": 8, "esm2_t12_35M_UR50D": 35,
         "esm2_t30_150M_UR50D": 150, "esm2_t33_650M_UR50D": 650}
NICE = {"none": "full precision (fp32)", "gptq4:128": "4-bit",
        "gptq2:128": "2-bit", "gptq:128": "ternary (group 128)",
        "gptq:32": "ternary (group 32)", "gptq:none": "ternary (per-channel)",
        "gptqmix:128": "ternary + 4-bit outer blocks"}


def load():
    p = os.path.join(HERE, "results.jsonl")
    d = pd.DataFrame([json.loads(l) for l in open(p)])
    d["params_M"] = d.model.map(SIZES)
    return d


def recovery_table(d, quants=("gptq4:128", "gptq2:128", "gptq:128")):
    """Recovery = mean(quantized Spearman) / mean(fp32 Spearman) over the panel,
    computed only over assays measured at both precisions."""
    rows = []
    for model, g in d.groupby("model"):
        base = g[g["quant"] == "none"].set_index("assay").spearman
        row = {"model": model, "params_M": SIZES.get(model),
               "fp32_mean_rho": round(base.mean(), 3), "n_assays": len(base)}
        for q in quants:
            qs = g[g["quant"] == q].set_index("assay").spearman
            common = base.index.intersection(qs.index)
            row[NICE.get(q, q)] = (round(100 * qs[common].mean()
                                         / base[common].mean(), 1)
                                   if len(common) else None)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("params_M")


def by_selection(d, model, quant):
    g = d[d.model == model]
    base = g[g["quant"] == "none"].set_index("assay")
    qs = g[g["quant"] == quant].set_index("assay").spearman
    out = base.copy()
    out["q_rho"] = qs
    out["recovery_pct"] = (100 * out.q_rho / out.spearman).round(1)
    return out[["selection", "len", "n", "spearman", "q_rho", "recovery_pct"]]


if __name__ == "__main__":
    d = load()
    pd.set_option("display.width", 200)
    print("=== recovery as % of full-precision performance "
          "(mean Spearman over the assay panel)\n")
    print(recovery_table(d).to_string(index=False))
    print("\n=== all ternary variants, 35M\n")
    print(recovery_table(d[d.model.str.contains("35M")],
                         quants=[q for q in NICE if q != "none"]).to_string(index=False))
    for model in sys.argv[1:]:
        print(f"\n=== per-assay, {model}, ternary group 128\n")
        print(by_selection(d, model, "gptq:128").to_string())
