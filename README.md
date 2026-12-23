# Ternary PTQ on a protein language model

A small harness for measuring how much of ESM-2's performance survives weight
quantization, including ternary. It exists because the published ternary
recovery figures are all from general-purpose language models, and nobody had
measured where a protein language model lands.

Everything here runs on CPU. The full sweep over four checkpoints takes a few
hours on four cores.

```bash
pip install -r requirements.txt

# zero-shot variant effect prediction
python sweep.py --models facebook/esm2_t33_650M_UR50D \
                --quants none gptq4:128 gptq:128 gptqffn:128

# secondary structure probe
python ss.py --models facebook/esm2_t33_650M_UR50D --quants none gptq:128

python report.py
```

Both drivers append to `results.jsonl` / `ss_results.jsonl` and skip `(model, precision, dataset)`
combinations already recorded, so an interrupted run resumes by re-issuing the
same command.

## What is measured

**Zero-shot variant effect prediction** is the primary eval, and the harder of
the two. Ten deep mutational scanning studies from ProteinGym, scored by masked
marginals: mask the mutated position, run one forward pass, score the variant as
`log p(mutant) - log p(wild type)` from the output distribution at that
position. The metric is the signed Spearman correlation against the measured
experimental effect. Nothing is trained and there is no task head, so this is a
direct read of the model's output distribution and is unforgiving of
calibration damage.

Signed, not absolute: under ternary quantization several datasets come out
anti-correlated, and `abs()` would score that as skill.

**Secondary structure** is the softer eval. A linear probe is trained on frozen
final-layer hidden states and tested per-residue on CB513, three-state. The
probe is retrained for each precision, so it can adapt to quantization damage.
Majority-class accuracy is 43.8%. This measures whether information survives in
the representation, independently of the output head.

The two diverge sharply under ternary, which is the most interesting thing in
the results.

## Datasets

Pulled as parquet from the Hugging Face mirror `GleghornLab/ProteinGym_DMS`, at
`by_dms_id/<DMS_id>.parquet`. Rows are filtered to `num_mutations == 1` and
`is_indel == False`. The wild-type sequence is `target_seq`, the label is
`DMS_score` (higher is better), and `mutant` is a string like `A42G` whose
position is **1-based**.

| DMS_id | Assay type | Length | Single substitutions | Used |
| --- | --- | --- | --- | --- |
| BLAT_ECOLX_Stiffler_2015 | activity | 286 | 4,996 | 2,000 |
| CALM1_HUMAN_Weile_2017 | fitness | 149 | 1,813 | all |
| TRPC_THEMA_Chan_2017 | activity | 252 | 1,519 | all |
| SPG1_STRSG_Olson_2014 | binding | 448 | 1,045 | all |
| GRB2_HUMAN_Faure_2021 | binding | 217 | 1,034 | all |
| TPMT_HUMAN_Matreyek_2018 | expression | 245 | 3,648 | 2,000 |
| VKOR1_HUMAN_Chiasson_2020_abundance | expression | 163 | 2,695 | 2,000 |
| UBE4B_HUMAN_Tsuboyama_2023_3L1X | stability | 69 | 1,118 | all |
| RPC1_BP434_Tsuboyama_2023_1R69 | stability | 61 | 1,124 | all |
| NUSG_MYCTU_Tsuboyama_2023_2MI6 | stability | 55 | 1,019 | all |

Three are capped at 2,000 rows by `df.sample(2000, random_state=0)` after the
filter (pandas 2.x). Raise `--max-variants` to score everything; the full-precision
means move by well under a point.

## Quantization

`<method>:<group_size>`:

| String | What it does |
| --- | --- |
| `none` | full precision |
| `gptq:128` | ternary, symmetric grid, sequential GPTQ error compensation |
| `gptqffn:128` | the same, but only `intermediate.dense` and `output.dense`; attention left in FP32 |
| `gptqasym:128` | ternary with a per-row offset, fitted by alternating minimization |
| `gptqmix:128` | ternary inside, INT4 on the first and last encoder block |
| `gptq4:128`, `gptq2:128` | uniform affine INT4 / INT2, same GPTQ machinery |
| `absmean:128`, `twn:128`, `search:128` | round-to-nearest only, no error compensation |

Embeddings, the LM head and LayerNorms always stay in full precision.

`gptq.py` accumulates the input Hessian per linear layer over the calibration
set, Cholesky-inverts it, and quantizes column-wise, propagating each column's
residual into the columns not yet quantized. Blocks are processed in order with
activations regenerated from the already-quantized blocks below.

**Group sizes are not uniformly 128.** The code falls back to the largest
divisor of `in_features` that is at most 128:

| Checkpoint | d_model / d_ffn | Group at d_model | Group at d_ffn |
| --- | --- | --- | --- |
| 8M | 320 / 1280 | 80 | 128 |
| 35M | 480 / 1920 | 120 | 128 |
| 150M | 640 / 2560 | 128 | 128 |
| 650M | 1280 / 5120 | 128 | 128 |

One FP16 scale per group, so 1.58 + 16/group bits per quantized weight: 1.71
bits at group 128.

## Calibration

Eight wild-type sequences truncated to 512 residues, from ProteinGym studies
disjoint from the ten scored: `AMIE_PSEAE_Wrenbeck_2017`,
`DLG4_RAT_McLaughlin_2012`, `HIS7_YEAST_Pokusaeva_2019`,
`KKA2_KLEPN_Melnikov_2014`, `NUD15_HUMAN_Suiter_2020`, `SUMO1_HUMAN_Weile_2017`,
`TPK1_HUMAN_Weile_2017`, `UBC9_HUMAN_Weile_2017`. Unlabelled sequence only. This
is a very small calibration set and is an obvious thing to vary.

## Scaling up

To run a larger checkpoint on a GPU: pass `facebook/esm2_t36_3B_UR50D` or
`esm2_t48_15B_UR50D`, add `.cuda()` after `from_pretrained` in `sweep.build` and
`ss.build`, move the Hessian accumulation in `gptq.HessianCollector` to the GPU,
and raise `--batch-size` from the CPU-tuned 8.

Contact prediction is not implemented. It needs reference structures and ESM-2's
separately trained contact head, which is a different kind of measurement.

## Caveats

- The quantizer here is training-free. It has no distillation stage, which is
  where most of the recovery in recent ternary work comes from.
- The largest checkpoint tested is 650M. Published training-free ternary PTQ
  results do not go below 7B, and recovery improves with scale within them.
- There is no same-size text-model control, so these numbers cannot say whether
  protein models are more or less robust than text models.
- The two evals are read out asymmetrically: the probe retrains, the zero-shot
  scoring cannot.
