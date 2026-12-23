# Ternary PTQ on a protein language model: a first pass, and a request

Training-free ternary PTQ over all linears leaves ESM-2 with no usable
zero-shot variant scoring at any checkpoint from 8M to 650M: signed Spearman
recovery runs between -4 and +6 percent, while INT4 holds 98 percent.
Restricting the ternary scope to the FFN, which is the dense analogue of an
expert-only scope, gives 16, 28, 38 and 61 percent at 8M, 35M, 150M and 650M,
rising monotonically and not yet flattening. Linear probes on the all-linear
ternary models still retain about 80 percent of FP32 probe accuracy, so the
representations survive where the output distribution does not. None of this
separates "protein models are fragile" from "small dense models are fragile"
from "the quantizer is too weak", and with no distillation stage the quantizer
here is much weaker than SCTQ. The request at the end is that SCTQ be run on
ESM-2 650M or 3B against these baselines.

Protocol, dataset ids, group sizes and per-dataset baselines are in
[README.md](README.md). Raw per-run numbers are in `results.jsonl`,
`ss_results.jsonl` and `summary.csv`.

## Why this exists

Daniel Tan raised the question of whether ternary quantization has applications
in biology, and specifically whether biological sequence models might sit
higher on the recovery curve than general language models do. The argument for
it is that these models spend most of their capacity on learned structural
regularity rather than on a long tail of memorized facts, and quantization
error is thought to hurt memorized specifics most. Nobody had measured it, so
this is a first pass, run on CPU.

**The model, in terms that need no biology.** ESM-2 is an open encoder-only
masked language model, BERT-style, from Meta. It is trained with masked-token
prediction on a corpus of protein sequences. A protein sequence is a string
over a 20-token alphabet, so the vocabulary is 33 tokens including specials,
sequence lengths run to a few hundred, and the architecture is otherwise an
ordinary pre-norm transformer with rotary embeddings. Checkpoints run 8M, 35M,
150M, 650M, 3B and 15B parameters, all weights published in FP32. It is dense,
not MoE.

The practical interest is that this model class is run in large inference
sweeps: scoring every single-token substitution across a sequence, or ranking
very large candidate libraries. Those workloads are throughput-bound rather
than reasoning-bound.

## Evals

Two evals, chosen because they stress different parts of the model.

**Zero-shot variant scoring (the hard one).** The field's standard zero-shot
benchmark, ProteinGym. Each item is a single-token substitution at a known
position in a known sequence, with a continuous experimental label attached.
Scoring is masked-marginal: mask the position, read the output distribution,
score the item as `log p(mutant token) - log p(original token)`. The metric is
signed Spearman correlation against the experimental labels, across 10 datasets
of up to 2,000 items each. No training, no head, no adaptation of any kind.
This is a pure read of the model's output distribution and is unforgiving of
calibration damage.

**Linear probe on representations (the easy one).** Three-way per-token
classification of local structural state from the final hidden states, trained
with a single linear layer on 1,200 sequences and tested on a standard held-out
set. The probe is retrained for each precision, so it can adapt to quantization
damage. Majority-class accuracy is 43.8 percent. This measures whether the
information survives in the representation, independent of the output head.

The gap between the two is the interesting part of the result, so the asymmetry
in how they are read out matters and is flagged again under limitations.

## Quantizer, and how far it is from SCTQ

Sequential GPTQ with a ternary codebook. Per linear layer, accumulate the input
Hessian over a calibration set, Cholesky-invert, then quantize column-wise,
propagating each column's residual into the not-yet-quantized columns. The
codebook is fitted per group of 128 input channels with one FP16 scale, so
1.58 + 16/128 = 1.71 bits per quantized weight. Layers are processed block by
block, with activations regenerated from the already-quantized blocks below, so
accumulated error is visible going up. Calibration is 8 held-out sequences,
which is small.

Six codebook fits were tried at 35M to check that the collapse is not an
artifact of a bad grid: symmetric threshold search, per-channel versus
group-128 versus group-32 scales, an asymmetric grid with a per-row offset
fitted by alternating minimization in the style of PT²-LLM, a mixed scheme
holding the first and last block at INT4, and plain RTN as a floor. They land
between -3 and 18 percent. The choice of grid is not what is failing.

**Where this is weaker than SCTQ, which is the main reason to read the results
sceptically.** SCTQ has three stages and only the first is a rounding step.
Stage two trains layers to match the original model's intermediate activations,
and stage three tunes the whole quantized model against the original's
next-token distribution. This run has only the equivalent of stage one, plus
Hessian-aware error propagation. There is no distillation anywhere in it, and
distillation is where SCTQ's recovery appears to come from. The honest
description is that this is a training-free baseline, not an approximation of
SCTQ.

Two other differences worth naming. SCTQ quantizes MoE expert weights only,
about 95 percent of parameters, holding attention, router, embeddings and head
in BF16, at 2.125 bits per expert weight. ESM-2 is dense, so there are no
experts; by default this run quantized all attention and FFN projections,
holding embeddings and the output head in FP32, at 1.71 bits. Scope turns out
to matter a great deal, which is in the results. And SCTQ's calibration mix is
large and task-targeted, including model-generated transcripts; this is eight
sequences of unlabelled protein.

## Results

| Checkpoint | FP32 mean rho | INT4 | INT2 | ternary, all linears | ternary, FFN only |
| --- | --- | --- | --- | --- | --- |
| 8M | 0.368 | 89% | 12% | -4% | 16% |
| 35M | 0.480 | 92% | 0% | 6% | 28% |
| 150M | 0.526 | 99% | 7% | 1% | 38% |
| 650M | 0.522 | 98% | not run | 3% | 61% |

**INT4 is nearly free and behaves normally.** 89 percent at 8M rising to 98
percent at 650M, the usual pattern of larger models absorbing rounding better.
This is also the control that says the harness is sound: FP32 ESM-2 650M scores
0.730 Spearman on BLAT_ECOLX_Stiffler_2015, matching the published figure, and
a quantizer that gets 98 percent at INT4 is not broken when it gets nothing at
ternary.

**Ternary over all linears produces nothing usable, at any size.** Between -4
and +6 percent, with no trend across an 80-fold range. Three of the ten
datasets come out anti-correlated. Six codebook variants at 35M all land in the
same band, so the choice of grid is not what decides this.

**Restricting the ternary scope to the FFN changes the picture.** Holding
attention projections in FP32 and ternarizing only the two FFN matrices gives
16 percent at 8M, 28 percent at 35M, 38 percent at 150M and 61 percent at 650M.
That is both far higher and, unlike the all-linear line, cleanly monotonic in
model size with no sign of flattening at the top end. This is the result most
worth checking: it suggests the attention projections are where ternary damage
concentrates in this architecture, and that whatever is limiting recovery is
still loosening at 650M.

**Representations survive much better than the output distribution.** Linear
probes on the all-linear ternary models retain 79, 78 and 80 percent of FP32
probe accuracy at 8M, 35M and 150M, against a 43.8 percent majority-class
floor, while zero-shot scoring on the same checkpoints retains essentially
nothing. Read with the caveat that the probe retrains and the zero-shot eval
cannot, this still suggests ternary ESM-2 is usable as a frozen feature
extractor behind a trained head and unusable for direct ranking.

For reference, INT2 with an asymmetric uniform grid lands at 0 to 12 percent,
in the same band as all-linear ternary, which is the expected ordering for a
codebook that is strictly more expressive but still far too coarse here.

## Limitations

Stated bluntly, because they are large enough that no biology conclusion should
be drawn from this.

1. **The quantizer has no distillation.** This is the big one. SCTQ's stage two
   and stage three have no counterpart here, and SCTQ's own numbers suggest
   that is where most of the recovery comes from.
2. **Every checkpoint tested is sub-1B.** 650M is the largest that runs on CPU.
   The published literature on training-free ternary PTQ does not go below 7B,
   and within it recovery improves with scale: PT²-LLM reports roughly 73
   percent on LLaMA-7B and 81 percent on 65B. A reasonable prior is that sub-1B
   dense models are simply fragile, protein or otherwise, and nobody had
   checked because nobody ships ternary at that size.
3. **The text-side control is missing.** The claim at issue is comparative, and
   the same quantizer has not been run on a similarly sized text model. Without
   that, there is no baseline to say protein models did worse than.
4. **Calibration is 8 sequences**, unlabelled, drawn from held-out proteins.
5. **The two evals are read out asymmetrically.** The probe retrains and can
   absorb damage; the zero-shot scoring cannot. Some of the gap between 80
   percent and nothing is that, not a difference in what survived. It is not
   removable, since having no trained readout is the definition of the
   zero-shot eval.
6. **Contact prediction is not included.** It needs the separately trained
   contact head, so it is a different kind of measurement.
7. **Small-sample effects in the breakdowns.** Two or three datasets per
   category.

An earlier version of these numbers reported the absolute value of the Spearman
correlation, which turned genuine anti-correlation into apparent skill on three
datasets. Everything above is from a full re-run with signed correlations.

## The request

**Run SCTQ on ESM-2 650M or 3B and score it on the same 10 ProteinGym
datasets.** The FP32 baselines in [README.md](README.md) give a direct
comparison, and the eval is a short script: masked-marginal scoring and a
Spearman correlation, no training, no head. An expert-only scope maps onto
FFN-only here, so the 61 percent at 650M is the number to beat.

What each outcome would decide:

| Result on 650M FFN-only | What it means |
| --- | --- |
| SCTQ reaches 85 percent or more | Distillation closes it, protein models are a good ternary target, and the screening workload is live |
| SCTQ lands near 60 to 80 percent | Distillation adds little over scope alone, the ceiling is real, and the question becomes which biology workloads tolerate it |
| SCTQ stays below 60 percent | Either dense models at this size are the problem, or zero-shot likelihood scoring is a readout ternary cannot support |

The third outcome is still worth having, because it is the one that stops
people spending money on this.

Two things that would make this more interesting. First, small ternary
domain-expert models are a natural next step, and protein language models are
an unusually clean test case for that: a narrow domain, a fixed 20-token
alphabet, public checkpoints at six sizes, and an established zero-shot
benchmark with no prompt-format confounds. Second, the FFN-versus-attention
scope effect here is large and rises with scale, which may be worth a look on a
dense text model of similar size, where the text-side control this run is
missing would come for free.

Everything above runs on CPU in a few hours; nothing here required a GPU.
