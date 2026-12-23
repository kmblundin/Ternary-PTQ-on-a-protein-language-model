"""Ternary post-training quantization of linear layers.

Weights are mapped to {-1, 0, +1} with a per-group floating scale, so each
weight costs ~1.58 bits plus a small amount for the scales. This stands in for
Lightwave's SCTQ, which is not released; the methods here are the published
ones (TWN thresholding, BitNet b1.58 absmean rounding, and an MSE grid search
over the threshold), optionally with GPTQ-style error compensation.
"""

import torch
import torch.nn as nn


def _reshape_groups(w: torch.Tensor, group_size):
    """[out, in] -> [n_groups, group_size]. group_size None means per-output-channel."""
    out, inn = w.shape
    if group_size is None or group_size >= inn:
        return w.reshape(out, inn), (out, inn)
    g = group_size
    while inn % g:            # fall back to the largest divisor <= requested size
        g -= 1
    return w.reshape(out * inn // g, g), (out, inn)


def ternarize(w: torch.Tensor, group_size=128, method="search", n_grid=40):
    """Return a dequantized ternary approximation of w (same shape/dtype)."""
    orig_dtype = w.dtype
    w32 = w.float()
    g, shape = _reshape_groups(w32, group_size)
    absw = g.abs()

    if method == "absmean":
        # BitNet b1.58: scale by mean(|w|), round to nearest in {-1,0,1}
        scale = absw.mean(dim=1, keepdim=True).clamp_min(1e-8)
        q = torch.round(g / scale).clamp_(-1, 1)
        deq = q * scale

    elif method in ("twn", "search"):
        # Threshold delta splits zeros from +/-1; scale is the mean magnitude
        # of the surviving weights (the closed-form optimum given delta).
        def eval_delta(frac):
            delta = frac * absw.mean(dim=1, keepdim=True)
            mask = (absw > delta).float()
            cnt = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
            scale = (absw * mask).sum(dim=1, keepdim=True) / cnt
            q = torch.sign(g) * mask
            return q * scale

        if method == "twn":
            deq = eval_delta(0.7)
        else:
            best = None
            best_err = None
            for i in range(1, n_grid + 1):
                frac = 1.5 * i / n_grid  # delta/mean(|w|) in (0, 1.5]
                cand = eval_delta(frac)
                err = (cand - g).pow(2).sum(dim=1, keepdim=True)
                if best is None:
                    best, best_err = cand, err
                else:
                    take = (err < best_err)
                    best = torch.where(take, cand, best)
                    best_err = torch.where(take, err, best_err)
            deq = best
    else:
        raise ValueError(method)

    return deq.reshape(shape).to(orig_dtype)


@torch.no_grad()
def quantize_model(model, group_size=128, method="search",
                   skip_substrings=("lm_head", "embed", "contact", "decoder"),
                   verbose=False):
    """Ternarize every nn.Linear in `model` whose name avoids skip_substrings.

    Returns (n_layers_quantized, n_weights_quantized).
    """
    n_layers = 0
    n_weights = 0
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if any(s in name.lower() for s in skip_substrings):
            continue
        before = mod.weight.data
        mod.weight.data = ternarize(before, group_size=group_size, method=method)
        n_layers += 1
        n_weights += before.numel()
        if verbose:
            err = (mod.weight.data - before).pow(2).mean().sqrt() / before.pow(2).mean().sqrt()
            print(f"  {name:55s} {tuple(before.shape)}  rel-RMSE {err:.3f}")
    return n_layers, n_weights


def bits_per_weight(group_size, n_in):
    """Effective bits per weight including the fp16 group scales."""
    g = n_in if group_size is None else min(group_size, n_in)
    import math
    return math.log2(3) + 16.0 / g
