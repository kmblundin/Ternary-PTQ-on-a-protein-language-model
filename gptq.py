"""Sequential, Hessian-aware ternary quantization of ESM-2 (GPTQ-style).

Plain round-to-nearest ternary destroys a small model. The published methods
that get useful accuracy out of 1.58-bit weights all compensate for the
rounding error: when a weight column is rounded, the residual is pushed into
the columns that have not been quantized yet, weighted by the inverse Hessian
of the layer's own input activations. That is GPTQ (Frantar et al. 2023) with
a ternary grid instead of a uniform integer grid, which is the closest public
stand-in for Lightwave's SCTQ.

Quantization is done block by block: each encoder layer is quantized using
activations produced by the already-quantized layers below it, so the error
the lower layers introduce is visible to the layers above.
"""

import time

import torch
import torch.nn as nn

LINEAR_NAMES = [
    "attention.self.query", "attention.self.key", "attention.self.value",
    "attention.output.dense", "intermediate.dense", "output.dense",
]


def _first(x):
    return x[0] if isinstance(x, (tuple, list)) else x


def _get(module, dotted):
    for p in dotted.split("."):
        module = getattr(module, p)
    return module


def ternary_grid(w_block: torch.Tensor, n_grid: int = 40):
    """Best ternary (scale, threshold) per output row for one column group.

    w_block: [out, g]. Returns (scale [out,1], delta [out,1]).
    """
    absw = w_block.abs()
    mean = absw.mean(dim=1, keepdim=True).clamp_min(1e-9)
    best_s = torch.zeros_like(mean)
    best_d = torch.zeros_like(mean)
    best_e = torch.full_like(mean, float("inf"))
    for i in range(1, n_grid + 1):
        delta = (1.5 * i / n_grid) * mean
        mask = (absw > delta).float()
        cnt = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        scale = (absw * mask).sum(dim=1, keepdim=True) / cnt
        err = ((torch.sign(w_block) * mask * scale) - w_block).pow(2).sum(dim=1, keepdim=True)
        take = err < best_e
        best_e = torch.where(take, err, best_e)
        best_s = torch.where(take, scale, best_s)
        best_d = torch.where(take, delta, best_d)
    return best_s, best_d


def asym_ternary_grid(w_block: torch.Tensor, n_iter=10, n_grid=40):
    """Asymmetric ternary grid {-a+m, m, a+m} per output row (PT2-LLM's ATQ).

    Adding a row offset m makes the ternary grid far more expressive than
    {-a, 0, a}, and the fit is refined by alternating between solving (a, m) in
    closed form for a fixed assignment and re-rounding the assignment.
    Returns (a [out,1], m [out,1]).
    """
    n = w_block.shape[1]
    # initialise from the symmetric threshold search
    a, delta = ternary_grid(w_block, n_grid)
    m = torch.zeros_like(a)
    q = torch.sign(w_block) * (w_block.abs() > delta).to(w_block.dtype)
    for _ in range(n_iter):
        sq = q.sum(dim=1, keepdim=True)
        sw = w_block.sum(dim=1, keepdim=True)
        sqw = (q * w_block).sum(dim=1, keepdim=True)
        sqq = (q * q).sum(dim=1, keepdim=True)
        denom = (sqq - sq * sq / n)
        a_new = torch.where(denom.abs() > 1e-12,
                            (sqw - sq * sw / n) / denom.clamp_min(1e-12), a)
        a_new = a_new.clamp_min(1e-9)
        m_new = (sw - a_new * sq) / n
        q_new = torch.clamp(torch.round((w_block - m_new) / a_new), -1, 1)
        if torch.equal(q_new, q):
            a, m = a_new, m_new
            break
        a, m, q = a_new, m_new, q_new
    return a, m


def uniform_grid(w_block: torch.Tensor, nbits: int):
    """Asymmetric min-max uniform grid per output row. Returns (scale, zero)."""
    maxq = 2 ** nbits - 1
    lo = w_block.min(dim=1, keepdim=True).values.clamp_max(0)
    hi = w_block.max(dim=1, keepdim=True).values.clamp_min(0)
    scale = ((hi - lo) / maxq).clamp_min(1e-9)
    zero = torch.round(-lo / scale)
    return scale, zero


def quantize_col(w_col, a, b, nbits=None):
    """nbits None: symmetric ternary (a=scale, b=threshold).
    nbits "asym": asymmetric ternary (a=scale, b=offset).
    int nbits: uniform affine grid (a=scale, b=zero)."""
    if nbits == "asym":
        s, m = a.squeeze(1), b.squeeze(1)
        return s * torch.clamp(torch.round((w_col - m) / s), -1, 1) + m
    if nbits is None:
        return torch.sign(w_col) * (w_col.abs() > b.squeeze(1)).to(w_col.dtype) * a.squeeze(1)
    s, z = a.squeeze(1), b.squeeze(1)
    maxq = 2 ** nbits - 1
    q = torch.clamp(torch.round(w_col / s) + z, 0, maxq)
    return s * (q - z)


@torch.no_grad()
def gptq_quantize_linear(layer: nn.Linear, H: torch.Tensor, group_size=128,
                         percdamp=0.01, blocksize=128, nbits=None):
    W = layer.weight.data.clone().float()      # [out, in]
    out_f, in_f = W.shape

    dead = torch.diag(H) == 0
    H[dead, dead] = 1.0
    W[:, dead] = 0.0

    damp = percdamp * torch.mean(torch.diag(H))
    H[range(in_f), range(in_f)] += damp
    # Hinv = upper-Cholesky of H^-1, the GPTQ update matrix
    L = torch.linalg.cholesky(H)
    Hinv = torch.cholesky_inverse(L)
    Hinv = torch.linalg.cholesky(Hinv, upper=True)

    Q = torch.zeros_like(W)
    gs = in_f if group_size is None else min(group_size, in_f)
    scale = delta = None

    for i0 in range(0, in_f, blocksize):
        i1 = min(i0 + blocksize, in_f)
        W1 = W[:, i0:i1].clone()
        Q1 = torch.zeros_like(W1)
        E1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i0:i1, i0:i1]

        for j in range(i1 - i0):
            col = i0 + j
            if col % gs == 0:
                # fit the ternary grid on the group as it stands right now
                hi = min(col + gs, in_f)
                if hi <= i1:
                    src = W1[:, j:j + (hi - col)]
                else:
                    src = torch.cat([W1[:, j:], W[:, i1:hi]], dim=1)
                if nbits is None:
                    scale, delta = ternary_grid(src)
                elif nbits == "asym":
                    scale, delta = asym_ternary_grid(src)
                else:
                    scale, delta = uniform_grid(src, nbits)

            w = W1[:, j]
            q = quantize_col(w, scale, delta, nbits)
            Q1[:, j] = q
            d = Hinv1[j, j]
            err = (w - q) / d
            W1[:, j:] -= err.unsqueeze(1) * Hinv1[j, j:].unsqueeze(0)
            E1[:, j] = err

        Q[:, i0:i1] = Q1
        W[:, i1:] -= E1 @ Hinv[i0:i1, i1:]

    layer.weight.data = Q.to(layer.weight.dtype)
    rel = (Q - layer.weight.data.float()).abs().sum()  # 0 by construction
    return float(rel)


class HessianCollector:
    def __init__(self, linears):
        self.H = {name: None for name in linears}
        self.n = {name: 0 for name in linears}
        self.handles = []
        for name, mod in linears.items():
            self.handles.append(mod.register_forward_pre_hook(self._mk(name)))

    def _mk(self, name):
        def hook(_mod, args):
            x = args[0].detach().float()
            x = x.reshape(-1, x.shape[-1])
            h = x.t() @ x
            if self.H[name] is None:
                self.H[name] = h
            else:
                self.H[name] += h
            self.n[name] += x.shape[0]
        return hook

    def close(self):
        for h in self.handles:
            h.remove()


@torch.no_grad()
def quantize_esm(model, calib_ids, group_size=128, verbose=True, nbits=None,
                 outer_nbits=None, n_outer=0, ffn_only=False):
    """calib_ids: list of [1, L] input_id tensors (no padding, batch of one)."""
    esm = model.esm
    layers = esm.encoder.layer

    # embeddings (and rotary cos/sin) for every calibration sequence
    hiddens, rots = [], []
    for ids in calib_ids:
        emb = esm.embeddings(input_ids=ids)
        pos = torch.arange(emb.shape[1]).unsqueeze(0)
        hiddens.append(emb)
        rots.append(esm.rotary_emb(emb, pos) if esm.rotary_emb is not None else None)

    total = 0
    for li, layer in enumerate(layers):
        t0 = time.time()
        names = ([n for n in LINEAR_NAMES if n.endswith('intermediate.dense')
                  or n == 'output.dense'] if ffn_only else LINEAR_NAMES)
        linears = {n: _get(layer, n) for n in names}
        coll = HessianCollector(linears)
        for h, r in zip(hiddens, rots):
            layer(h, position_embeddings=r)
        coll.close()

        # optionally keep the outermost encoder layers at a coarser-but-finer
        # grid than ternary; mixed precision is standard practice because the
        # first and last blocks carry disproportionate error
        is_outer = n_outer and (li < n_outer or li >= len(layers) - n_outer)
        bits_here = outer_nbits if is_outer else nbits
        for name, mod in linears.items():
            gptq_quantize_linear(mod, coll.H[name], group_size=group_size,
                                 nbits=bits_here)
            total += mod.weight.numel()
        del coll

        # recompute hidden states with the now-quantized layer
        hiddens = [_first(layer(h, position_embeddings=r))
                   for h, r in zip(hiddens, rots)]
        if verbose:
            print(f"  layer {li:2d} quantized ({time.time()-t0:.1f}s)", flush=True)
    return total
