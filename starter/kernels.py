"""GPU routing for the competition 8-way tensor parallel model."""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _gate(X, W, Idx, Out, D: tl.constexpr, I: tl.constexpr,
          E: tl.constexpr, BLOCK: tl.constexpr):
    route = tl.program_id(1)
    expert = tl.load(Idx + route)
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    k = tl.arange(0, 1024)
    # Each program computes a few FFN rows of one selected expert.
    a = tl.full((BLOCK, 1024), 0., tl.float32)
    b = tl.full((BLOCK, 1024), 0., tl.float32)
    for j in tl.static_range(D // 1024):
        col = 1024 * j + k
        x = tl.load(X + route // E * D + col).to(tl.float32)
        ptr = W + (expert * (2 * I) + row[:, None]) * D + col[None, :]
        a += tl.load(ptr).to(tl.float32) * x[None, :]
        b += tl.load(ptr + I * D).to(tl.float32) * x[None, :]
    gate = tl.sum(a, 1).to(tl.bfloat16).to(tl.float32)
    up = tl.sum(b, 1).to(tl.bfloat16).to(tl.float32)
    activated = (gate * tl.sigmoid(gate)).to(tl.bfloat16).to(tl.float32)
    tl.store(Out + route * I + row, activated * up)


@triton.jit
def _down(X, W, Idx, Mix, Out, D: tl.constexpr, I: tl.constexpr,
          E: tl.constexpr, BLOCK: tl.constexpr):
    t = tl.program_id(1)
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    off = t * E + tl.arange(0, E)
    ids = tl.load(Idx + off)
    mix = tl.load(Mix + off)
    k = tl.arange(0, 64)
    acc = tl.full((E, BLOCK, 64), 0., tl.float32)
    for j in tl.static_range(I // 64):
        col = k + j * 64
        x = tl.load(X + off[:, None] * I + col[None, :]).to(tl.float32)
        ptr = W + (ids[:, None, None] * D + row[None, :, None]) * I + col[None, None, :]
        acc += tl.load(ptr).to(tl.float32) * x[:, None, :]
    z = tl.sum(acc, 2).to(tl.bfloat16).to(tl.float32)
    tl.store(Out + t * D + row, tl.sum(z * mix[:, None], 0))


def expert_decode(x, fc, down, indices, weights, out=None):
    t, d = x.shape
    e, i = indices.shape[1], down.shape[-1]
    assert d == 3072 and i == 192 and e == 8
    buf = x.new_empty(t * e, i)
    if out is None:
        out = torch.empty_like(x)
    rows = 2 if t <= 2 else 1
    _gate[(i // rows, t*e)](x, fc, indices, buf, d, i, e, rows, num_warps=2)
    _down[(d, t)](buf, down, indices, weights, out, d, i, e, 1, num_warps=1)
    return out


@triton.jit
def _combine(Y, Perm, Mix, Out, H: tl.constexpr, E: tl.constexpr, BLOCK: tl.constexpr):
    t = tl.program_id(1)
    k = tl.arange(0, E) + t * E
    row = tl.load(Perm + k)
    coeff = tl.load(Mix + k)
    col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(Y + row[:, None] * H + col[None, :])
    tl.store(Out + t * H + col, tl.sum(x.to(tl.float32) * coeff[:, None], 0))


def expert_grouped(x, fc, down, indices, weights, bounds, order):
    t, d = x.shape
    e = indices.size(-1)
    chosen, perm = torch.sort(indices.flatten())
    offsets = torch.searchsorted(chosen, bounds, out_int32=True)
    inverse = torch.empty_like(perm)
    inverse.scatter_(0, perm, order[:t*e])
    inp = x.index_select(0, perm // e)
    gu = torch._grouped_mm(inp, fc.transpose(1, 2), offs=offsets)
    gate, up = gu.chunk(2, dim=1)
    act = F.silu(gate) * up
    y = torch._grouped_mm(act, down.transpose(1, 2), offs=offsets)
    out = torch.empty_like(x)
    _combine[(d//256, t)](y, inverse, weights, out, d, e, 256)
    return out
