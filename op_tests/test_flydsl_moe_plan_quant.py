# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Expert layout and A quant of the grouped MoE in one launch (moe_plan_quant_gfx1250).

Against the layout rebuilt in torch and the route-indexed quant kernel on the same rows,
byte for byte, also with unrouted ids; and the grouped MoE call of Qwen3.8-Flash-Next's
decode batches, whose output with the one launch equals the one of the separate launches,
eager and under CUDA-graph replay, for 640-wide experts and their padding to 768.
"""

import subprocess
import sys

import pytest
import torch

from aiter import ActivationType, QuantType, dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl import grouped_moe_gfx1250 as gm
from aiter.ops.flydsl import moe_kernels
from aiter.ops.flydsl.kernels.moe_route_maps import DROPPED_ROUTE_ROW

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_gfx_runtime() != "gfx1250",
    reason="the plan + quant kernel is a gfx1250 kernel",
)

HIDDEN, EXPERTS, TOPK = 2560, 513, 11


def _hidden(m, seed):
    """bf16 rows whose 32-wide blocks span 2^-40..2^40, with some all-zero blocks."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(m, HIDDEN // 32, 32, device="cuda", generator=g)
    exp = torch.randint(-40, 41, (m, HIDDEN // 32, 1), device="cuda", generator=g)
    x = x * torch.exp2(exp.float())
    x[torch.rand(m, HIDDEN // 32, device="cuda", generator=g) < 0.02] = 0
    return x.reshape(m, HIDDEN).to(torch.bfloat16)


def _ids(m, seed, unrouted=False):
    """Uneven top-10 routing plus the shared expert; with ``unrouted`` the last rows are
    pad rows (-1) and one more route carries -1."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    popular = 0.6 * torch.randn(1, EXPERTS - 1, device="cuda", generator=g)
    score = torch.randn(m, EXPERTS - 1, device="cuda", generator=g) + popular
    ids = torch.full((m, TOPK), EXPERTS - 1, dtype=torch.int32, device="cuda")
    ids[:, : TOPK - 1] = score.topk(TOPK - 1, dim=1).indices.int()
    if unrouted:
        ids[m - m // 8 :] = -1
        ids[5, 0] = -1
    return ids


def _layout(ids, align):
    """psum, rows of the kept routes (token order inside an expert) and their mask."""
    flat = ids.reshape(-1).long()
    kept = (flat >= 0) & (flat < EXPERTS)
    e = flat[kept]
    pos = torch.arange(e.numel(), device=e.device)
    count = torch.bincount(e, minlength=EXPERTS)
    padded = (count + align - 1) // align * align
    start = torch.cumsum(padded, 0) - padded
    order = torch.argsort(e * e.numel() + pos)
    before = torch.cumsum(count, 0) - count
    rows = torch.empty_like(e)
    rows[order] = start[e[order]] + pos - before[e[order]]
    return (start + count).int(), rows, kept


def _packed_map(psum, ids, align, tile):
    """contiguous_psum_remap's packed map: expert | later-tile bit | row end << 32."""
    psum = psum.long()
    e = torch.arange(EXPERTS, device=psum.device)
    flat = ids.reshape(-1).long()
    count = torch.bincount(flat[(flat >= 0) & (flat < EXPERTS)], minlength=EXPERTS)
    tiles = -(-count // align) * align // tile
    owner = torch.repeat_interleave(e, tiles)
    nth = (
        torch.arange(owner.numel(), device=e.device)
        - (torch.cumsum(tiles, 0) - tiles)[owner]
    )
    return psum[owner] << 32 | owner | (nth > 0).long() << 31


def _scale_rows(scale, rows, wmma_rep):
    """e8m0 dwords (len(rows), K / 128) of grouped rows from the interleaved layout."""
    sdw = HIDDEN // 128
    tile, rit = rows // (16 * wmma_rep), rows % (16 * wmma_rep)
    base = tile * (sdw * wmma_rep) * 16 + rit
    step = torch.arange(sdw, device=rows.device) * (wmma_rep * 16)
    return scale.reshape(-1).view(torch.int32)[base[:, None] + step[None]]


def _contiguous_m(m, align):
    return -(-(m * TOPK + EXPERTS * (align - 1)) // align) * align


@pytest.mark.parametrize("unrouted", [False, True], ids=["routed", "unrouted"])
@pytest.mark.parametrize("groups", [None, 1, 10])
@pytest.mark.parametrize("wmma_rep, align", [(1, 16), (2, 32), (4, 64)])
@pytest.mark.parametrize("m", [16, 187, 256, 257, 384, 513, 1000, 1024])
def test_layout_and_quant(m, wmma_rep, align, groups, unrouted):
    x, ids, cm = _hidden(m, m), _ids(m, m + 1, unrouted), _contiguous_m(m, align)
    if unrouted:
        ids[3, 4] = EXPERTS
    payload, scale, psum, rows, packed = moe_kernels.flydsl_moe_plan_quant(
        x,
        ids,
        experts=EXPERTS,
        contiguous_m=cm,
        tile_m=align,
        wmma_rep=wmma_rep,
        expert_tile_m=16 if unrouted else align,
        groups_per_wave=groups,
    )
    ref_map = _packed_map(psum, ids, align, 16 if unrouted else align)
    assert torch.equal(packed[: ref_map.numel()], ref_map)
    ref_psum, ref_rows, kept = _layout(ids, align)
    assert torch.equal(psum, ref_psum)
    assert torch.equal(rows.reshape(-1)[kept].long(), ref_rows)
    assert (rows.reshape(-1)[~kept] == DROPPED_ROUTE_ROW).all()

    ref_payload, ref_scale = moe_kernels.flydsl_moe_fused_quant_preshuffle(
        x.reshape(1, m, HIDDEN),
        1,
        cm,
        wmma_rep=wmma_rep,
        quant_mode="fp8",
        topids_to_rows=rows,
        source_topk=TOPK,
    )
    assert torch.equal(payload[0][ref_rows], ref_payload.reshape(-1, HIDDEN)[ref_rows])
    assert torch.equal(
        _scale_rows(scale, ref_rows, wmma_rep),
        _scale_rows(ref_scale, ref_rows, wmma_rep),
    )


@pytest.mark.parametrize("expert", [0, EXPERTS - 1])
def test_repeated_ids_stay_inside(expert):
    m, align = 1024, 32
    cm = _contiguous_m(m, align)
    ids = torch.full((m, TOPK), expert, dtype=torch.int32, device="cuda")
    *_, rows, _ = moe_kernels.flydsl_moe_plan_quant(
        _hidden(m, 0),
        ids,
        experts=EXPERTS,
        contiguous_m=cm,
        tile_m=align,
        wmma_rep=2,
        expert_tile_m=align,
    )
    assert ((rows >= 0) & (rows < cm)).all()


def test_gate():
    def taken(m, dtype=torch.bfloat16, ids_dtype=torch.int32, topk=TOPK, dim=HIDDEN):
        x = torch.empty(m, dim, dtype=dtype, device="cuda")
        ids = torch.empty(m, topk, dtype=ids_dtype, device="cuda")
        return moe_kernels.plan_quant_eligible(x, ids, EXPERTS)

    # From the first batch whose routes do not fit the fused route + psum launch.
    least = gm._FUSED_ROUTE_PSUM_MAX_NUMEL // TOPK + 1
    most = moe_kernels.PLAN_QUANT_MAX_TOKENS
    sizes = (least - 1, least, most, most + 1)
    assert [taken(m) for m in sizes] == [False, True, True, False]
    assert not taken(400, dtype=torch.float16)
    assert not taken(400, ids_dtype=torch.int64)
    assert not taken(400, topk=8)
    assert not taken(400, dim=2048)
    strided = torch.empty(400, 2 * HIDDEN, dtype=torch.bfloat16, device="cuda")
    ids = torch.empty(400, TOPK, dtype=torch.int32, device="cuda")
    assert not moe_kernels.plan_quant_eligible(strided[:, :HIDDEN], ids, EXPERTS)


_LAYERS = {}
WIDTHS = [pytest.param(640, id="w640"), pytest.param(768, id="w768")]


def _layer(width):
    # The grouped GEMM launches key their cached kernels without N, which is all
    # that tells the two widths apart: each width runs in its own process.
    ran = [w for w in _LAYERS if w != width]
    if ran:
        pytest.skip(f"width {ran[0]} ran in this process; run -k w{width} alone")
    if width not in _LAYERS:
        g = torch.Generator(device="cuda").manual_seed(width)

        def rand_u8(shape, lo=0, hi=256):
            return torch.randint(
                lo, hi, shape, dtype=torch.uint8, device="cuda", generator=g
            )

        _LAYERS[width] = dict(
            w1=rand_u8((EXPERTS, 2 * width, HIDDEN // 2)),
            w2=rand_u8((EXPERTS, HIDDEN, width // 2)),
            s1=rand_u8((EXPERTS, 2 * width, HIDDEN // 32), 118, 123),
            s2=rand_u8((EXPERTS, HIDDEN, width // 32), 118, 123),
        )
    return _LAYERS[width]


def _moe(width, x, ids, weights):
    layer = _layer(width)
    return gm.grouped_gemm_gfx1250_a8w4(
        x,
        layer["w1"],
        layer["w2"],
        weights,
        ids,
        E=EXPERTS,
        model_dim=HIDDEN,
        inter_dim=width,
        dtype=torch.bfloat16,
        activation=ActivationType.Silu,
        quant_type=QuantType.per_1x32,
        q_dtype_a=dtypes.fp8,
        q_dtype_w=dtypes.fp4x2,
        isG1U1=True,
        doweight_stage1=False,
        w1_scale=layer["s1"],
        w2_scale=layer["s2"],
        expert_mask=None,
        hidden_pad=0,
        intermediate_pad=0,
        bias1=None,
        bias2=None,
    )


def _call(m, seed, unrouted=False):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(m, HIDDEN, device="cuda", generator=g).to(torch.bfloat16)
    weights = torch.rand(m, TOPK, device="cuda", generator=g)
    return x, _ids(m, seed, unrouted), weights


def _separate(monkeypatch, *args):
    with monkeypatch.context() as patch:
        patch.setattr(moe_kernels, "plan_quant_eligible", lambda *a: False)
        return _moe(*args)


def _count_plans(monkeypatch):
    calls = []
    plan = moe_kernels.flydsl_moe_plan_quant

    def counted(*args, **kwargs):
        calls.append(args[0].shape[0])
        return plan(*args, **kwargs)

    monkeypatch.setattr(moe_kernels, "flydsl_moe_plan_quant", counted)
    return calls


@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize(
    "m", [176, 186, 187, 224, 256, 257, 288, 400, 512, 640, 768, 1000, 1024, 1025]
)
def test_grouped_moe_output(monkeypatch, width, m):
    calls = _count_plans(monkeypatch)
    for unrouted in (False, True):
        call = _call(m, m, unrouted)
        ref = _separate(monkeypatch, width, *call)
        assert not calls
        out = _moe(width, *call)
        assert calls == ([m] if 187 <= m <= 1024 else [])
        calls.clear()
        assert out.isfinite().all() and torch.equal(out, ref)
        if unrouted:
            assert (out[m - m // 8 :] == 0).all()


@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize("m", [192, 320, 768])
def test_cuda_graph_replay(monkeypatch, width, m):
    x, ids, weights = _call(m, 0)
    calls = _count_plans(monkeypatch)
    _moe(width, x, ids, weights)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = _moe(width, x, ids, weights)
    assert calls == [m, m]
    for seed in range(1, 4):
        fresh = _call(m, seed, unrouted=seed == 3)
        for dst, src in zip((x, ids, weights), fresh):
            dst.copy_(src)
        graph.replay()
        assert torch.equal(out, _separate(monkeypatch, width, *fresh))


if __name__ == "__main__":
    # One process per expert width (see _layer). A negative code (killed by a signal) is
    # a failure too.
    codes = [
        subprocess.call([sys.executable, "-m", "pytest", __file__, "-q", "-k", k])
        for k in ("not w768", "w768")
    ]
    raise SystemExit(int(any(codes)))
