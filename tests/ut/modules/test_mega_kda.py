# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================

"""MegaKda plan and public entry checks without initializing an NPU."""
from collections import OrderedDict
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from hyper_multicore.modules.mega_kda import module as kda, slice_global_cu_seqlens
from hyper_multicore.modules.mega_kda import plan_950 as plan, kda950_tiling as tiling
from tests.common.mark_utils import arg_mark


cpu_test = arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
                    card_mark="allcards", essential_mark="essential")


@cpu_test
@pytest.mark.parametrize("mode", ["save", "recompute"])
def test_prepared_sequence_metadata(mode):
    """Two layers and backward reuse one immutable snapshot with no tensor readback."""
    x = torch.ones(64, 256, dtype=torch.bfloat16)
    args = (x, x, x, x, x[:, :2].contiguous(), x)
    cu = torch.tensor([0, 31, 64])
    with patch.object(kda, "_detect_num_cube_cores", return_value=32), \
         patch.object(torch.accelerator, "current_stream", return_value=SimpleNamespace(stream_id=0)), \
         patch.object(kda, "mega_kda_950_op"):
        layers = [kda.MegaKda(num_heads=2, device="cpu", save_mode=mode) for _ in range(2)]
        meta = layers[0].prepare_sequence_metadata(cu, 64)
        cu[1] = 32
        assert meta.local_cu == (0, 31, 64)
        assert layers[0].prepare_sequence_metadata(cu, 64).local_cu == (0, 32, 64)
        with patch.object(torch.Tensor, "cpu", side_effect=AssertionError("unexpected readback")):
            for layer in layers:
                layer(*args, cu_seqlens=meta).sum().backward()
        with pytest.raises(ValueError, match="does not match"):
            layers[0](*args, cu_seqlens=layers[0].prepare_sequence_metadata(None, 128))
        with pytest.raises(ValueError, match="strictly increasing"):
            layers[0].prepare_sequence_metadata((0, 0, 64), 64)


@cpu_test
@pytest.mark.parametrize("rank,expected", [
    (0, ((0, 4, 8), False, False, True)),
    (1, ((0, 5, 8), False, True, True)),
    (2, ((0, 8), True, True, False)),
    (3, ((0, 1, 8), True, False, True)),
])
def test_cp_snapshot_edges(rank, expected):
    """A boundary on a rank edge is excluded from its interior and breaks the state chain."""
    cu = (0, 4, 8, 13, 25, 32)
    args = dict(seq_local=8, cp_size=4, cp_rank=rank)
    assert slice_global_cu_seqlens(cu, **args) == expected
    assert kda.slice_cp_snapshot(cu, **args) == expected
    # Invalid cuts must still fail even on ranks that never use them.
    with pytest.raises(ValueError, match="strictly increasing"):
        kda.slice_cp_snapshot((0, 4, 8, 13, 25, 25, 32), **args)


@cpu_test
def test_forward_scratch_views_reused_only_for_ephemeral_buffers():
    """Keep independent saved activations and invalidate scratch aliases on growth."""
    with patch.object(kda, "_detect_num_cube_cores", return_value=32), \
         patch.object(torch.accelerator, "current_stream", return_value=SimpleNamespace(stream_id=0)), \
         patch.object(kda, "mega_kda_950_op") as launch:
        layer = kda.MegaKda(num_heads=2, device="cpu", share_pool=False)

        def buffers(rows, mode):
            x = torch.ones(rows, 256, dtype=torch.bfloat16)
            layer(x, x, x, x, x[:, :2].contiguous(), x, save_mode=mode)
            return launch.call_args.args[0]

        first = buffers(64, "recompute")
        again = buffers(64, "recompute")
        assert all(first[i] is again[i] for i in (17, 18, 26, 31, 32))
        assert first[33] is not again[33]
        saved = buffers(64, "save")
        other = buffers(64, "save")
        assert saved[17].data_ptr() != other[17].data_ptr()
        arena = layer._arenas[torch.device("cpu")]
        arena.reserve(arena.buffer.numel() + 512, torch.device("cpu"))
        after = buffers(64, "recompute")
        assert after[17].data_ptr() != first[17].data_ptr()
        assert after[17].untyped_storage().data_ptr() == arena.buffer.data_ptr()


def _shape():
    return dict(num_cubes=32, num_heads=32, seq_len=8192, total_chunks=128, seq_num=1, is_varlen=False,
                seq_chunk_counts=None, scale=128**-0.5, lower_bound=-5., qk_norm_eps=1e-6, rms_norm_eps=1e-5)


def _schedule(build, **kwargs):
    with patch.object(plan, "_compile_schedule", wraps=plan._compile_schedule) as compile_schedule:
        result = build(**kwargs)
    events, stages = compile_schedule.call_args.args[-2:]
    return result, stages, lambda event: events[event // plan.ATOMIC_ADD_VALUE_LEN - 1]


def _record(result, stage):
    return tiling.Kda950SubtaskRecordC.from_buffer_copy(result.subtask_bytes, stage.offset)


@cpu_test
def test_gate_gemm_workers():
    """Both low-rank projections cover all workers and all four narrow dW keep a full K loop."""
    with patch.object(plan, "_FWD_PLAN_CACHE", OrderedDict()):
        _, stages, count = _schedule(plan.build_kda950_fwd_plan, **_shape(), low_rank_hidden=4096, output_save=True)
    fa, ga, fb, gb = [s for s in stages if s.task == plan.TaskType.TASK_MATMUL]
    assert all((s.begin, s.count) == (0, 32) for s in (fa, ga, fb, gb))
    assert fa.trigger == ga.trigger == fb.dep == gb.dep
    assert count(fa.trigger) == fa.count + ga.count
    with patch.object(plan, "_BWD_PLAN_CACHE", OrderedDict()):
        result, stages, _ = _schedule(plan.build_kda950_bwd_plan, **_shape(), low_rank_hidden=4096, is_recompute=False)
    dw = [_record(result, s) for s in stages if s.task == plan.TaskType.TASK_MATMUL
          and _record(result, s).flags == tiling.KDA950_BF16_GEMM_TILE_DW128]
    shapes = [tiling.Bf16GemmTilingC.from_buffer_copy(r.tiling_bytes) for r in dw]
    assert sorted((x.m, x.n, x.k) for x in shapes) == [(128, 4096, 8192)] * 2 + [(4096, 128, 8192)] * 2


@cpu_test
@pytest.mark.parametrize("rows,fold,pair", [(1024, 0, True), (2048, 0, True), (2049, 0, False),
                                             (2048, 1, False), (4096, 0, False),
                                             (8192, 0, False), (32768, 0, False)])
def test_cp_gate_projections(rows, fold, pair):
    """Beta and Fa can share one wave. The exchanged state does not depend on Ga."""
    args = dict(_shape(), seq_len=rows, total_chunks=(rows + 63) // 64, cp_size=2, cp_rank=0,
                has_out_suffix=True, low_rank_hidden=4096, b_proj_width=4096, fold_beta=fold, output_save=True)
    with patch.object(plan, "_FWD_PLAN_CACHE", OrderedDict()):
        result, stages, count = _schedule(plan.build_kda950_fwd_plan, **args)
    beta, fa, fb, ga, gb = [s for s in stages if s.task == plan.TaskType.TASK_MATMUL]
    a7, = [s for s in stages if s.task == plan.TaskType.TASK_KDA_FS_CP_TRANSITION]
    assert fb.dep == fa.trigger and count(fb.dep) == 32
    if pair:
        assert beta.trigger == fa.trigger and beta.begin == 0 and beta.count == fa.begin == fa.count == 16
        flag = tiling.KDA950_BF16_GEMM_TILE_M64_N128 if rows == 1024 else tiling.KDA950_BF16_GEMM_TILE_M128_N128
        assert _record(result, fa).flags == _record(result, beta).flags == flag
    else:
        assert beta.trigger != fa.trigger and beta.count == fa.count == 32
    assert fb.count == ga.count == gb.count == 32
    assert ga.dep == a7.trigger and gb.dep == ga.trigger and count(gb.dep) == ga.count


@cpu_test
@pytest.mark.parametrize("backward", [False, True])
@pytest.mark.parametrize("position", [1, 2])
def test_direct_merge_workers(backward, position):
    """Only multi-source merges require paired Cube and Vector workers."""
    rank = 3 - position if backward else position
    args = dict(**_shape(), cp_size=4, cp_rank=rank, has_in_prefix=True, has_out_suffix=True,
                zero_trans=False, reduce_param_grads=False)
    if backward:
        with patch.object(plan, "_BWD_PLAN_CACHE", OrderedDict()):
            result, stages, count = _schedule(plan.build_kda950_bwd_plan, **args, is_recompute=False)
    else:
        with patch.object(plan, "_FWD_PLAN_CACHE", OrderedDict()):
            result, stages, count = _schedule(plan.build_kda950_fwd_plan, **args, output_save=True)
    merge, = [s for s in stages if s.task == plan.TaskType.TASK_KDA_FS_CP_SCAN_CUBE
              and _record(result, s).flags & tiling.KDA950_CP_FLAG_DIRECT_MERGE]
    assert merge.core == (plan.TaskAiCoreType.TASK_AICORE_VECTOR if position == 1
                          else plan.TaskAiCoreType.TASK_AICORE_MIX)
    assert count(merge.trigger) == (32 if position == 1 else 96)


@cpu_test
def test_auto_output_windows():
    """Cover every row once, including uneven tails. Explicit block sizes still win."""
    for rows in (1, 1024, 1537, 2048, 4097, 8192, 32768):
        blocks = kda._build_bf16_proj_blocks(rows)
        assert len(blocks) == (1 if rows < 2048 else 2)
        assert blocks[0].row_start == 0 and blocks[-1].row_start + blocks[-1].row_count == rows
        if len(blocks) == 2:
            assert blocks[1].row_start == blocks[0].row_count
            assert blocks[1].row_start % 512 == 0 and blocks[1].row_count >= 512
    assert len(kda._build_bf16_proj_blocks(32768, 1024)) == 32


@cpu_test
@pytest.mark.parametrize("cu", [None, (0, 17, 1023, 2048), (0, 65, 2048)])
def test_a3_windows(cu):
    """A3 covers chunks once. Norm waits on its own block and O joins all heads."""
    counts = tuple((b - a + 63) // 64 for a, b in zip(cu, cu[1:])) if cu else None
    args = dict(_shape(), seq_len=2048, total_chunks=sum(counts) if counts else 32, is_varlen=bool(cu),
                seq_chunk_counts=counts, seq_num=len(counts) if counts else 1, local_cu=cu, output_save=True,
                o_proj_blocks=kda._build_bf16_proj_blocks(2048), o_proj_n_out=4096)
    with patch.object(plan, "_FWD_PLAN_CACHE", OrderedDict()):
        result, stages, count = _schedule(plan.build_kda950_fwd_plan, **args)
    norms = [s for s in stages if s.task == plan.TaskType.TASK_KDA_NORM]
    projs = [s for s in stages if s.task == plan.TaskType.TASK_MATMUL]
    assert len(projs) == 2
    for proj in projs:
        assert sum(s.count for s in norms if s.trigger == proj.dep) == count(proj.dep) == 64
    for group in (0, 16):
        cubes = [s for s in stages if s.task == plan.TaskType.TASK_KDA_FS_FWD_FINALIZE and s.begin == group]
        assert [s.dep for s in norms if s.begin == 2 * group] == [s.trigger for s in cubes]
        offsets = [_record(result, s).extra_u64[2] for s in cubes]
        starts = [0] if cu is None else [a + i * 64 for a, n in zip(cu, counts) for i in range(n)]
        assert offsets == [0, sum(t < 1024 for t in starts) if cu else 16]
        assert sum(tiling.A3FinalizeTilingC.from_buffer_copy(_record(result, s).tiling_bytes).totalChunks
                   for s in cubes) == args["total_chunks"]


@cpu_test
@pytest.mark.parametrize("mode", ["save", "recompute"])
def test_low_rank_output_projection(mode):
    """Verify the combined training contract, including channel beta and all weight gradients."""
    def tensor(*shape):
        return torch.ones(shape, dtype=torch.bfloat16, requires_grad=True)

    with patch.object(kda, "_detect_num_cube_cores", return_value=32), \
         patch.object(torch.accelerator, "current_stream", return_value=SimpleNamespace(stream_id=0)), \
         patch.object(kda, "mega_kda_950_op"):
        layer = kda.MegaKda(num_heads=2, device="cpu", save_mode=mode, beta_mode="channel")
        x = tensor(64, 384)
        gates = (tensor(128, 384), tensor(256, 128), tensor(128, 384), tensor(256, 128))
        wo = tensor(512, 256)
        q = tensor(64, 256)
        out = layer(q, q, q, None, q, hidden_states=x, low_rank_gate_weights=gates, o_proj_weight=wo)
        assert out.shape == (64, 512)
        out.sum().backward()
        assert all(t.grad.shape == t.shape for t in (x, *gates, wo))
    cp = plan.build_kda950_bwd_plan(**_shape(), is_recompute=mode == "recompute", fold_beta=1,
                                    low_rank_hidden=4096, o_proj_n_out=4096, cp_size=8, cp_rank=1,
                                    has_in_prefix=True, has_out_suffix=True, zero_trans=False)
    assert cp.cp_slots[-1] + 2 == 83 <= tiling.KDA950_BUFFER_LIMIT


@cpu_test
def test_qkv_cp_tail_and_conv():
    """Fold two residual rows into the halo wave and release each full branch independently."""
    args = dict(_shape(), seq_len=2050, total_chunks=33, qkv_width=2048, cp_size=2, cp_rank=0,
                has_out_suffix=True, output_save=True)
    with patch.object(plan, "_FWD_PLAN_CACHE", OrderedDict()):
        result, stages, count = _schedule(plan.build_kda950_fwd_plan, **args)
    gemms = [s for s in stages if s.task == plan.TaskType.TASK_MATMUL]
    halo, = [s for s in stages if s.task == plan.TaskType.TASK_KDA_FS_CP_CONV_HALO]
    conv = [s for s in stages if s.task == plan.TaskType.TASK_KDA_CONV]
    assert len(gemms) == 6 and len(conv) == 3
    assert all(s.trigger == halo.dep for s in gemms[:3]) and count(halo.dep) == 96
    assert [_record(result, s).extra_u64[0] for s in gemms] == [1536 * 2048 * 2] * 3 + [0] * 3
    assert [tuple(_record(result, s).extra_u64[:3]) for s in conv] == [(0, 2050, i) for i in (1, 2, 3)]
    assert count(conv[0].dep & ~plan.EVENT_PAIR_FLAG) == (halo.trigger, gemms[3].trigger)
    assert [s.dep for s in conv[1:]] == [s.trigger for s in gemms[4:]]
    assert all(count(s.trigger) == 32 for s in gemms[3:])
    assert len({s.trigger for s in conv}) == 1 and count(conv[0].trigger) == 192


@cpu_test
@pytest.mark.parametrize("rows,width,active", [(4096, 4096, 64), (8192, 2048, 64), (8192, 4096, 16)])
def test_cp_conv_workers_and_halo_join(rows, width, active):
    """Reactivated V queues must not read the previous rank's halo before all writers finish."""
    args = dict(_shape(), seq_len=rows, total_chunks=rows // 64, qkv_width=width,
                cp_size=2, cp_rank=1, has_in_prefix=True, output_save=True)
    with patch.object(plan, "_FWD_PLAN_CACHE", OrderedDict()):
        _, stages, count = _schedule(plan.build_kda950_fwd_plan, **args)
    halo, = [s for s in stages if s.task == plan.TaskType.TASK_KDA_FS_CP_CONV_HALO]
    q, k, v = [s for s in stages if s.task == plan.TaskType.TASK_KDA_CONV]
    mq, mk, mv = [s for s in stages if s.task == plan.TaskType.TASK_MATMUL][-3:]
    assert (q.count, k.count, v.count) == (active, active, 64)
    assert q.trigger == k.trigger == v.trigger and count(v.trigger) == 2 * active + 64
    assert count(q.dep & ~plan.EVENT_PAIR_FLAG) == (halo.trigger, mq.trigger)
    assert k.dep == mk.trigger
    if active < 64:
        assert count(v.dep & ~plan.EVENT_PAIR_FLAG) == (halo.trigger, mv.trigger)
    else:
        assert v.dep == mv.trigger


@cpu_test
@pytest.mark.parametrize("rows,hidden", [(8192, 4096), (8193, 5120), (16513, 4096)])
def test_v_prefix_releases_only_complete_convolution_rows(rows, hidden):
    """Coverage and dependencies for an aligned V prefix followed by the residual and halo."""
    args = dict(_shape(), seq_len=rows, total_chunks=(rows + 63) // 64, cp_size=2, cp_rank=1,
                has_in_prefix=True, qkv_width=hidden, low_rank_hidden=hidden, b_proj_width=hidden,
                output_save=True)
    with patch.object(plan, "_FWD_PLAN_CACHE", OrderedDict()):
        result, stages, count = _schedule(plan.build_kda950_fwd_plan, **args)
    halo, = [s for s in stages if s.task == plan.TaskType.TASK_KDA_FS_CP_CONV_HALO]
    tail, first, last = [s for s in stages if s.task == plan.TaskType.TASK_MATMUL
                         and _record(result, s).buf_idx[2] == plan.FWD_BUF_V]
    end = 0
    for stage in (first, last, tail):
        rec = _record(result, stage)
        tile = tiling.Bf16GemmTilingC.from_buffer_copy(rec.tiling_bytes)
        assert (stage.count, tile.k, tile.n) == (32, hidden, 4096)
        assert tuple(rec.extra_u64[:3]) == (end * hidden * 2, 0, end * 4096 * 2)
        assert tile.m > 0 and end % 512 == 0
        end += tile.m
    assert end == rows and tail.trigger == halo.dep
    q, k, v0, v1 = [s for s in stages if s.task == plan.TaskType.TASK_KDA_CONV]
    split = _record(result, last).extra_u64[0] // (2 * hidden)
    assert tuple(_record(result, v0).extra_u64[:3]) == (0, split, 3)
    assert tuple(_record(result, v1).extra_u64[:3]) == (split, rows - split, 3)
    assert v0.dep == first.trigger and last.trigger == plan.EVENT_INVALID_ID
    beta, fa, fb, ga, gb = [s for s in stages[stages.index(last) + 1:] if s.task == plan.TaskType.TASK_MATMUL]
    assert beta.trigger != fa.trigger == fb.dep and count(fb.dep) == 32
    assert gb.dep == ga.trigger and count(gb.dep) == 32
    assert count(v1.dep & ~plan.EVENT_PAIR_FLAG) == (halo.trigger, fb.dep)
    assert (q.count, k.count, v0.count, v1.count) == (16, 16, 16, 64)
    assert q.trigger == k.trigger == v0.trigger == v1.trigger and count(q.trigger) == 112


@cpu_test
@pytest.mark.parametrize("rows,out,gate,workers", [(1024, 4096, 4096, 16), (4096, 4096, 4096, 16),
                                                  (8192, 2048, 4096, 64),
                                                  (8192, 4096, 4096, 16), (8192, 4096, 0, 32),
                                                  (8192, 0, 4096, 64)])
def test_cp_recompute_convolution_workers(rows, out, gate, workers):
    args = dict(_shape(), seq_len=rows, total_chunks=rows // 64, cp_size=2, cp_rank=1,
                has_in_prefix=True, is_recompute=True, o_proj_n_out=out, low_rank_hidden=gate,
                input_width=4096, project_qkv=True, weight_grads=(True,) * 3)
    with patch.object(plan, "_BWD_PLAN_CACHE", OrderedDict()):
        _, stages, count = _schedule(plan.build_kda950_bwd_plan, **args)
    conv, = [s for s in stages if s.task == plan.TaskType.TASK_KDA_CONV]
    assert count(conv.trigger) == conv.count == workers
    norm, = [s for s in stages if s.task == plan.TaskType.TASK_KDA_NORM_GRAD]
    assert (stages.index(conv) < stages.index(norm)) == (workers == 16)
    assert conv.dep == plan.EVENT_INVALID_ID
    if workers == 16:
        dx, dw, dmid = [s for s in stages if s.task == plan.TaskType.TASK_MATMUL][:3]
        assert dx.trigger == norm.dep and norm.trigger == dmid.dep
        assert dw.dep == plan.EVENT_INVALID_ID
    assert all(s.count == 32 for s in stages if s.task == plan.TaskType.TASK_MATMUL)
    assert any(s.task == plan.TaskType.TASK_KDA_FS_FWD_PREPARE and s.dep == conv.trigger for s in stages)


@cpu_test
@pytest.mark.parametrize("cp", [1, 2])
def test_short_qkv_conv(cp):
    """One CP wave shares the halo. Local Q/K/V have independent producers."""
    args = dict(_shape(), seq_len=512, total_chunks=8, qkv_width=2048, cp_size=cp, cp_rank=0,
                has_out_suffix=cp > 1, output_save=True)
    with patch.object(plan, "_FWD_PLAN_CACHE", OrderedDict()):
        result, stages, count = _schedule(plan.build_kda950_fwd_plan, **args)
    gemms = [s for s in stages if s.task == plan.TaskType.TASK_MATMUL]
    conv = [s for s in stages if s.task == plan.TaskType.TASK_KDA_CONV]
    assert len(gemms) == 3
    if cp > 1:
        halo, = [s for s in stages if s.task == plan.TaskType.TASK_KDA_FS_CP_CONV_HALO]
        assert count(halo.dep) == 96 and [s.dep for s in conv] == [halo.trigger]
        assert _record(result, conv[0]).extra_u64[2] == 0
    else:
        assert [s.dep for s in conv] == [s.trigger for s in gemms]


@cpu_test
@pytest.mark.parametrize("values", [(1, 2, 3), (1, -0.5, 1 / 1024)])
def test_qkv_projection_grads(values):
    """Check linear gradients using known KDA input gradients, without executing device code."""
    x = torch.ones(64, 384, dtype=torch.bfloat16, requires_grad=True)
    weights = tuple(torch.full((256, 384), i, dtype=x.dtype, requires_grad=True) for i in (1, 2, 3))
    g = x.new_zeros(64, 256)
    layer = kda.MegaKda(num_heads=2, device="cpu")
    gradients = tuple(torch.full_like(g, i) for i in values) + (None,) * 12
    def run(buffers, *_):
        # The real plan supplies offsets, strides, layouts and accumulation order.
        records = buffers[0].numpy().tobytes()
        size = tiling.KDA950_SUBTASK_SLOT_BYTES
        for offset in range(0, len(records), size):
            rec = tiling.Kda950SubtaskRecordC.from_buffer_copy(records, offset)
            if rec.kind == plan.TaskType.TASK_KDA_CONV_GRAD:
                for slot, value in zip(rec.buf_idx[10:13], values, strict=True):
                    buffers[slot].fill_(value)
            if rec.kind == plan.TaskType.TASK_MATMUL:
                tile = tiling.Bf16GemmTilingC.from_buffer_copy(rec.tiling_bytes)
                a, b, c = (buffers[i] for i in rec.buf_idx[:3])
                lhs = a.T if tile.layout == tiling.KDA950_BF16_GEMM_TN else a
                rhs = b.T if tile.layout == tiling.KDA950_BF16_GEMM_NT else b
                start = rec.extra_u64[2] // 2
                c.view(-1)[start:start + tile.m * tile.n].copy_((lhs @ rhs).flatten())
            if rec.kind == plan.TaskType.TASK_ADD_CUSTOM:
                acc, part = (buffers[i].view(-1) for i in rec.buf_idx[:2])
                n, off = rec.extra_u64[:2]
                acc[:n].add_(part[off:off + n])

    with patch.object(kda, "_detect_num_cube_cores", return_value=32), \
         patch.object(torch.accelerator, "current_stream", return_value=SimpleNamespace(stream_id=0)), \
         patch.object(kda, "mega_kda_950_op", side_effect=run):
        layer(None, None, None, g, g[:, :2], g, hidden_states=x, qkv_proj_weights=weights).sum().backward()
    dq, dk, dv = (grad @ weight for grad, weight in zip(gradients, weights))
    assert torch.equal(x.grad, (dv + dk) + dq)
    for value, weight in zip(values, weights):
        assert torch.equal(weight.grad, torch.full_like(weight, 64 * value))


@cpu_test
@pytest.mark.parametrize("backward", [False, True])
@pytest.mark.parametrize("rank", range(4))
def test_direct_peer_ownership(rank, backward):
    """Cover every remote peer once. Merge waits for receives, not unrelated outgoing sends."""
    args = dict(**_shape(), cp_size=4, cp_rank=rank, has_in_prefix=rank > 0, has_out_suffix=rank < 3,
                zero_trans=rank in (0, 3), reduce_param_grads=False)
    if backward:
        with patch.object(plan, "_BWD_PLAN_CACHE", OrderedDict()):
            result, stages, count = _schedule(plan.build_kda950_bwd_plan, **args, is_recompute=False)
    else:
        with patch.object(plan, "_FWD_PLAN_CACHE", OrderedDict()):
            result, stages, count = _schedule(plan.build_kda950_fwd_plan, **args, output_save=True)
    peers = []
    lanes = []
    for stage in stages:
        rec = _record(result, stage)
        if stage.task != plan.TaskType.TASK_KDA_FS_CP_SCAN_PUT or rec.flags & tiling.KDA950_CP_FLAG_STATE_READY:
            continue
        first = tiling.CpShmemTilingC.from_buffer_copy(rec.tiling_bytes).roundIdx
        peers.extend(range(first, first + stage.count))
        lanes.extend(range(stage.begin, stage.begin + stage.count))
        if stage.trigger != plan.EVENT_INVALID_ID:
            assert count(stage.trigger) == (3 - rank if backward else rank)
    assert sorted(peers) == [r for r in range(4) if r != rank]
    assert len(set(lanes)) == 3


@cpu_test
def test_cann_tile_filter():
    """Accept known complete-K MatMulV3 data and reject reductions and mismatched shapes."""
    import struct
    from hyper_multicore.tasks._cann_tiling import _full_k_tile

    args = (8192, 128, 4096, "NT", 32)
    data = struct.pack("<11I48x", 32, *args[:3], 256, 128, 256, 256, 128, 64, 4096)
    record = dict(tiling_data=data, tiling_key=66, block_dim=32, workspaces=[0], schedule_mode=0)
    assert _full_k_tile(record, *args) == (256, 128, 64)
    for change in (dict(tiling_key=4162), dict(workspaces=[8388608]), dict(block_dim=16),
                   dict(tiling_data=data[:-1]), dict(schedule_mode=1)):
        assert _full_k_tile(dict(record, **change), *args) is None
    assert _full_k_tile(record, 4096, *args[1:]) is None


@cpu_test
def test_native_tile_copy():
    """Bind native tiles on a private copy without changing shared plans or explicit dW flags."""
    from contextlib import nullcontext
    from hyper_multicore.tasks import _cann_tiling

    result = plan.build_kda950_fwd_plan(**_shape(), low_rank_hidden=4096, output_save=True)
    context = ("opp", None, False, 0)
    _cann_tiling.bf16_matmul_tile.cache_clear()
    try:
        with patch.object(_cann_tiling, "compile_platform", return_value=nullcontext()), \
             patch.object(_cann_tiling, "tiling_cache_context", return_value=context) as live, \
             patch.object(_cann_tiling, "_bf16_tiling", return_value={}) as query, \
             patch.object(_cann_tiling, "_full_k_tile", return_value=(256, 128, 64)):
            data = tiling.apply_cann_tiles(result.subtask_bytes, "cpu", 32, context)
            with patch.object(tiling, "projection_tiles", side_effect=AssertionError("rescanned records")):
                assert tiling.apply_cann_tiles(result.subtask_bytes, "cpu", 32, context, result.tile_requests) == data
            assert query.call_count == 2
            for device, cubes in (("npu:1", 32), ("cpu", 16)):
                tiling.apply_cann_tiles(result.subtask_bytes, device, cubes, context)
            assert query.call_count == 6
            live.return_value = ("opp", None, True, 2)
            with pytest.raises(RuntimeError, match="current eager"):
                tiling.apply_cann_tiles(result.subtask_bytes, "npu:2", 32, context)
            tiling.apply_cann_tiles(result.subtask_bytes, "cpu", 32, live.return_value)
            assert query.call_count == 8
    finally:
        _cann_tiling.bf16_matmul_tile.cache_clear()
    assert tiling.Kda950SubtaskRecordC.from_buffer_copy(data).flags == tiling.KDA950_BF16_GEMM_TILE_M256_N128_K64
    assert tiling.Kda950SubtaskRecordC.from_buffer_copy(result.subtask_bytes).flags == 0


@cpu_test
def test_cached_projection_windows_and_cp_routes():
    """Equal lengths can still have different A3 windows, CP neighbors and projection boundaries."""
    blocks = kda._build_bf16_proj_blocks(2048, 1024)
    assert plan._finalize_windows(blocks, 2048, 33, (0, 65, 2048), True) == (17, 33)
    assert plan._finalize_windows(blocks, 2048, 33, (0, 1025, 2048), True) == (16, 33)
    assert plan._finalize_windows(kda._build_bf16_proj_blocks(2048, 512), 2048, 33,
                                  (0, 1025, 2048), True) == (8, 16, 25, 33)
    for backward in (False, True):
        routes = plan._state_routes(((0, 3), (2, 6)), 8, 2, "auto", 64, backward=backward)
        assert [r.base for r in routes] == ([0, 2] if backward else [2, 0])
        assert all(r.direct for r in routes)
        assert not plan._state_routes(((0, 4),), 8, 2, "prefix_sum", 64, backward=backward)[0].direct
    plan._pool_policy(8, 32, 64, "auto", True)
    with pytest.raises(TypeError, match="bool"):
        plan._pool_policy(8, 32, 64, "auto", 1)


@cpu_test
@pytest.mark.parametrize("rows,cut", [(2048, 1024), (8192, 8192), (8192, 2048), (8195, 2048)])
@pytest.mark.parametrize("reduce", [True, False])
def test_cp_v_gradient_after_halo(rows, cut, reduce):
    """All ranks issue one full V input gradient after the halo repair."""
    counts = tuple((n + 63) // 64 for n in (cut, rows - cut) if n)
    args = dict(_shape(), seq_len=rows, seq_num=len(counts), seq_chunk_counts=counts, is_varlen=True,
                total_chunks=sum(counts), first_seg_end=cut, last_seg_start=cut if cut < rows else 0,
                cp_size=8, cp_rank=2, has_in_prefix=True, has_out_suffix=True, is_recompute=True,
                reduce_param_grads=reduce, low_rank_hidden=4096, o_proj_n_out=4096,
                input_width=4096, project_qkv=True, weight_grads=(True,) * 3)
    with patch.object(plan, "_BWD_PLAN_CACHE", OrderedDict()):
        result, stages, count = _schedule(plan.build_kda950_bwd_plan, **args)
    halo, = [s for s in stages if s.task == plan.TaskType.TASK_KDA_FS_CP_CONV_HALO_BWD]
    local, = [s for s in stages if s.task == plan.TaskType.TASK_KDA_FS_PARAM_REDUCE]
    vx = [s for s in stages if s.task == plan.TaskType.TASK_MATMUL
          and _record(result, s).buf_idx[0] == plan.BWD_BUF_DV_OUT
          and tiling.Bf16GemmTilingC.from_buffer_copy(_record(result, s).tiling_bytes).layout
          == tiling.KDA950_BF16_GEMM_NN]
    assert len(vx) == 1
    record = _record(result, vx[0])
    assert tiling.Bf16GemmTilingC.from_buffer_copy(record.tiling_bytes).m == rows
    assert record.extra_u64[0] == 0 and record.extra_u64[2] == rows * 4096 * 2
    if reduce:
        assert count(vx[-1].dep & ~plan.EVENT_PAIR_FLAG) == (local.trigger, halo.trigger)
    else:
        assert vx[-1].dep == halo.trigger
    assert count(vx[-1].trigger) == 32


@cpu_test
@pytest.mark.parametrize("fold", [0, 1])
@pytest.mark.parametrize("reduce", [True, False])
def test_projected_cp_gradients(fold, reduce):
    """Check the 88-slot boundary and the split parameter/HaloGrad event join."""
    args = dict(**_shape(), is_recompute=True, cp_size=8, cp_rank=2, has_in_prefix=True,
                has_out_suffix=True, zero_trans=False, reduce_param_grads=reduce, low_rank_hidden=4096,
                o_proj_n_out=4096, input_width=4096, project_beta=True, project_qkv=True, fold_beta=fold,
                weight_grads=(True,) * 4)
    with patch.object(plan, "_BWD_PLAN_CACHE", OrderedDict()):
        result, stages, count = _schedule(plan.build_kda950_bwd_plan, **args)
    halo, = [s for s in stages if s.task == plan.TaskType.TASK_KDA_FS_CP_CONV_HALO_BWD]
    local, = [s for s in stages if s.task == plan.TaskType.TASK_KDA_FS_PARAM_REDUCE]
    gemms = [s for s in stages if s.task == plan.TaskType.TASK_MATMUL][-8:]
    adds = [s for s in stages if s.task == plan.TaskType.TASK_ADD_CUSTOM]
    assert len(adds) == 5 and all(s.count == count(s.trigger) == 32 for s in adds)
    assert all(s.count == 32 for s in gemms)
    assert count(halo.trigger) == halo.count
    if reduce:
        assert count(gemms[0].dep & ~plan.EVENT_PAIR_FLAG) == (local.trigger, halo.trigger)
    else:
        assert gemms[0].dep == halo.trigger
    assert [gemms[2].dep, gemms[4].dep] == [s.trigger for s in adds[1:3]]
    assert gemms[5].dep == plan.EVENT_INVALID_ID
    assert count(adds[4].dep & ~plan.EVENT_PAIR_FLAG) == (adds[3].trigger, gemms[5].trigger)
    assert [_record(result, gemms[i]).buf_idx[0] for i in (0, 2, 4, 5)] == [46, 45, 44, 48]
    assert [_record(result, gemms[i]).extra_u64[2] for i in (1, 3, 6, 7)] == [i * 4096**2 * 2 for i in (2, 1, 0, 3)]
    assert [_record(result, gemms[i]).extra_u64[2] for i in (4, 5)] == [8192 * 4096 * 2, 0]
    assert [_record(result, s).extra_u64[1] for s in adds] == [0] + [8192 * 4096] * 3 + [0]
    assert max(_record(result, s).buf_idx[2] for s in gemms) == 86 + fold < tiling.KDA950_BUFFER_LIMIT


@cpu_test
@pytest.mark.parametrize("channel", [False, True])
def test_beta_projection_contract(channel):
    """Keep scalar/channel logits distinct, and support training only the b weight."""
    layer = kda.MegaKda(num_heads=2, device="cpu", beta_mode="channel" if channel else "scalar")
    x = torch.ones(64, 384, dtype=torch.bfloat16)
    q = x[:, :256]
    wb = torch.ones(256 if channel else 2, 384, dtype=x.dtype, requires_grad=True)
    with pytest.raises(ValueError, match="or beta logits"):
        layer(q, q, q, q, q, q, hidden_states=x, b_proj_weight=wb)
    with pytest.raises(ValueError, match="b_proj_weight"):
        layer(q, q, q, q, None, q, hidden_states=x, b_proj_weight=wb[:1])
    with patch.object(kda, "_detect_num_cube_cores", return_value=32), \
         patch.object(torch.accelerator, "current_stream", return_value=SimpleNamespace(stream_id=0)), \
         patch.object(kda, "mega_kda_950_op") as op:
        layer(q, q, q, q, None, q, hidden_states=x, b_proj_weight=wb).sum().backward()
    assert wb.grad.shape == wb.shape
    assert len(op.call_args_list) == 2
    for call, layout in zip(op.call_args_list, [tiling.KDA950_BF16_GEMM_NT, tiling.KDA950_BF16_GEMM_TN]):
        records = call.args[0][0].numpy().tobytes()
        tasks = [tiling.Kda950SubtaskRecordC.from_buffer_copy(records, i) for i in range(0, len(records), 512)]
        gemm, = [r for r in tasks if r.kind == plan.TaskType.TASK_MATMUL]
        assert tiling.Bf16GemmTilingC.from_buffer_copy(gemm.tiling_bytes).layout == layout
        assert not any(r.kind == plan.TaskType.TASK_ADD_CUSTOM for r in tasks)


@cpu_test
@pytest.mark.parametrize("width,groups", [(3840, 1), (4096, 4), (5120, 2)])
@pytest.mark.parametrize("recompute", [False, True])
@pytest.mark.parametrize("packed", [False, True])
def test_cp_output_weight_groups(width, groups, recompute, packed):
    """Every output tile has one owner. All remaining groups precede the F gradients."""
    args = dict(_shape(), cp_size=8, cp_rank=1, is_recompute=recompute, is_varlen=packed,
                seq_chunk_counts=(128,) if packed else None,
                has_in_prefix=True, has_out_suffix=True, low_rank_hidden=4096, o_proj_n_out=width,
                input_width=4096, project_qkv=True, weight_grads=(True,) * 3)
    with patch.object(plan, "_BWD_PLAN_CACHE", OrderedDict()):
        result, stages, _ = _schedule(plan.build_kda950_bwd_plan, **args)
    gemms = [s for s in stages if s.task == plan.TaskType.TASK_MATMUL]
    windows = [s for s in gemms if _record(result, s).buf_idx[2] == result.o_proj_slots[-1]]
    assert len(windows) == groups and windows[0] == gemms[1]
    assert windows[1:] == gemms[6:5 + groups]
    tiles = []
    for w in windows:
        assert w.count == 32 and w.logical_count == groups * 32
        tile = tiling.Bf16GemmTilingC.from_buffer_copy(_record(result, w).tiling_bytes)
        assert (tile.m, tile.n, tile.k) == (width, 4096, 8192)
        for i in range(w.count):
            tiles.extend(range(w.lane_offset + i, width // 256 * 16, w.logical_count))
    assert sorted(tiles) == list(range(width // 256 * 16))


@cpu_test
@pytest.mark.parametrize("rows", [1024, 2048, 3072, 4096, 8192, 16384, 32768])
@pytest.mark.parametrize("recompute", [False, True])
def test_cp_projection_schedule_is_rank_independent(rows, recompute):
    """Only the required state transfers and boundary repairs depend on the local document cuts."""
    schedules = []
    for rank, cut in enumerate((rows, rows, rows // 4, rows // 2, rows - 3, rows, rows // 8, rows)):
        counts = tuple((length + 63) // 64 for length in (cut, rows - cut) if length)
        args = dict(_shape(), seq_len=rows, is_varlen=True, seq_num=len(counts), seq_chunk_counts=counts,
                    total_chunks=sum(counts), cp_size=8, cp_rank=rank, has_in_prefix=rank > 0,
                    has_out_suffix=rank < 7, first_seg_end=cut, last_seg_start=cut % rows,
                    low_rank_hidden=4096, is_recompute=recompute, o_proj_n_out=4096, project_qkv=True,
                    project_beta=True, input_width=4096, weight_grads=(True,) * 4)
        with patch.object(plan, "_BWD_PLAN_CACHE", OrderedDict()):
            result, stages, _ = _schedule(plan.build_kda950_bwd_plan, **args)
        projections = [s for s in stages if s.task == plan.TaskType.TASK_MATMUL]
        schedules.append([(s.begin, s.count, s.lane_offset, s.logical_count, bytes(_record(result, s)))
                          for s in projections])
        assert _record(result, projections[1]).buf_idx[2] == result.o_proj_slots[-1]
        assert [i for i, s in enumerate(projections)
                if _record(result, s).buf_idx[2] == result.o_proj_slots[-1]] == [1, 6, 7, 8]
    assert all(schedule == schedules[0] for schedule in schedules)


@cpu_test
@pytest.mark.parametrize("save,width,parts", [(False, 4096, 2), (True, 4096, 1), (False, 3840, 1)])
def test_output_weight_windows(save, width, parts):
    """Cover each logical lane once, preserving both source strides and the full reduction."""
    args = dict(**_shape(), is_recompute=not save, low_rank_hidden=4096, o_proj_n_out=width,
                input_width=4096, project_qkv=True, weight_grads=(True,) * 3)
    with patch.object(plan, "_BWD_PLAN_CACHE", OrderedDict()):
        result, stages, _ = _schedule(plan.build_kda950_bwd_plan, **args)
    gemms = [s for s in stages if s.task == plan.TaskType.TASK_MATMUL]
    first = _record(result, gemms[1])
    windows = [s for s in gemms if bytes(_record(result, s)) == bytes(first)]
    assert len(windows) == parts
    assert [(s.begin, s.count) for s in windows] == [(0, 32)] * parts
    assert [s.lane_offset for s in windows] == list(range(0, parts * 32, 32))
    assert all(s.logical_count == parts * 32 for s in windows)
    tile = tiling.Bf16GemmTilingC.from_buffer_copy(first.tiling_bytes)
    assert (tile.m, tile.n, tile.k) == (width, 4096, 8192)
    if parts == 2:
        assert windows[1] == gemms[-7]


@cpu_test
@pytest.mark.parametrize("rows,width,train,workers", [(2048, 4096, True, 64), (8192, 2048, True, 64),
                                                     (4096, 4096, True, 32), (8192, 4096, False, 64)])
def test_dx_add_workers(rows, width, train, workers):
    args = dict(_shape(), seq_len=rows, total_chunks=rows // 64, is_recompute=True, input_width=width,
                project_qkv=True, need_dx=True, weight_grads=(True, train, True))
    with patch.object(plan, "_BWD_PLAN_CACHE", OrderedDict()):
        _, stages, count = _schedule(plan.build_kda950_bwd_plan, **args)
    adds = [s for s in stages if s.task == plan.TaskType.TASK_ADD_CUSTOM]
    assert len(adds) == 2
    assert all(s.count == count(s.trigger) == workers for s in adds)
    assert all(s.count == 32 for s in stages if s.task == plan.TaskType.TASK_MATMUL)


@cpu_test
@pytest.mark.parametrize("train_q,train_beta,need_dx", [(False, True, True), (True, False, True), (True, True, False)])
def test_beta_gradient_optional_outputs(train_q, train_beta, need_dx):
    """A frozen Q weight or missing dX must not activate the two-plane shortcut."""
    args = dict(**_shape(), is_recompute=True, low_rank_hidden=4096, input_width=4096,
                project_beta=True, project_qkv=True, need_dx=need_dx,
                weight_grads=(train_q, True, True, train_beta))
    with patch.object(plan, "_BWD_PLAN_CACHE", OrderedDict()):
        result, stages, count = _schedule(plan.build_kda950_bwd_plan, **args)
    adds = [s for s in stages if s.task == plan.TaskType.TASK_ADD_CUSTOM]
    beta = [s for s in stages if s.task == plan.TaskType.TASK_MATMUL and _record(result, s).buf_idx[0] == 48]
    assert len(beta) == int(need_dx) + int(train_beta)
    assert len(adds) == (5 if need_dx else 0)
    if need_dx and train_q:
        assert count(adds[-1].dep & ~plan.EVENT_PAIR_FLAG) == (adds[-2].trigger, beta[0].trigger)
    elif need_dx:
        assert beta[0].dep == adds[-2].trigger


@cpu_test
def test_cp_summary_batch_coverage():
    """Keep the source branch's MIX worker count, including a partial final batch."""
    assert plan._summary_batches(16, 32) == ((0, 16, 32),)
    both = ((0, 32, 32), (32, 32, 32))
    assert plan._summary_batches(64, 32) == both
    assert plan._summary_batches(80, 32) == (*both, (64, 16, 16))


@cpu_test
def test_projection_with_document_history():
    """Regular autograd retains all projection gradients and skips empty documents."""
    def tensor(*shape):
        return torch.ones(shape, dtype=torch.bfloat16, requires_grad=True)

    with patch.object(kda, "_detect_num_cube_cores", return_value=32), \
         patch.object(torch.accelerator, "current_stream", return_value=SimpleNamespace(stream_id=0)), \
         patch.object(kda, "mega_kda_950_op"):
        layer = kda.MegaKda(num_heads=2, device="cpu", save_mode="recompute")
        x, wb, wo = tensor(64, 384), tensor(2, 384), tensor(256, 256)
        qkv = tuple(tensor(256, 384) for _ in range(3))
        gates = (tensor(128, 384), tensor(256, 128), tensor(128, 384), tensor(256, 128))
        history = torch.ones(3, 3, 4, 256, requires_grad=True)
        out = layer(None, None, None, None, None, hidden_states=x, cu_seqlens=(0, 32, 32, 64),
                    initial_state=history, qkv_proj_weights=qkv, b_proj_weight=wb,
                    low_rank_gate_weights=gates, o_proj_weight=wo)
        assert out.shape == (64, 256)
        out.sum().backward()
        assert all(t.grad.shape == t.shape for t in (x, wb, wo, *qkv, *gates, history))
        assert not history.grad[1].count_nonzero()


@cpu_test
def test_stream_k_template_contract():
    """Only accept complete one-wave Stream-K plans with the supported ABI."""
    import struct
    from hyper_multicore.tasks._cann_tiling import _stream_k_tile

    args = (1024, 32, 4096, "NT", 32)
    data = bytearray(92)
    struct.pack_into("<11I", data, 0, 32, 1024, 32, 4096, 256, 32, 256, 256, 32, 64, 512)
    struct.pack_into("<4BI", data, 68, 0, 2, 1, 1, 2)
    record = dict(tiling_key=4162, block_dim=32, schedule_mode=1, tiling_data=data, workspaces=[8388608])
    assert _stream_k_tile(record, *args) == (struct.pack("<8I", 1024, 32, 4096, 256, 32, 64, 512, 128),
                                           2, 8388608)
    for change in (dict(tiling_key=66), dict(tiling_data=data[:-4]), dict(block_dim=16),
                   dict(schedule_mode=0), dict(workspaces=[0])):
        assert _stream_k_tile(dict(record, **change), *args) is None
    for offset, invalid in [(40, 4096), (40, 256), (40, 0), (40, 2049), (28, 0), (12, 2048), (68, 1)]:
        malformed = data.copy()
        struct.pack_into("<I", malformed, offset, invalid)
        assert _stream_k_tile(dict(record, tiling_data=malformed), *args) is None


@cpu_test
@pytest.mark.parametrize("backward", [False, True])
def test_beta_stream_k_events(backward):
    """Each vector task sees all partials and A1 waits for both the epilogue and convolution."""
    import struct

    shape = (32, 4096, 4096, 32, 256, 64, 2048, 128) if backward else (4096, 32, 4096, 256, 32, 64, 2048, 256)
    tile = (struct.pack("<8I", *shape), 0, 8388608)
    args = dict(_shape(), seq_len=4096, total_chunks=64, cp_size=2, cp_rank=0, has_out_suffix=True,
                low_rank_hidden=4096)
    if backward:
        args.update(input_width=4096, project_qkv=True, project_beta=True, weight_grads=(True,) * 4,
                    is_recompute=True, o_proj_n_out=4096)
        build = plan.build_kda950_bwd_plan
        key = "_BWD_PLAN_CACHE"
    else:
        args.update(qkv_width=4096, b_proj_width=4096, output_save=True)
        build = plan.build_kda950_fwd_plan
        key = "_FWD_PLAN_CACHE"
    with patch.object(plan, key, OrderedDict()):
        standard = build(**args)
        result, stages, count = _schedule(build, **args, beta_stream=tile)
    assert result.workspace_bytes >= tile[2]
    cube, vec = [s for s in stages if s.task == plan.TaskType.TASK_MATMUL
                 and _record(result, s).flags in (tiling.KDA950_BF16_STREAMK_TN, tiling.KDA950_BF16_STREAMK_NT)]
    assert cube.offset == vec.offset and cube.trigger == vec.dep
    assert count(vec.dep) == cube.count == 32 and vec.count == 64
    rec = _record(result, cube)
    if backward:
        assert result.workspace_bytes == standard.workspace_bytes + tile[2]
        assert rec.buf_idx[3] == plan.BWD_BUF_WORKSPACE
        assert tuple(rec.extra_u64[:3]) == (standard.workspace_bytes, 0, 3 * 4096**2 * 2)
    else:
        assert rec.buf_idx[3] == plan.FWD_BUF_WORKSPACE
        convs = [s for s in stages if s.task == plan.TaskType.TASK_KDA_CONV]
        a1, = [s for s in stages if s.task == plan.TaskType.TASK_KDA_FS_FWD_PREPARE]
        assert vec.trigger in count(a1.dep & ~plan.EVENT_PAIR_FLAG)
        assert count(vec.trigger) == sum(s.count for s in convs) + vec.count


@cpu_test
def test_shared_strided_projection_input():
    """All projection records bind one contiguous copy of a strided input."""
    x = torch.ones(64, 768, dtype=torch.bfloat16)[:, ::2]
    qkv = tuple(torch.ones(256, 384, dtype=x.dtype) for _ in range(3))
    wb = torch.ones(2, 384, dtype=x.dtype)
    gates = tuple(torch.ones(shape, dtype=x.dtype) for shape in ((128, 384), (256, 128)) * 2)
    with patch.object(kda, "_detect_num_cube_cores", return_value=32), \
         patch.object(torch.accelerator, "current_stream", return_value=SimpleNamespace(stream_id=0)), \
         patch.object(kda, "mega_kda_950_op") as launch, torch.no_grad():
        layer = kda.MegaKda(num_heads=2, device="cpu")
        layer(None, None, None, None, None, hidden_states=x, qkv_proj_weights=qkv,
              b_proj_weight=wb, low_rank_gate_weights=gates)
        buffers = launch.call_args.args[0]
        inputs = [t for t in buffers if t.shape == x.shape]
        assert len(inputs) == 3 and all(t.is_contiguous() for t in inputs)
        assert len({t.data_ptr() for t in inputs}) == 1
        assert torch.equal(inputs[0], x)


@cpu_test
def test_unaligned_beta_dw_only_uses_native_reduction():
    """A non-aligned reduction keeps beta forward and dX tasks in the KDA plan."""
    import hyper_multicore.tasks._cann_tiling as cann

    x = torch.ones(65, 384, dtype=torch.bfloat16, requires_grad=True)
    q = torch.ones(65, 256, dtype=x.dtype)
    wb = torch.ones(2, 384, dtype=x.dtype, requires_grad=True)
    with patch.object(kda, "_detect_num_cube_cores", return_value=32), \
         patch.object(torch.accelerator, "current_stream", return_value=SimpleNamespace(stream_id=0)), \
         patch.object(kda, "_projection_context", return_value=("test",)) as lookup, \
         patch.object(cann, "bf16_stream_k", return_value=None) as stream, \
         patch.object(kda, "apply_cann_tiles", side_effect=lambda records, *_: records), \
         patch.object(kda, "mega_kda_950_op") as launch, patch.object(torch, "mm", wraps=torch.mm) as mm:
        layer = kda.MegaKda(num_heads=2, device="cpu")
        y = layer(q, q, q, q, None, q, hidden_states=x, b_proj_weight=wb)
        y.sum().backward()
        assert lookup.call_count == 3 and launch.call_count == 2
        assert stream.call_count == 1 and stream.call_args.args[:4] == (65, 2, 384, "NT")
        assert mm.call_count == 1 and mm.call_args.args[0].shape == (2, 65)
        assert x.grad.shape == x.shape and wb.grad.shape == wb.shape


@cpu_test
@pytest.mark.parametrize("mode", ["save", "recompute"])
def test_automatic_projection_tiling(mode):
    """Retile on live configuration changes, share only read-only templates."""
    q = torch.ones(64, 256, dtype=torch.bfloat16, requires_grad=True)
    args = (q, q, q, q, q[:, :2].contiguous(), q)
    wo = torch.ones(256, 256, dtype=q.dtype)
    layers = [kda.MegaKda(num_heads=2, device="cpu", save_mode=mode) for _ in range(2)]
    meta = layers[0].prepare_sequence_metadata((0, 31, 64), 64)
    assert layers[1].prepare_sequence_metadata([0, 31, 64], 64) is meta
    with patch.object(kda, "_detect_num_cube_cores", return_value=32), \
         patch.object(torch.accelerator, "current_stream", return_value=SimpleNamespace(stream_id=0)), \
         patch.object(kda, "_projection_context", return_value=("a",)) as lookup, \
         patch.object(kda, "apply_cann_tiles", side_effect=lambda records, *_: records) as tile, \
         patch.object(kda, "mega_kda_950_op"):
        layers[0](*args, cu_seqlens=meta).sum().backward()
        lookup.assert_not_called()
        meta = layers[0].prepare_sequence_metadata((0, 31, 64), 64)
        for layer in layers:
            layer(*args, cu_seqlens=meta, o_proj_weight=wo).sum().backward()
        assert tile.call_count == 2
        a, b = [next(reversed(layer._plan_device_cache.values())).resources for layer in layers]
        assert all(a[i].data_ptr() != b[i].data_ptr() for i in range(4))
        lookup.reset_mock()
        layer(*args, cu_seqlens=meta, o_proj_weight=wo).sum().backward()
        assert lookup.call_count == 2
        lookup.return_value = ("b",)
        with pytest.raises(RuntimeError, match="tiling context changed"):
            layer(*args, cu_seqlens=meta, o_proj_weight=wo)
        with pytest.raises(RuntimeError, match="tiling context changed"):
            layer(*args, cu_seqlens=meta, o_proj_weight=wo[:128])
        meta = layer.prepare_sequence_metadata((0, 31, 64), 64)
        layer(*args, cu_seqlens=meta, o_proj_weight=wo).sum().backward()
        assert tile.call_count == 4
        lookup.return_value = None
        layer(*args, cu_seqlens=(0, 31, 64), o_proj_weight=wo).sum().backward()
        assert tile.call_count == 4


@cpu_test
def test_live_tiling_context_on_npu_only():
    from hyper_multicore.tasks import _cann_tiling as cann

    with patch.object(cann, "tiling_cache_context", side_effect=[None, ("live",)]):
        assert kda._projection_context(torch.device("cpu")) is None
        assert kda._projection_context(SimpleNamespace(type="npu")) is None
        assert kda._projection_context(SimpleNamespace(type="npu")) == ("live",)


@cpu_test
@pytest.mark.parametrize("mode", ["save", "recompute"])
def test_inference_warmup_then_training(mode):
    """Persistent events, scratch and CP metadata outlive their allocation mode."""
    x = torch.ones(64, 256, dtype=torch.bfloat16, requires_grad=True)
    args = (x, x, x, x, x[:, :2].contiguous(), x)
    layer = kda.MegaKda(num_heads=2, device="cpu", share_pool=False, save_mode=mode)
    with patch.object(kda, "_detect_num_cube_cores", return_value=32), \
         patch.object(torch.accelerator, "current_stream", return_value=SimpleNamespace(stream_id=0)), \
         patch.object(kda, "mega_kda_950_op"):
        with torch.inference_mode():
            assert layer(*args, cu_seqlens=(0, 31, 64)).is_inference()
        with torch.no_grad():
            layer(*args, cu_seqlens=(0, 31, 64))
        layer(*args, cu_seqlens=(0, 31, 64)).sum().backward()
        assert x.grad is not None
        arena = layer._arenas[x.device]
        assert not arena.buffer.is_inference()
        assert not next(iter(arena._cu_ci_cache.values()))[0].is_inference()


@cpu_test
@pytest.mark.parametrize("share", [True, False])
def test_queue_reuse_with_changing_cp_boundaries(share):
    """A new document cut updates records but does not duplicate a worker queue."""
    device = torch.device("cpu")
    layer = kda.MegaKda(num_heads=32, device=device, share_pool=share)
    arena = layer._arenas[device] = kda._ScratchArena(0)
    args = dict(_shape(), cp_size=8, cp_rank=2, has_in_prefix=True, has_out_suffix=True,
                is_varlen=True, seq_num=2, total_chunks=129, seq_chunk_counts=(31, 98))
    buffers = [torch.empty(64)]
    for cut in range(1930, 1960):
        fwd = plan.build_kda950_fwd_plan(**args, output_save=True, last_seg_start=cut)
        res = layer._get_plan_device_resources(fwd, device)
        desc = layer._get_launch_meta(fwd, buffers, device)
        assert res[1].numpy().tobytes() == fwd.subtask_bytes
        if cut == 1930:
            initial, meta = res, desc
        else:
            assert all(res[i] is initial[i] for i in (0, 2, 3))
            assert (res[1] is initial[1]) == share and desc is meta
            if share:
                template = arena.records[fwd.cache_token, None]
                assert res[1].data_ptr() != template.data_ptr()
                assert template.numpy().tobytes() == fwd.subtask_bytes
        if res[4] is not None:
            res[1].index_fill_(0, res[4], cut)
    assert len(layer._plan_device_cache) == 1
    assert len(arena.queues) == int(share)
    assert len(arena.records) == 30 * int(share)
    assert layer._get_launch_meta(fwd, [torch.empty(65)], device) is not meta


@cpu_test
@pytest.mark.parametrize("backward,recompute", [(False, False), (True, False), (True, True)])
def test_layout_rebinding_matches_cold_plan(backward, recompute):
    """Cross chunk boundaries and the short-halo threshold with multiple CP head batches."""
    args = dict(_shape(), num_heads=64, cp_size=8, cp_rank=2, has_in_prefix=True,
                has_out_suffix=True, is_varlen=True, seq_num=2, total_chunks=129)
    cache_name = "_BWD_PLAN_CACHE" if backward else "_FWD_PLAN_CACHE"
    build = plan.build_kda950_bwd_plan if backward else plan.build_kda950_fwd_plan
    cache = OrderedDict()
    with patch.object(plan, cache_name, cache):
        for cut in (1930, 1941, 3101, 8188, 8189, 8191, 1930):
            args.update(last_seg_start=cut, seq_chunk_counts=((cut + 63) // 64, (8192 - cut + 63) // 64))
            if backward:
                args.update(is_recompute=recompute, first_seg_end=cut)
            else:
                args.update(output_save=True)
            result = build(**args)
            assert build(**args) is result
            with patch.object(plan, cache_name, OrderedDict()):
                cold = build(**args)
            assert result == cold
            if cut == 1930:
                initial = result
            elif cut == 1941:
                assert initial.cache_token is not result.cache_token
                assert initial.subtask_bytes != result.subtask_bytes
        assert len(cache) == (2 if backward else 1)


@cpu_test
def test_chunk_index_cache_uses_counts_not_document_offsets():
    """Only the offset vector changes until the per-document chunk counts change."""
    dev = torch.device("cpu")
    arena = kda._ScratchArena(0)
    with patch.object(kda, "_upload_metadata", wraps=kda._upload_metadata) as upload:
        first = arena.get_cu_ci_tensors((0, 1, 128), 64, dev)
        for cut in range(2, 64):
            cu, ci, n, total, counts = arena.get_cu_ci_tensors((0, cut, 128), 64, dev)
            assert cu.tolist() == [0, cut, 128] and ci is first[1]
            assert (n, total, counts) == (2, 3, (1, 2))
        assert upload.call_count == 63
        assert first[1].data_ptr() - first[0].data_ptr() == 512
        changed = arena.get_cu_ci_tensors((0, 65, 128), 64, dev)
        assert changed[1].tolist() == [0, 0, 0, 1, 1, 0]
        assert changed[1] is not first[1]
        assert first[0].tolist() == [0, 1, 128]


@cpu_test
def test_grouped_a2_rebind_uses_each_groups_core_count():
    """Two head groups on an odd number of Cubes have distinct partition sizes."""
    args = dict(_shape(), num_cubes=31, output_save=True, seq_num=3, total_chunks=130,
                is_varlen=True, head_groups=2)
    with patch.object(plan, "_FWD_PLAN_CACHE", OrderedDict()) as cache:
        for counts in ((3, 6, 121), (42, 60, 28), (3, 6, 121)):
            result = plan.build_kda950_fwd_plan(**dict(args, seq_chunk_counts=counts))
            with patch.object(plan, "_FWD_PLAN_CACHE", OrderedDict()):
                assert result == plan.build_kda950_fwd_plan(**dict(args, seq_chunk_counts=counts))
        assert len(cache) == 1


@cpu_test
@pytest.mark.parametrize("mode", ["save", "recompute"])
def test_backward_after_batch_metadata_eviction(mode):
    """Backward must recover its forward's snapshot even after the short batch cache rolls over."""
    x = torch.ones(128, 256, dtype=torch.bfloat16, requires_grad=True)
    args = (x, x, x, x, x[:, :2].contiguous(), x)
    layer = kda.MegaKda(num_heads=2, device="cpu", save_mode=mode)
    cu = torch.tensor([0, 1, 128])
    seen = []

    def submit(buffers, *_):
        bounds = buffers[13].tolist()
        assert buffers[14].tolist() == tiling.build_chunk_indices(bounds)
        seen.append(bounds[1])

    cuts = [1, 65, 5, 66, 8, 67, 15, 64, 127, 31, 92, 61]
    with patch.object(kda, "_detect_num_cube_cores", return_value=32), \
         patch.object(torch.accelerator, "current_stream", return_value=SimpleNamespace(stream_id=0)), \
         patch.object(kda, "mega_kda_950_op", new=submit):
        outputs = []
        for cut in cuts:
            cu[1] = cut
            outputs.append(layer(*args, cu_seqlens=cu))
        cu[1] = 33
        for y in reversed(outputs):
            y.sum().backward()
    assert seen == cuts + cuts[::-1]


@cpu_test
def test_a2_partition_preserves_head_pairs_and_greedy_ties():
    bounds = tiling._compute_a2_balanced_core_bounds
    assert bounds((1, 9), 4, 4) == [2, 4, 6, 8]
    assert bounds((1, 9), 3, 4) == [2, 3, 5, 6]
    counts = [3, 1, 5]
    bounds(counts, 3, 3).clear()
    assert bounds(tuple(counts), 3, 3) == [5, 8, 9]
    counts[0] = 0
    assert bounds(counts, 3, 3) == []
    assert bounds((2, 2), 6, 4) == [4, 8, 10, 12]
    assert bounds((1, 0), 6, 2) == []
    assert bounds((1,), 3, 3) == []


@cpu_test
def test_subtask_padding_matches_native_slot():
    rec = tiling.Kda950SubtaskRecordC()
    rec.kind, rec.flags = 3, 7
    rec.buf_idx[:] = [1, 12] + [tiling.KDA950_INVALID_BUF] * (len(rec.buf_idx) - 2)
    rec.extra_u64[0] = 1 << 45
    rec.tiling_bytes[:3] = [11, 0, 99]
    assert tiling.pack_subtask_record(
        kind=3, flags=7, buf_indices=(1, 12), extra_u64=(1 << 45,), tiling_bytes=bytes([11, 0, 99]),
    ) == bytes(rec)


@cpu_test
@pytest.mark.parametrize("backward,recompute", [(False, False), (True, False), (True, True)])
def test_document_count_changes_reuse_schedule_and_match_fresh_workspace(backward, recompute):
    """Resize A3 windows, A6 partials and the beta Stream-K workspace, including A→B→A."""
    args = dict(_shape(), is_varlen=True, low_rank_hidden=4096, o_proj_n_out=4096,
                cp_size=8, cp_rank=2, has_in_prefix=True, has_out_suffix=True)
    if backward:
        build, key = plan.build_kda950_bwd_plan, "_BWD_PLAN_CACHE"
        args.update(is_recompute=recompute, project_qkv=True, project_beta=True, input_width=4096,
                    weight_grads=(True,) * 4, beta_stream=(bytes(64), 1, 4096))
    else:
        build, key = plan.build_kda950_fwd_plan, "_FWD_PLAN_CACHE"
        args.update(output_save=True, qkv_width=4096, b_proj_width=4096,
                    o_proj_blocks=kda._build_bf16_proj_blocks(8192))
    cuts = (0, 2048, 8192)
    with patch.object(plan, key, OrderedDict()) as cache:
        for cu in (cuts, (0, 2049, 8192), (0, 1, 63, 67, 4095, 8192), (*range(4096), 8192), cuts):
            counts = tuple((b - a + 63) // 64 for a, b in zip(cu, cu[1:]))
            args.update(seq_num=len(counts), total_chunks=sum(counts), seq_chunk_counts=counts, last_seg_start=cu[-2])
            args["first_seg_end" if backward else "local_cu"] = cu[1] if backward else cu
            result = build(**args)
            with patch.object(plan, key, OrderedDict()):
                assert result == build(**args)
        assert len(cache) == 1


@cpu_test
@pytest.mark.parametrize("mode", ["save", "recompute"])
def test_cp_state_storage_follows_document_edges(mode):
    """Rotate edge directions with the same local chunk count on one shared arena."""
    from contextlib import nullcontext

    x = torch.ones(64, 256, dtype=torch.bfloat16, requires_grad=True)
    with patch.object(kda.dist, "is_initialized", return_value=True), \
         patch.object(kda.dist, "get_world_size", return_value=4), patch.object(kda.dist, "get_rank", return_value=1):
        layer = kda.MegaKda(num_heads=2, device="cpu", cp_size=4, cp_rank=1, save_mode=mode)
    pool = SimpleNamespace(send=torch.empty(512), recv=torch.empty(512))
    with patch.object(kda, "_detect_num_cube_cores", return_value=32), \
         patch.object(torch.accelerator, "current_stream", return_value=SimpleNamespace(stream_id=0)), \
         patch.object(kda.FsCpShmemPool, "get_buffers", return_value=pool), \
         patch.object(kda.FsCpShmemPool, "submission", return_value=nullcontext()), \
         patch.object(kda, "mega_kda_950_op") as launch:
        for start, end in ((64, 128), (32, 128), (32, 160), (64, 160), (64, 128)):
            y = layer(x, x, x, x, x[:, :2].contiguous(), x, cu_seqlens=(0, start, 96, end, 256))
            fwd = launch.call_args.args[0]
            y.sum().backward()
            bwd = launch.call_args.args[0]
            assert fwd[-1].nbytes == (2 * 2 * 128 * 128 * 4 if start < 64 else 512)
            assert bwd[-2].nbytes == (2 * 2 * 128 * 128 * 2 if end > 128 else 512)
            assert bwd[-1].nbytes == (fwd[-1].nbytes if mode == "recompute" else 512)
            assert fwd[-4].nbytes == 2 * 3 * 3 * 128 * 2


@cpu_test
def test_rotating_layouts_reuse_readonly_bindings_and_evict_safely():
    device = torch.device("cpu")
    layer = kda.MegaKda(num_heads=32, device=device)
    arena = layer._arenas[device] = kda._ScratchArena(0)
    args = dict(_shape(), cp_size=8, cp_rank=2, has_in_prefix=True, has_out_suffix=True,
                is_varlen=True, seq_num=2, total_chunks=129, output_save=True)
    with patch.object(plan, "_FWD_PLAN_CACHE", OrderedDict()), \
         patch.object(kda, "_upload_records", wraps=kda._upload_records) as upload:
        for i, cut in enumerate([10, 11, 12, 11, 10, 11, *range(13, 110), 11]):
            counts = ((cut + 63) // 64, (8192 - cut + 63) // 64)
            opts = dict(args, last_seg_start=cut, seq_chunk_counts=counts, total_chunks=sum(counts))
            result = plan.build_kda950_fwd_plan(**opts)
            data = layer._get_plan_device_resources(result, device)
            if i == 1:
                saved = result
            elif i in (3, 5):
                assert result is saved and upload.call_count == 3
            assert data[1].numpy().tobytes() == result.subtask_bytes
            data[1].index_fill_(0, data[4], i + 9)
        assert result == saved and result.cache_token is not saved.cache_token
        assert len(arena.records) == plan.BINDING_LIMIT
        assert len(layer._plan_device_cache) == len(arena.queues) == 1


@cpu_test
@pytest.mark.parametrize("recompute", [False, True])
@pytest.mark.parametrize("stream", [False, True])
def test_packed_backward_rebinds_rows_without_reusing_gemm_shapes(recompute, stream):
    args = dict(_shape(), is_varlen=True, low_rank_hidden=4096, o_proj_n_out=4096,
                cp_size=8, cp_rank=2, has_in_prefix=True, has_out_suffix=True, seq_num=2,
                is_recompute=recompute, project_qkv=True, project_beta=True, input_width=4096,
                weight_grads=(True,) * 4)
    build = plan.build_kda950_bwd_plan
    with patch.object(plan, "_BWD_PLAN_CACHE", OrderedDict()) as cache:
        for rows in (8192, 8193, 16384, 8192, 4096, 3968, 2048, 512, 384):
            cut = rows // 3
            counts = ((cut + 63) // 64, (rows - cut + 63) // 64)
            tile = (bytes([rows % 251]) * 64, rows % 2, rows * 4) if stream else None
            args.update(seq_len=rows, total_chunks=sum(counts), seq_chunk_counts=counts,
                        last_seg_start=cut, first_seg_end=cut, beta_stream=tile)
            warm = build(**args)
            with patch.object(plan, "_BWD_PLAN_CACHE", OrderedDict()):
                assert warm == build(**args)
            if rows >= 8192:
                assert len(cache) == 1
