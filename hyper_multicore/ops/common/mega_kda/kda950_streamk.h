// Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "blaze/gemm/kernel/kernel_matmul_streamk.h"
#include "blaze/gemm/block/block_scheduler_matmul_streamk.h"

namespace MulticoreKda950 {
// Compact subset of the arch35 basic Stream-K template, checked by the host.
struct StreamKTile {
  uint32_t m, n, k, baseM, baseN, baseK, singleK, kL1;
};
static_assert(sizeof(StreamKTile) == sizeof(Kda950Bf16GemmTiling));

template <class A, class B>
__aicore__ static __attribute__((noinline)) void RunStreamK(const StreamKTile &t, uint32_t lane, uint32_t workers,
                                                     GM_ADDR a, GM_ADDR b, GM_ADDR out, GM_ADDR workspace,
                                                     uint32_t cacheMode) {
  using ND = asc::te::nd_ext_layout_ptn;
  using Shape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
  using Policy = Blaze::Gemm::MatmulMultiBlockWithStreamK<Blaze::Gemm::MatMulL0C2Out::ON_THE_FLY>;
  using Mmad = Blaze::Gemm::Block::BlockMmad<Policy, bfloat16_t, A, bfloat16_t, B, bfloat16_t, ND, float, ND>;
  using Epilogue = Blaze::Epilogue::Block::BlockEpilogueMatmulStreamK<float, bfloat16_t, Policy>;
  using Scheduler = Blaze::Gemm::Block::BlockSchedulerMatmulStreamK<Shape>;
  using Kernel = Blaze::Gemm::Kernel::GemmUniversal<Shape, Mmad, Epilogue, Scheduler>;
  constexpr uint32_t ratio = 2;
#ifdef __DAV_CUBE__
  const uint32_t cubes = workers;
#else
  const uint32_t cubes = workers / ratio;
#endif
  typename Kernel::Params params{{t.m, t.n, t.k, 1},
      {a, b, out, nullptr, nullptr, workspace, t.baseM, t.baseN, t.kL1, t.baseM, t.baseN, t.baseK, 2, 1},
      {out, workspace}, {cubes, t.baseM, t.baseN, t.baseK, t.singleK, t.kL1, 0, cacheMode}};
  AscendC::TPipe pipe;
  Kernel kernel;
  kernel.template Run<true>(params, lane, ratio);
  AscendC::PipeBarrier<PIPE_ALL>();
}
}  // namespace MulticoreKda950
