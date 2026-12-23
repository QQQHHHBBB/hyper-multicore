# MegaKDA（Ascend 950DT / Arch35）

`MegaKda` 在 Ascend 950DT（`arch35 / DAV_3510`）上以 AIMix 持久核执行 Kimi Delta Attention（KDA）。整层覆盖短卷积与 SiLU、分块递推、上下文并行（CP）状态交换与归并、Gated-RMSNorm 和相应反向。调用方还可传入 Q、K、V、B、双低秩 F/G 和 O 的权重，将这些投影及梯度纳入同一调度。

`MegaKda` 在 Ascend 950DT（`arch35 / DAV_3510`）上以单次 AIMix 持久核执行 Kimi Delta Attention（KDA）整段非 Linear 训练计算：将 Q/K/V 短卷积与 SiLU 激活、KDA 分块正反向递推、跨卡上下文并行（CP）状态交换与归并、输出 Gated-RMSNorm 及 Beta Sigmoid 反向统一组织在同一持久核内，外围保持 `BSND/TND`（token-major）零转置衔接。

已有注意力层只需替换分块注意力时，可从[纯注意力入口](#只执行分块注意力)开始。详细架构设计与实测评估见 [MegaKDA 设计文档](design/mega_kda_design.md)。

硬件与软件要求为 Ascend 950DT（`arch35 / DAV_3510`），CANN 9.2.2，上游算子源码锁定 `flashserve/flash-linear-attention-npu`（分支 `v26.11.0`，Tag `v26.11.0-release`，版本 `26.11.0`，`commit: b2155d74d3e925c540c4b80d27e8d75846549214`）与 `cann/catlass`（`41bf90da65`）。

## 构建参数

构建 `arch35` 算子包时，需通过 `--fla-npu-source` 与 `--catlass-source`（或对应环境变量 `HP_FLA_NPU_SOURCE`、`HP_CATLASS_SOURCE`）指定锁定版本的本地源码目录，其余构建步骤遵循 [构建与安装](build.md)。

## 基本用法

```python
import torch
import torch_npu

from hyper_multicore.modules.mega_kda import MegaKda

device = torch.device("npu:0")
torch.npu.set_device(device)

# H、D、S 分别为注意力头数、单头维度与本地序列长度
H, D, S = 32, 128, 512
core = MegaKda(
    num_heads=H,
    head_dim=D,
    save_mode="save",  # 可选 "save" 或 "recompute"
    cp_size=1,
    cp_rank=0,
    cp_group=None,
    device=device,
)

# 外部投影输出（token-major BF16）
q_p = torch.randn(1, S, H * D, device=device, dtype=torch.bfloat16, requires_grad=True)
k_p = torch.randn(1, S, H * D, device=device, dtype=torch.bfloat16, requires_grad=True)
v_p = torch.randn(1, S, H * D, device=device, dtype=torch.bfloat16, requires_grad=True)
g_p = torch.randn(1, S, H * D, device=device, dtype=torch.bfloat16, requires_grad=True)
b_p = torch.randn(1, S, H, device=device, dtype=torch.bfloat16, requires_grad=True)
go_p = torch.randn(1, S, H * D, device=device, dtype=torch.bfloat16, requires_grad=True)

# 定长：cu_seqlens=None；变长：传入全局（或单卡）累计长度序列，如 [0, ..., S]
out = core(q_p, k_p, v_p, g_p, b_p, go_p, cu_seqlens=None)
loss = out.float().square().mean()
loss.backward()
```

## 输入和梯度

令 H 为头数，D 固定为 128，S 为本卡序列长度。输入都在同一 NPU 上。
`q`、`k`、`v`、`g` 和 `g_out` 为 BF16，形状为 `[S, H*D]` 或 `[1, S, H*D]`。

连续的 `[T,H,D]`（TND）或 `[1,S,H,D]`（BSND）可用 `flatten(-2)` 合并头和通道，无需转置。核内投影直接传 `[T,K]` 或 `[1,S,K]` 的 `hidden_states`。两种表示在本卡有效 token、文档边界和投影形状相同时共用调度。定长或变长由实际边界决定。整层不直接接收四维 Q/K/V。若 B 大于 1，应先去除 padding，按文档顺序打包并提供真实的全局 `cu_seqlens`，再按 CP 连续等分。独立文档不能共享卷积历史或递推状态。

默认 `beta_mode="scalar"`，`beta` 的最后一维为 H。构造 `MegaKda` 时指定 `beta_mode="channel"` 可启用逐通道 beta，最后一维为 H*D。两种模式的其他维度均与 q 一致，输入为 BF16 logits。逐通道模式支持双低秩 F/G 投影。非连续输入会在入队前连续化。
默认要求 S 为正，启用上下文并行时每个 rank 至少提供 3 个 token。若传入卷积初态且所有文档均为空，允许 S 为 0，返回空输出，反向梯度均为零。
可选的 `cu_seqlens` 为全局文档边界，从 0 到 `S * cp_size`，所有 rank 传相同内容。默认要求严格递增。传入卷积初态时允许相邻边界相同，表示空文档。

同一批次有多层共享边界时，可以在投影前调用 `meta = core.prepare_sequence_metadata(cu_seqlens, seq_len=S)`，其中 S 是本卡 token 数。各层通过 `cu_seqlens=meta` 复用这份不可变快照。优先传 CPU 边界或 Python 序列，传入 NPU Tensor 会在准备时回读一次。直接把 NPU Tensor 传给各层仍会逐次回读。文档边界变化时重新准备，不能跨 CP rank、组大小或分片长度复用。

模块按边界值、本卡长度、CP 组大小和 rank 自动复用文档切分结果。直接传入的张量会按当前值重新读取。快照保存本批次的 eager 编译配置。投影使用 CANN 分块时，模块在复用设备任务前核对当前配置，发现变化会提示重新准备快照。请在同一批次从正向到反向保持 OPP 路径、确定性设置及 TBE 上下文不变。配置变化后重新准备快照即可。直接传入边界的融合投影在每次正向读取当前配置，反向复用本次正向的选择。

可选的输入投影调用为 `layer(None, None, None, g, beta, g_out, hidden_states=x, qkv_proj_weights=(wq, wk, wv))`。三份无偏置 BF16 权重均为 `[H*128, K]`。前向按 token 块做全 K 投影，用原 ShortConv 处理已就绪的行。CP 先投影最后一块以提供卷积历史。尾块按一轮输出 tile 切分，非整轮的余数并入尾块。以 32 个 Cube、H=32、D=128 为例，每轮有 16 个输出列块和 2 个行块，覆盖 512 行。1K 会拆为尾部 512 行和主体 512 行，少于两轮时保留整段。在 CP 下，Halo 只等待尾块的 Q、K、V 三个投影完成。宽度为 4 的卷积只传递最后 3 行历史，文档起点之前的历史补零。反向在卷积梯度和边界回传就绪后，在核内执行三路投影的 dX、dW。投影权重梯度由调用方跨 CP 汇总。

传入 `b_proj_weight` 时，令 `beta=None`，模块在核内计算无偏置 BF16 投影 `hidden_states @ b_proj_weight.T`，再沿用原有的 sigmoid 及梯度链路。标量模式的权重为 `[H, K]`，逐通道模式为 `[H*128, K]`。可独立使用，也可同时融合所有输入和输出投影。

```python
y = layer(None, None, None, None, None,
          hidden_states=x, qkv_proj_weights=(wq, wk, wv),
          b_proj_weight=wb, low_rank_gate_weights=(fa, fb, ga, gb),
          o_proj_weight=wo, cu_seqlens=meta)
```

若希望保持 B 的原生矩阵乘实现，可以先计算 BF16 logits，再传入 `beta`。不要在外部做 sigmoid。QKV、双低秩 F/G 和 O 仍可融合。

```python
beta = torch.mm(x, wb.T)  # x 为二维 [S, K]
y = layer(None, None, None, None, beta,
          hidden_states=x, qkv_proj_weights=(wq, wk, wv),
          low_rank_gate_weights=(fa, fb, ga, gb),
          o_proj_weight=wo, cu_seqlens=meta)
```

启用输出投影时，默认将至少 2048 行的输入分成两个连续窗口，首窗向上对齐到 512 行。较短的输入使用一个窗口。可用 `proj_block_rows` 指定窗口行数，例如传入 1024 恢复原有的分块。每个窗口在全部头完成归一化后启动输出投影。

各投影复用同一个 BF16 GEMM。双低秩与 QKV、B 同时启用时，共享输入的梯度按 F、G、V、K、Q、B 的顺序在核内逐次累加，每次舍入到 BF16。这样保留了先在外部算 B 再调用 QKV 融合模块时的加法顺序。其他外部计算图可能使用不同的加法顺序。原生矩阵乘和核内 GEMM 对窄矩阵的归约顺序可能不同。即使投影输出一致，权重梯度也可能出现差异。应在目标形状和软件版本上分别核对输出、输入梯度和参数梯度。需要保留外部 B 投影的归约顺序时，继续传入 `beta`。更换版本时请同步更新设备算子与 Python 包。

三个深度卷积权重各有 `H*D` 行、4 个抽头，可保留单例输入通道。
归一化权重为 `[D]`。这些权重均使用 BF16。
`A_log` 为 `[H]`、`dt_bias` 为 `[H*D]`，两者必须保留 FP32。
对整个模块调用 `.bfloat16()` 会破坏这两个参数的类型约定。
构造模块时直接指定 NPU 设备并使用默认 dtype 即可。

已在外部生成衰减门 `g` 时，提供 `g_out` 或同时提供 `hidden_states` 和 `g_proj_weight`，两种方式互斥。
后者融合 G 投影，输入宽度为 K，权重形状为 `[H*D, K]`。
可选的 `o_proj_weight` 为 `[N, H*D]`，将返回值的最后一维变为 N。
**自动选择投影分块**。在可用的 eager TBE 环境中，融合投影自动查询 CANN MatMulV3，在同一编译配置下复用兼容的分块。缺少 TBE、使用图上下文或调优库时沿用内置分块。两种保存模式使用相同的选择规则。

- 标量 beta 的投影和权重梯度分别查询 CANN MatMulV3。匹配单轮 Stream-K 模板时，Cube 按原生 K 分段生成 FP32 部分和，Vector 按原顺序归并后舍入到 BF16。B 的输入梯度仍走完整 K。该路径会用到每个 Cube 256 KiB 的临时空间，前向与 Prepare 复用，反向单独预留。
- 单卡 token 数按 16 行不对齐时，标量 B 的权重梯度在核外用原生矩阵乘计算。前向和输入梯度保持融合。显式卷积初态的例外见下文。
- 其余投影可以复用兼容的完整 K 基本块。未知模板或不兼容的 Stream-K 几何沿用完整 K 路径，可能与核外舍入顺序不同。对齐要求严格时，应核对目标版本、输入形状和计算图，必要时保留核外 B。
训练支持 `save` 和 `recompute`。关闭梯度或没有任何可求导输入和参数时使用推理路径。

**可选的 Q/K/V 卷积初态**

`MegaKda.forward(initial_state=...)` 接受三元组 `(q_history, k_history, v_history)`。每个张量与输入同设备，使用 FP32，形状为 `[N, 4, H*128]`。也可沿第 1 维堆叠成一个 `[N, 3, 4, H*128]` 的张量。N 是全局文档数，包括空文档。省略 `cu_seqlens` 时 N 为 1。

每篇文档的第 0 行为占位行，算子仅读取第 1～3 行。三行依次对应卷积之前的三个原始 token，从旧到新。初态只参与卷积，`MegaKdaChunk` 的注意力矩阵初态使用独立接口。

```python
# 两篇文档，Q/K/V 的最后一维均为 H*128
states = tuple(torch.zeros(2, 4, H * 128, dtype=torch.float32, device=q_p.device,
                           requires_grad=True) for _ in range(3))
bounds = (0, 64, S * core.cp_size)
y = core(q_p, k_p, v_p, g_p, b_p, go_p, cu_seqlens=bounds, initial_state=states)
d_initial_state = torch.autograd.grad(y, states, grad_outputs=torch.ones_like(y))
```

显式提供 `initial_state` 时，模块先用 PyTorch Linear 计算传入权重对应的 QKV 与 B，保留完整三路卷积对 FP32 历史的处理和梯度。此时 QKV 与 B 的投影在核外执行。含空文档的边界请直接通过 `cu_seqlens` 传入，普通预处理快照要求边界严格递增。

使用 `loss.backward()` 时可从三个叶张量的 `.grad` 取得相同形状的 FP32 梯度。占位行和空文档梯度均为零。需要零初态处的梯度时，请显式传入可求导的零张量。省略 `initial_state` 会沿用现有卷积路径。带初态时，前向按 FP32 累加，反向按参考卷积约定先将激活前的值舍入到 BF16，再以 FP32 计算 SiLU 导数。

CP 模式下所有 rank 传入相同的全局初态。文档跨卡时，后续卡优先使用前卡真实 token 补齐窗口。若前卡只有 1 或 2 个该文档的 token，仍从显式初态补足余下位置。反向通过现有 Halo 将跨卡贡献返回，只有包含文档起点的 rank 保留该文档的初态梯度。需要在每个 rank 获取全部文档的梯度时，由调用方对这些梯度做一次 CP 组求和。`reduce_param_grads` 只控制参数梯度。

**双低秩投影**。输入 `x` 为 BF16，形状为 `[S, K]` 或 `[1, S, K]`。F、G 各自先投影到 128 维，再扩展至 `H*128`。两路均无偏置。按 PyTorch Linear 顺序传入权重，A 形状为 `[128, K]`，B 为 `[H*128, 128]`。可以传入外部 beta 或使用上述 B 投影。可选传入 O 投影权重。

```python
y = layer(q, k, v, None, beta, hidden_states=x,
          low_rank_gate_weights=(f_a.weight, f_b.weight, g_a.weight, g_b.weight),
          o_proj_weight=o_proj.weight)
```

此时不可再传入已计算的门值或 `g_proj_weight`。这些投影权重的梯度均为本地贡献。CP 训练中，F 在 A1 之前完成。发送所需的状态摘要就绪后，G 的两级投影可与前向状态交换重叠。反向将已就绪的 G 梯度安排在状态交换期间，F 梯度在 A6 后计算。两路对输入的梯度在返回前相加。

构造 `MegaKda` 时用 `reduce_param_grads` 指定三个卷积权重、归一化权重、`A_log` 和 `dt_bias` 的梯度归约方式。

- 默认值 `True` 保留算子内部的 CP 求和。调用方应避免再次累加同一 CP 组的梯度。
- 当 FSDP 的参数归约组覆盖整个 CP 组时，设置 `reduce_param_grads=False`。算子只写回本卡的参数梯度，由框架统一归约。移除额外的 CP 求和及其对应的除以 CP 大小的补偿，保留框架原有的损失缩放。

两种模式下，调用方持有的 G/O 投影权重都返回本卡贡献，由调用方跨 CP 归约一次。状态交换和卷积边界通信始终按序列依赖执行。

## 只执行分块注意力

已经在外部完成卷积的模型可以用 `MegaKdaChunk`。它接受 Q、K、V、衰减门和 beta，返回注意力输出与可选终态。卷积、输出门、RMSNorm 和全部投影由调用方负责。模块自身没有可训练参数。前反向缓存由 autograd 管理，调用方无需传递其他算子的内部缓存。

以下示例使用逐通道 beta、两个非空文档和一个空文档。输入和权重都保留梯度，终态可直接参与损失计算。

```python
import torch
import torch_npu
from hyper_multicore.modules.mega_kda import MegaKdaChunk

device = torch.device("npu:0")
torch.npu.set_device(device)
T, H, D = 512, 32, 128
chunk = MegaKdaChunk(H, device=device)
q, k, v, g, beta = [
    torch.randn(T, H, D, device=device, dtype=torch.bfloat16, requires_grad=True)
    for _ in range(5)
]
a_log = torch.zeros(H, device=device, dtype=torch.float32, requires_grad=True)
bias = torch.zeros(H * D, device=device, dtype=torch.float32, requires_grad=True)
h0 = torch.zeros(3, H, D, D, device=device, dtype=torch.float32, requires_grad=True)
out, ht = chunk(
    q, k, v, g, beta, a_log=a_log, dt_bias=bias, scale=D ** -0.5,
    layout="TND", cu_seqlens=(0, 191, 191, T), initial_state=h0,
    return_output_final_state=True, enable_recompute=True,
)
(out.float().square().mean() + ht.square().mean()).backward()
```

| 项目 | 约定 |
| --- | --- |
| 布局 | Q、K、V 为同形状 BF16 张量。支持 `TND`、`NTD`、`BSND` 和 `BNSD`，其中 N 表示头数 H。优先使用 token 在前的布局。D 为 128，分块大小为 64。 |
| 衰减门和 beta | `g` 与 Q 同形状。逐通道 beta 与 Q 同形状，标量 beta 省略末尾 D。支持 BF16 或 FP32。输入为预处理前的值时，内部执行 Q/K 归一化和 beta 的 sigmoid。 |
| 参数与缩放 | 内部预处理需要 FP32 的 `a_log[H]`，可选 FP32 的 `dt_bias[H*D]` 或 `dt_bias[H,D]`。默认 `scale=1.0`，需要标准缩放时显式传入 `D ** -0.5`。 |
| 门控选项 | `lower_bound` 默认为 -5，传入 `None` 使用 softplus。`allow_neg_eigval=True` 将有效 beta 乘 2。FP32 辅助输入、softplus 和标量 beta 的双倍模式使用外部预处理。 |
| 外部预处理 | 传入 `fuse_preprocess_in_kernel=False` 时，调用方提供已归一化的 Q/K、逐步对数衰减量和有效标量 beta，省略 `a_log` 与 `dt_bias`。逐通道模式若在外部预处理，需先用 `sqrt(beta_eff + 1e-10)` 同时缩放 K 和 V，再传入全 1 的标量 beta。 |
| 文档边界 | `cu_seqlens` 为从 0 到全局 token 数的非递减整数序列。可传 Python 序列或 CPU 整数张量。可选 `chunk_indices` 按文档号和文档内块号成对展平。多批次定长输入各自独立，传入边界时须先展平批次。 |
| 初态与终态 | 单卡可提供 FP32 的 `initial_state[文档数,H,D,D]`。空文档的终态沿用初态，未提供初态时为零。默认返回 `(out, None)`。启用 `return_output_final_state` 后返回 FP32 终态。 |
| 训练 | `enable_recompute=True` 为默认值，可设为 `False` 以保存中间结果。使用 `torch.no_grad()` 执行推理。参数梯度始终为本卡贡献，需由框架按训练拓扑统一归约。 |

多卡调用时显式传入 `cp_size`、`cp_rank` 和 `cp_group`。每张卡持有一个等长的连续分片，批次为 1，所有卡传入相同的全局文档边界。状态由 CP 协议管理，此时不能传入初态或请求显式终态。纯注意力不需要卷积的三个历史 token，可以处理每卡仅 1 或 2 个 token 的分片。

同组同头数的 `MegaKdaChunk` 与 `MegaKda` 可共用通信区。此时两者采用相同的状态通信策略，整层设置 `reduce_param_grads=False`，各 rank 的调用顺序保持一致。状态交换和卷积边界交换分别计数，跳过卷积的调用只推进状态交换。

## 通信策略

在 HCCL 进程组初始化后创建 CP 模块。单机验证范围为 CP1、2、4、8。

`MegaKda` 通过 `cp_group` 选择进程组。只传进程组时自动推断大小与组内 rank。
显式传 `cp_size` 和 `cp_rank` 时，两者需要与实际组一致。多卡省略组时使用 WORLD。
CP 大小为 1 到 128 之间的 2 的幂。CP1 不通信。
`num_cube_cores` 可省略，显式值必须与设备实际启动核数一致。

状态交换只覆盖同一文档实际跨越的连续 rank。文档恰好在分片边界结束时，两侧无需为该文档交换状态。
单卡内的文档跳过跨卡状态计算与归并。定长输入视作一个跨全组的文档。卷积边界和参数梯度仍按各自的协议处理。

| cp_mode | 跨卡状态交换 |
| --- | --- |
| `auto` | 每个文档单独选择。跨 2 到 8 卡且向量工作者数不少于文档覆盖的卡数时使用 Direct AllGather，其他跨卡文档使用倍增 PrefixSum |
| `allgather` | 强制按文档直接交换。要求整个 CP 组不超过 8 卡，且向量工作者数不少于全组卡数 |
| `prefix_sum` | 强制按文档做倍增扫描并传递最终状态。仅跨两卡的文档只需最后一跳 |

同一组可以在 `auto` 下随文档边界改变状态交换方式，无需释放通信池。所有 rank 都要使用相同的全局文档边界和分片长度。

启用内部参数归约时，CP 不超过 8 且向量工作者总数至少为 CP 的两倍时使用 Direct AllGather 并按 rank 顺序求和。
其他配置使用 Butterfly AllReduce。H 不超过 64 时融合打包与归约，较大头数单独打包。
同一进程组内所有 rank 需要按相同顺序使用相同的头数和策略。
改变序列长度或训练保存模式不会切换参数协议。同组同头数的层共享通信池，切换参数归约方式前需完成所有反向，并在所有 rank 上调用下节的 `release_all()`。

## 资源与退出

首次建池会检查各 peer 的 MTE 可达性，缺失时全组在训练内核启动前报错。
独占目标队列的批量传输仅在该 peer 支持 UDMA 且至少有两个可用 QP 时使用双 QP。
单 QP、纯 MTE 和多工作者并发写同一 peer 的路径使用 MTE。
跨卡状态接收方在同一条流上完成上一轮读取后，向本轮发送方发布可写代次。卷积边界和参数梯度仍在接收方消费完成后发送 ACK。
前向与反向各使用两个接收区，代次即将超出 int32 时全组排空并重置。

变长批次可以逐步改变文档边界。模块会重新核对通信范围、短尾分支和分块信息，复用相同的执行队列。本卡长度和任务依赖不变时，文档数、chunk 数及各输出窗口的 chunk 范围可以变化。模块按本批次更新分核、工作区大小和偏移。无跨卡入边时省去 H0，无出边时省去 dHT。即使各文档的 chunk 数保持不变，卷积和状态计算仍使用本批次的实际 token 边界。多批前向后再反向时，每批使用各自的边界快照。可以先在 `torch.inference_mode()` 下预热同一个模块，再回到训练。

完整层的变长反向中，标量 beta 路径可在不同本卡长度间复用相同的任务依赖。卷积分块、梯度累加参与核数或窄矩阵分块改变时，会重新匹配模板。每次按实际长度绑定 MatMul 形状、Stream-K 参数、工作区和梯度偏移。相同的文档布局可以复用只读记录，缓存有容量上限。不同层的可写记录、同步事件和通信代次相互隔离。复用队列不代表 ACLNN 执行器一定命中。

同一模块在每台设备上固定使用一条流。`share_pool=True` 允许同设备同流的层复用临时工作区。
`share_pool=False` 为本层保留独立临时工作区。反向需要保存的激活始终独立分配。
相同组和头数的对称通信区仍要求串行使用同一条流。
首次建池确定堆预算。每次新增头数规格前，各 rank 会核对剩余容量与收发区的总需求。
容量不足时全组拒绝新增规格，已建的池仍可使用，运行中不会自动扩堆。
例如先建 H32 的默认 512 MiB 堆无法同时容纳 H96。可在所有反向完成后集体释放，再按需优先建较大的规格。

训练完成后，所有 rank 在销毁进程组前调用以下清理接口。切换实际状态协议前同样需要完成全部反向并集体释放旧池。

```python
from hyper_multicore.modules.mega_kda import MegaKda
from hyper_multicore.modules.mega_kda.cp_shmem import FsCpShmemPool

core = MegaKda(
    num_heads=H,
    head_dim=D,
    save_mode="save",
    cp_size=world_size,
    cp_rank=rank,
    cp_group=cp_group,
    device=device,
)
# 训练结束或销毁进程组前释放 SHMEM 资源
FsCpShmemPool.release_all()
```
