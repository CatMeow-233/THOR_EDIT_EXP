"""单卡 BF16 NorMuon。显式创建优化器才启用，所有 FP32 权重计算均为临时值。"""

from __future__ import annotations

import math
from collections.abc import Iterable
from contextlib import ExitStack
from functools import partial

import torch
from torch import Tensor, nn
from torch.nn import functional as F

# #138 Track 2 o0 的最后一步收窄奇异值带宽。o2 在 [0.01, 1] 上递推
# Remez 奇五次式，后继区间 [1-e, 1+e]，前三步输出系数已除以 1.01。
_POLAR = {
    "ns5": ((3.4445, -4.775, 2.0315),) * 4 + ((1.875, -1.25, 0.375),),
    "polar_express_4": (
        (8.013236151037878, -23.386564682004224, 17.273417574095287),
        (3.6005797566921176, -2.694976976840502, 0.5312339488389715),
        (2.634950480967424, -1.9575787345392321, 0.4481350564320802),
        (1.956171638884453, -1.337507745944071, 0.3838527013298793),
    ),
}
_BLOCK = 128
_ADAM_TILE = 1 << 20


def stochastic_round_bf16(value: Tensor) -> Tensor:
    """以 FP32 尾数低 16 位决定进位概率。无偏范围限于 BF16 有限值域。"""
    x = value.float().contiguous()
    bits = x.view(torch.int32)
    noise = torch.randint_like(bits, low=0, high=65536)
    rounded = ((bits + noise) & -65536).view(torch.float32)
    return torch.where(torch.isfinite(x), rounded, x).bfloat16()


def polar_factor(matrix: Tensor, method: str = "ns5") -> Tensor:
    """沿短轴构造 Gram 矩阵，返回 FP32 近似极因子。支持批量矩阵。"""
    if method not in _POLAR or matrix.ndim < 2:
        raise ValueError("需要矩阵及 ns5 或 polar_express_4")
    tall = matrix.size(-2) > matrix.size(-1)
    x = (matrix.mT if tall else matrix).float()
    x = x / x.square().sum((-2, -1), keepdim=True).sqrt().clamp_min(1e-7)
    for a, b, c in _POLAR[method]:
        gram = x @ x.mT
        x = a * x + (b * gram + c * (gram @ gram)) @ x
    return x.mT if tall else x


def _quantize(momentum: Tensor) -> tuple[Tensor, Tensor]:
    """按行分块，尾块独立缩放。持久编码不含填充位。"""
    rows, cols = momentum.shape
    tail = -cols % _BLOCK
    values = F.pad(momentum, (0, tail)) if tail else momentum
    blocks = values.view(rows, -1, _BLOCK)
    scale = blocks.abs().amax(-1).clamp_min(1e-30) / 127
    codes = (blocks / scale.unsqueeze(-1)).round().clamp_(-127, 127)
    return codes.reshape(rows, -1)[:, :cols].to(torch.int8), scale


def _dequantize(codes: Tensor, scale: Tensor) -> Tensor:
    rows, cols = codes.shape
    tail = -cols % _BLOCK
    values = F.pad(codes, (0, tail)) if tail else codes
    return (values.view(rows, -1, _BLOCK) * scale.unsqueeze(-1)).reshape(rows, -1)[:, :cols]


def _split_params(
    model: nn.Module | Iterable[nn.Parameter],
    adamw_params: Iterable[nn.Parameter],
    momentum_dtype: str,
) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    if momentum_dtype not in ("bf16", "int8_block"):
        raise ValueError("momentum_dtype 仅支持 bf16 或 int8_block")
    adam = set(adamw_params)
    if isinstance(model, nn.Module):
        for layer in model.modules():
            if isinstance(layer, (nn.Embedding, nn.EmbeddingBag)):
                if layer.sparse and layer.weight.requires_grad:
                    raise ValueError("AdamW 需要稠密的嵌入梯度")
                adam.add(layer.weight)
        model = model.parameters()
    params = dict.fromkeys(model)
    if not params.keys() >= adam:
        raise ValueError("adamw_params 含模型外的参数")
    matrices, others = [], []
    for p in params:
        if not p.requires_grad:
            continue
        if p.dtype != torch.bfloat16 or p.layout != torch.strided or not p.numel():
            raise ValueError("需要非空、稠密的 BF16 可训练参数")
        (matrices if p.ndim == 2 and p not in adam else others).append(p)
    if not matrices and not others:
        raise ValueError("没有可训练参数")
    return matrices, others


def estimate_persistent_bytes_per_param(
    model: nn.Module | Iterable[nn.Parameter],
    *,
    momentum_dtype: str = "bf16",
    inplace: bool = False,
    adamw_params: Iterable[nn.Parameter] = (),
) -> float:
    """全部可训练参数完成更新后的张量字节数 / 参数量，绑定权重只算一次。

    常规模式计入完整 BF16 .grad，inplace 模式按消费后计。均不计当前反传的
    临时梯度、激活、算子工作区、分配器碎片、Python 元数据及冻结参数。
    """
    matrices, others = _split_params(model, adamw_params, momentum_dtype)
    n_adam = sum(p.numel() for p in others)
    total = n_adam + sum(p.numel() for p in matrices)
    size = total * (2 if inplace else 4) + 8 * n_adam
    for p in matrices:
        rows, cols = p.shape
        size += 4 * rows  # FP32 行二阶矩
        if momentum_dtype == "bf16":
            size += 2 * p.numel()
        else:
            size += p.numel() + 4 * rows * math.ceil(cols / _BLOCK)
    return size / total


class NorMuonSR(torch.optim.Optimizer):
    """二维矩阵用 NorMuon，其余参数和嵌入用带偏差修正的 AdamW。

    建议传入模型以识别绑定词嵌入。传 model.parameters() 时请用 adamw_params
    指定嵌入或单独输出头。两组学习率均可由标准 PyTorch 调度器独立调整。
    """

    def __init__(
        self,
        params: nn.Module | Iterable[nn.Parameter],
        lr: float = 0.02,
        *,
        adamw_lr: float | None = None,
        adamw_params: Iterable[nn.Parameter] = (),
        momentum: float = 0.95,
        betas: tuple[float, float] = (0.9, 0.95),
        weight_decay: float = 0.1,
        eps: float = 1e-8,
        polar_method: str = "ns5",
        momentum_dtype: str = "bf16",
        stochastic_rounding: bool = True,
    ):
        if adamw_lr is None:
            adamw_lr = 0.15 * lr
        if polar_method not in _POLAR:
            raise ValueError("polar_method 仅支持 ns5 或 polar_express_4")
        if not all(math.isfinite(v) and v >= 0 for v in (lr, adamw_lr, weight_decay, eps)) or not eps:
            raise ValueError("学习率和权重衰减须非负，eps 须为正，均须有限")
        if len(betas) != 2 or not all(0 <= v < 1 for v in (*betas, momentum)):
            raise ValueError("momentum 和 betas 必须在 [0, 1) 内")
        matrices, others = _split_params(params, adamw_params, momentum_dtype)
        groups = []
        if matrices:
            groups.append(dict(params=matrices, matrix=True, lr=lr))
        if others:
            groups.append(dict(params=others, matrix=False, lr=adamw_lr))
        super().__init__(
            groups,
            dict(lr=lr, momentum=momentum, betas=betas, weight_decay=weight_decay, eps=eps,
                 polar_method=polar_method, momentum_dtype=momentum_dtype,
                 stochastic_rounding=stochastic_rounding),
        )
        self._in_backward = False

    def load_state_dict(self, state_dict):
        """PyTorch 默认将所有状态转为权重精度，须从原始检查点恢复混合类型。"""
        if self._in_backward:
            raise RuntimeError("先卸下反传钩子再加载优化器状态")
        super().load_state_dict(state_dict)
        for group, saved in zip(self.param_groups, state_dict["param_groups"], strict=True):
            for p, key in zip(group["params"], saved["params"], strict=True):
                for name, value in state_dict["state"].get(key, {}).items():
                    if isinstance(value, Tensor) and value.dtype != p.dtype:
                        self.state[p][name] = value.to(device=p.device, copy=True)

    @staticmethod
    def _matrix_update(g: Tensor, state: dict, group: dict) -> Tensor:
        quantized = group["momentum_dtype"] == "int8_block"
        if not state:
            state["row_var"] = g.new_zeros((g.size(0), 1))
            m = torch.zeros_like(g)
        elif quantized:
            m = _dequantize(state["momentum"], state["scale"])
        else:
            m = state["momentum"].float()
        beta = group["momentum"]
        m.lerp_(g, 1 - beta)
        if quantized:
            state["momentum"], state["scale"] = _quantize(m)
        else:
            state["momentum"] = m.bfloat16()
        # 本步使用量化前的动量。行归一化后恢复整个矩阵的 Frobenius 范数。
        q = polar_factor(g.lerp(m, beta), group["polar_method"])
        power = q.square().sum(-1, keepdim=True)
        row_var = state["row_var"].lerp_(power / q.size(1), 1 - group["betas"][1])
        y = q * torch.rsqrt(row_var + 1e-12)
        return y * (power.sum() / y.square().sum().clamp_min(1e-12)).sqrt()

    @staticmethod
    def _writeback(p: Tensor, update: Tensor, lr: float, group: dict) -> None:
        value = p.float().mul_(1 - lr * group["weight_decay"]).add_(update, alpha=-lr)
        p.copy_(stochastic_round_bf16(value) if group["stochastic_rounding"] else value)

    def _adam_step(self, p: nn.Parameter, state: dict, group: dict) -> None:
        if not state:
            state.update(
                step=0,
                exp_avg=torch.zeros_like(p, dtype=torch.float32),
                exp_avg_sq=torch.zeros_like(p, dtype=torch.float32),
            )
        state["step"] += 1
        t = state["step"]
        b1, b2 = group["betas"]
        # 大词表按行分片，避免同时物化整表 FP32 梯度、更新与舍入临时量。
        rows = p.size(0) if p.ndim else 1
        tile = max(1, _ADAM_TILE // (p.numel() // rows))
        for start in range(0, rows, tile):
            region = slice(start, start + tile) if p.ndim else Ellipsis
            g = p.grad[region].float()
            m = state["exp_avg"][region].lerp_(g, 1 - b1)
            v = state["exp_avg_sq"][region].mul_(b2).addcmul_(g, g, value=1 - b2)
            update = (m / (1 - b1**t)) / ((v / (1 - b2**t)).sqrt() + group["eps"])
            self._writeback(p[region], update, group["lr"], group)

    @torch.no_grad()
    def _step_param(self, p: nn.Parameter, group: dict) -> None:
        if p.grad is None:
            return
        if p.grad.layout != torch.strided:
            raise ValueError("NorMuonSR 只接受稠密梯度")
        if p.dtype != torch.bfloat16:
            raise ValueError("初始化后不得改变 BF16 参数精度")
        with torch.autocast(device_type=p.device.type, enabled=False):
            if group["matrix"]:
                update = self._matrix_update(p.grad.float(), self.state[p], group)
                lr = group["lr"] * math.sqrt(max(1.0, p.size(0) / p.size(1)))
                self._writeback(p, update, lr, group)
            else:
                self._adam_step(p, self.state[p], group)

    def step(self, closure=None):
        if self._in_backward:
            raise RuntimeError("已在 backward 内更新，请勿再次 step()")
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group["params"]:
                self._step_param(p, group)
        return loss


def attach_inplace_grad_step(optimizer: NorMuonSR) -> ExitStack:
    """每个叶参数累加完就地更新并释放 .grad。返回可用作上下文或调用 close() 的句柄。

    只适合单卡、每次 backward 都更新的训练。禁用梯度累积、全局裁剪、GradScaler、
    分布式归约、重入式检查点和保留计算图。中途异常可能留下部分更新的权重。
    """
    if optimizer._in_backward:
        raise RuntimeError("反传钩子已安装")

    def consume(p: nn.Parameter, *, group: dict) -> None:
        if torch.is_grad_enabled():
            raise RuntimeError("反传内更新不支持高阶梯度")
        optimizer._step_param(p, group)
        p.grad = None

    with ExitStack() as handles:
        for group in optimizer.param_groups:
            hook = partial(consume, group=group)
            for p in group["params"]:
                if p.grad is not None:
                    raise RuntimeError("请先调用 zero_grad(set_to_none=True)")
                handles.enter_context(p.register_post_accumulate_grad_hook(hook))
        optimizer._in_backward = True
        handles.callback(setattr, optimizer, "_in_backward", False)
        return handles.pop_all()
