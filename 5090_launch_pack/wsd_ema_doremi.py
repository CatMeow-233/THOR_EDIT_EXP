"""独立启用的学习率、CPU 权重平均和多域采样策略，不修改训练器默认行为。"""

from __future__ import annotations

import math
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class WSDSchedule:
    """返回学习率倍率。预热包含在衰减前的 80% 内，最后一步为 min_lr_ratio。"""

    total_steps: int
    warmup_steps: int = 0
    decay_fraction: float = 0.2
    decay: str = "cosine"
    min_lr_ratio: float = 0.0

    def __post_init__(self):
        if self.total_steps < 1 or not 0 < self.decay_fraction <= 1:
            raise ValueError("训练步数须为正，衰减比例须在 (0, 1] 内")
        if not 0 <= self.warmup_steps <= self.decay_start:
            raise ValueError("预热须在衰减前完成")
        if self.decay not in ("linear", "cosine", "1-sqrt") or not 0 <= self.min_lr_ratio <= 1:
            raise ValueError("衰减类型或学习率下限无效")

    @property
    def decay_start(self) -> int:
        return self.total_steps - max(1, round(self.total_steps * self.decay_fraction))

    def __call__(self, step: int) -> float:
        if step < 0:
            raise ValueError("步数不能为负")
        if step < self.warmup_steps:
            return step / self.warmup_steps
        if step <= self.decay_start:
            return 1.0
        if step >= self.total_steps:
            return self.min_lr_ratio
        x = (step - self.decay_start) / (self.total_steps - self.decay_start)
        if self.decay == "linear":
            factor = 1 - x
        elif self.decay == "cosine":
            factor = 0.5 * (1 + math.cos(math.pi * x))
        else:
            factor = 1 - math.sqrt(x)
        return self.min_lr_ratio + (1 - self.min_lr_ratio) * factor


class AsyncCPUEMA:
    """仅维护 CPU 参数影子，单个在途快照，下一次更新前等待前次完成。

    在修改权重的同一线程、同一 CUDA 流上调用 update(model)。同精度复制到
    CPU 后才转换类型，避免在设备上克隆或转换权重。CPU 侧平均与后续训练重叠。
    用上下文管理器或 close() 回收线程。模型缓冲区不参与平均。
    """

    def __init__(
        self, model: nn.Module, decay: float = 0.999, *, dtype: torch.dtype = torch.float32,
        pin_memory: bool | None = None,
    ):
        if not 0 <= decay < 1 or dtype not in (torch.float32, torch.bfloat16):
            raise ValueError("EMA 要求 0 <= decay < 1，影子精度为 FP32 或 BF16")
        params = dict(model.named_parameters())
        devices = {p.device for p in params.values()}
        if len(devices) != 1:
            raise ValueError("EMA 需要一个非空的单设备模型")
        self._device = devices.pop()
        if self._device.type not in ("cpu", "cuda"):
            raise ValueError("EMA 只支持 CPU 或单张 CUDA 卡")
        cuda = self._device.type == "cuda"
        self._async_copy = cuda and pin_memory is not False
        self.decay = decay
        self._shadow: dict[str, Tensor] = {}
        self._snapshot: dict[str, Tensor] = {}
        for name, p in params.items():
            if not p.is_floating_point() or (cuda and not p.is_contiguous()):
                raise ValueError("EMA 需要浮点参数，CUDA 参数须连续")
            stage = torch.empty_like(p, device="cpu", pin_memory=self._async_copy)
            stage.copy_(p.detach())
            self._snapshot[name] = stage
            self._shadow[name] = stage.to(dtype=dtype, copy=True)
        self._pending: Future | None = None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cpu-ema")
        self._closed = False

    @torch.no_grad()
    def _average(self, ready: torch.cuda.Event | None) -> None:
        if ready is not None:
            ready.synchronize()
        for name, shadow in self._shadow.items():
            source = self._snapshot[name].float()
            if shadow.dtype == torch.float32:
                shadow.lerp_(source, 1 - self.decay)
            else:
                shadow.copy_(shadow.float().lerp_(source, 1 - self.decay))

    def synchronize(self) -> None:
        if self._pending is not None:
            self._pending.result()
            self._pending = None

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        if self._closed:
            raise RuntimeError("EMA 已关闭")
        self.synchronize()
        params = dict(model.named_parameters())
        if params.keys() != self._snapshot.keys():
            raise ValueError("EMA 参数名称变化")
        for name, p in params.items():
            buf = self._snapshot[name]
            if p.device != self._device or p.shape != buf.shape or p.dtype != buf.dtype:
                raise ValueError(f"EMA 参数设备、形状或精度变化，参数名为 {name}")
            if self._device.type == "cuda" and not p.is_contiguous():
                raise ValueError("CUDA 参数须连续")
        for name, p in params.items():
            self._snapshot[name].copy_(p, non_blocking=self._async_copy)
        ready = None
        if self._async_copy:
            ready = torch.cuda.current_stream(self._device).record_event()
        self._pending = self._executor.submit(self._average, ready)

    @property
    def shadow(self) -> dict[str, Tensor]:
        """借用已同步的影子。需要跨 update 保留快照时请调用 state_dict()。"""
        self.synchronize()
        return self._shadow

    def state_dict(self) -> dict[str, Tensor]:
        return {name: value.clone() for name, value in self.shadow.items()}

    def close(self) -> None:
        self._closed = True
        try:
            self.synchronize()
        finally:
            self._executor.shutdown(wait=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class DoReMiExp3Mixer:
    """失衡多域语料专用。每轮按 weights 采一个域，只反馈这个域的训练损失。

    延用 #133 手调策略的全局和分域 EMA、截断超额损失、进步奖励及遗忘系数。
    仅用已有观测，不训练代理模型。调用者须保证反馈与实际采样概率对应。
    """

    def __init__(
        self, num_domains: int, *, eta: float = 0.035, floor_weight: float = 0.05,
        reference_decay: float = 0.9,
    ):
        if num_domains < 2 or not 0 < floor_weight < 1 / num_domains:
            raise ValueError("需要多个域及满足 0 < floor_weight < 1 / 域数 的探索下限")
        if not math.isfinite(eta) or eta <= 0 or not 0 <= reference_decay < 1:
            raise ValueError("eta 必须为正有限值，reference_decay 必须在 [0, 1) 内")
        self.eta = eta
        self.floor_weight = floor_weight
        self.reference_decay = reference_decay
        self.reference_loss: float | None = None
        self._loss: list[float | None] = [None] * num_domains
        self._progress = [0.0] * num_domains
        self._log_weights = [0.0] * num_domains

    @property
    def weights(self) -> tuple[float, ...]:
        peak = max(self._log_weights)
        mass = [math.exp(v - peak) for v in self._log_weights]
        scale = (1 - len(mass) * self.floor_weight) / sum(mass)
        return tuple(self.floor_weight + scale * p for p in mass)

    def update(self, domain: int, loss: float) -> tuple[float, ...]:
        loss = float(loss)
        if not 0 <= domain < len(self._loss) or not math.isfinite(loss) or loss < 0:
            raise ValueError("域索引超界或训练损失无效")
        prob = self.weights[domain]
        if self.reference_loss is None:
            self.reference_loss = loss
        self.reference_loss += (1 - self.reference_decay) * (loss - self.reference_loss)
        old = self._loss[domain]
        if old is None:
            old = loss
        self._progress[domain] = 0.8 * self._progress[domain] + 0.2 * (old - loss)
        current = old + 0.25 * (loss - old)
        self._loss[domain] = current
        excess = max(0.0, current - self.reference_loss)
        progress = min(1.0, max(0.0, 4 * self._progress[domain]))
        reward = min(1.0, excess + 0.5 * progress)
        self._log_weights = [0.99 * v for v in self._log_weights]
        self._log_weights[domain] += self.eta * reward / prob
        return self.weights
