"""Causal sequence operators with matching sequence and token entry points."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .negative_synthesis import reject_training_teacher_call


def _owned_tail(value: Tensor, length: int) -> Tensor:
    return value[:, -length:].clone(memory_format=torch.contiguous_format)


class CausalAttention(nn.Module):
    def __init__(self, d: int, window: int | None):
        super().__init__()
        self.window = window
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d)
        self.scale = d ** -0.5

    def forward(self, x: Tensor, *, return_state: bool = False):
        reject_training_teacher_call(self, "forward")
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        length = x.shape[1]
        if self.window is None:
            pos = torch.arange(length, device=x.device)
            scores = (q @ k.transpose(-2, -1)) * self.scale
            scores = scores.masked_fill(pos[None, :] > pos[:, None], -torch.inf)
            y = F.softmax(scores, dim=-1) @ v
            size = length
        else:
            size = min(self.window, length)
            keys = F.pad(k.transpose(1, 2), (size - 1, 0)).unfold(-1, size, 1)
            values = F.pad(v.transpose(1, 2), (size - 1, 0)).unfold(-1, size, 1)
            keys = keys.permute(0, 2, 3, 1)
            values = values.permute(0, 2, 3, 1)
            scores = (q.unsqueeze(-2) * keys).sum(-1) * self.scale
            positions = torch.arange(length, device=x.device).unsqueeze(-1)
            offsets = torch.arange(1 - size, 1, device=x.device)
            scores = scores.masked_fill(positions + offsets < 0, -torch.inf)
            y = (F.softmax(scores, dim=-1).unsqueeze(-1) * values).sum(-2)
        state = (_owned_tail(k, size), _owned_tail(v, size)) if return_state else None
        return self.out(y), state

    def step(self, x: Tensor, state):
        reject_training_teacher_call(self, "step")
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        new_key, new_value = k.unsqueeze(1), v.unsqueeze(1)
        if state is None or self.window == 1:
            keys = new_key.clone(memory_format=torch.contiguous_format)
            values = new_value.clone(memory_format=torch.contiguous_format)
        else:
            keys, values = state
            if self.window is not None:
                keys, values = keys[:, 1 - self.window:], values[:, 1 - self.window:]
            keys = torch.cat((keys, new_key), dim=1)
            values = torch.cat((values, new_value), dim=1)
        scores = (q.unsqueeze(1) * keys).sum(-1) * self.scale
        y = (F.softmax(scores, dim=-1).unsqueeze(-1) * values).sum(-2)
        return self.out(y), (keys, values)


class SelectiveSSM(nn.Module):
    """Diagonal affine state transition with input-dependent decay and readout."""

    scan_chunk = 32

    def __init__(self, d: int):
        super().__init__()
        self.project = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)

    def _terms(self, x: Tensor):
        drive, decay, read = self.project(x).chunk(3, dim=-1)
        decay = 0.77 + 0.229 * torch.sigmoid(decay)
        return decay, (1 - decay) * torch.tanh(drive), torch.sigmoid(read)

    def forward(self, x: Tensor, *, return_state: bool = False):
        reject_training_teacher_call(self, "forward")
        decay, drive, read = self._terms(x)
        state = torch.zeros_like(drive[:, 0])
        outputs = []
        for a, u in zip(decay.split(self.scan_chunk, dim=1), drive.split(self.scan_chunk, dim=1)):
            # Chunking limits the range of the running product used as a divisor.
            scale = torch.cumprod(a, dim=1)
            states = scale * (state.unsqueeze(1) + torch.cumsum(u / scale, dim=1))
            state = states[:, -1]
            outputs.append(states)
        y = self.out(torch.cat(outputs, dim=1) * read)
        return y, state.clone(memory_format=torch.contiguous_format) if return_state else None

    def step(self, x: Tensor, state):
        reject_training_teacher_call(self, "step")
        decay, drive, read = self._terms(x)
        if state is None:
            state = torch.zeros_like(drive)
        state = decay * state + drive
        return self.out(state * read), state


class DeltaMatrixMemory(nn.Module):
    """Decay the associative matrix and correct the previous state's prediction at the new key."""

    scan_chunk = 32

    def __init__(self, d: int, memory_dim: int):
        super().__init__()
        self.memory_dim = memory_dim
        self.project = nn.Linear(d, 3 * memory_dim + 2)
        self.out = nn.Linear(memory_dim, d)

    def _terms(self, x: Tensor):
        m = self.memory_dim
        q, k, v, alpha, beta = self.project(x).split((m, m, m, 1, 1), dim=-1)
        q = torch.tanh(q) * (m ** -0.5)
        k = torch.tanh(k) * (m ** -0.5)
        return q, k, torch.tanh(v), 0.77 + 0.229 * torch.sigmoid(alpha), torch.sigmoid(beta)

    def forward(self, x: Tensor, *, return_state: bool = False):
        reject_training_teacher_call(self, "forward")
        terms = self._terms(x)
        state = x.new_zeros(x.shape[0], self.memory_dim, self.memory_dim)
        outputs = []
        for q, k, v, alpha, beta in zip(*(term.split(self.scan_chunk, dim=1) for term in terms)):
            scale = torch.cumprod(alpha, dim=1)
            kt = k.transpose(-2, -1)
            # Scaled innovations solve a unit lower triangular system within each chunk.
            # Its row i describes the correction to the value predicted at key i.
            correction_gain = beta / alpha
            lower = ((k @ kt) * correction_gain).tril(diagonal=-1)
            rhs = v / scale * beta - (k @ state) * correction_gain
            innovation = torch.linalg.solve_triangular(lower, rhs, upper=False, unitriangular=True)
            outputs.append(scale * (q @ state + (q @ kt).tril() @ innovation))
            state = scale[:, -1:] * (state + kt @ innovation)
        return self.out(torch.cat(outputs, dim=1)), state if return_state else None

    def step(self, x: Tensor, state):
        reject_training_teacher_call(self, "step")
        q, k, v, alpha, beta = self._terms(x)
        if state is None:
            state = x.new_zeros(x.shape[0], self.memory_dim, self.memory_dim)
        decayed = alpha.unsqueeze(-1) * state
        prediction = (k.unsqueeze(-1) * state).sum(-2)
        correction = beta * (v - prediction)
        state = decayed + k.unsqueeze(-1) * correction.unsqueeze(-2)
        y = (q.unsqueeze(-1) * state).sum(-2)
        return self.out(y), state


class CausalDepthwiseConv(nn.Module):
    kernel_size = 4

    def __init__(self, d: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(d, self.kernel_size))
        self.bias = nn.Parameter(torch.empty(d))
        bound = 1 / math.sqrt(self.kernel_size)
        nn.init.uniform_(self.weight, -bound, bound)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: Tensor, *, return_state: bool = False):
        reject_training_teacher_call(self, "forward")
        padded = F.pad(x.transpose(1, 2), (self.kernel_size - 1, 0))
        y = F.conv1d(padded, self.weight.unsqueeze(1), self.bias, groups=x.shape[-1])
        state = _owned_tail(padded.transpose(1, 2), self.kernel_size - 1) if return_state else None
        return y.transpose(1, 2), state

    def step(self, x: Tensor, state):
        reject_training_teacher_call(self, "step")
        if state is None:
            state = x.new_zeros(x.shape[0], self.kernel_size - 1, x.shape[-1])
        window = torch.cat((state, x.unsqueeze(1)), dim=1)
        y = (window * self.weight.transpose(0, 1)).sum(dim=1) + self.bias
        return y, _owned_tail(window, self.kernel_size - 1)
