# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Chunked hidden-state -> per-token log-prob for the actor (switch:
``actor.fused_logprob.enable``, default off).

The stock path builds the full ``[n_tokens, vocab]`` logits of every packed token
(prompt tokens included), keeps them for backward and allocates a gradient of the
same size. This module computes the log-prob of the label token (and, if asked,
the entropy) only at the positions the caller keeps (the shifted response
positions), in chunks of ``chunk_size`` rows:

* forward: ``z_c = h_c @ W^T (+ b)`` in the compute dtype (autocast dtype when
  autocast is on, as the stock ``nn.Linear`` would run), divided by the
  temperature in that dtype when it is not 1.0 (as the stock ``logits.div_``),
  then the log-sum-exp, label gather and entropy in FP32 (FP64 if the inputs are
  FP64). Only the per-row log-sum-exp is saved.
* backward: each chunk's logits are recomputed; ``dh_c`` is written into one
  ``[n, d]`` buffer and ``dW`` is accumulated into one preallocated ``[V, d]``
  buffer with ``addmm_`` (beta=1). There is no host sync.
* dW buffer dtype (``accum_dtype``): by default FP32 when the weight is BF16 or
  FP16, otherwise the weight dtype. A 16-bit buffer is rounded once per chunk, so
  its error grows with ``n / chunk_size``; the stock path rounds once (one GEMM
  with FP32 accumulation). The FP32 buffer takes the chunk's ``dz`` rounded to
  the compute dtype, as the stock backward sees it, and rounds to the weight
  dtype once at the end. ``accum_dtype='weight'`` keeps a 16-bit buffer.
  On CUDA the FP32-buffer GEMM runs with TF32 allowed: its operands hold 16-bit
  values, which TF32 represents exactly, so it can use tensor cores without
  changing the products (``_tf32_for_exact_16bit_operands``).

The head module itself is patched for the duration of one model forward
(``patched_lm_head``), so the weight is read inside the model's (and FSDP's)
forward, where it is unsharded. The patched head returns, in place of the logits,
a ``[..., 2]`` tensor holding (log-prob, entropy) per position (zeros at positions
that were not kept). Returning it through the model output keeps FSDP's root
pre-backward hook attached to a tensor that the loss depends on.

The patched head's output goes through the model's own forward. That is only
correct when the forward returns the head output unchanged, so only the model
types in ``PASSTHROUGH_MODEL_TYPES`` are accepted (models that rescale or
softcap the logits after the head, such as Gemma2, Cohere or Granite, are
refused).

Heads that are a plain ``nn.Linear`` (tied or untied, trainable or frozen) use the
custom autograd function. Any other head module (for example a PEFT LoRA wrapper
on ``lm_head``) is run chunk by chunk under ``torch.utils.checkpoint``, which still
never holds more than ``[chunk_size, vocab]`` logits.
"""

import contextlib
from typing import Optional, Tuple

import torch
from torch import nn

__all__ = [
    'chunked_linear_logprob',
    'chunked_module_logprob',
    'response_keep_mask_rmpad',
    'response_keep_mask_padded',
    'patched_lm_head',
    'forward_with_patched_head',
    'unpack_head_output',
    'FusedLogprobSpec',
    'PASSTHROUGH_MODEL_TYPES',
]

_ACC_DTYPES = (torch.float32, torch.float64)
_HALF_DTYPES = (torch.bfloat16, torch.float16)

# HF model types whose *ForCausalLM.forward returns lm_head(hidden) unchanged (at
# most sliced before the head or cast with .float() after it) in transformers 4.52.
PASSTHROUGH_MODEL_TYPES = ('llama', 'mistral', 'qwen2', 'qwen2_vl', 'qwen2_5_vl', 'qwen3')


def _dw_dtype(accum_dtype, weight_dtype):
    """dtype of the dW buffer: None -> FP32 for 16-bit weights; 'weight' -> the weight dtype."""
    if accum_dtype is None:
        return torch.float32 if weight_dtype in _HALF_DTYPES else weight_dtype
    if accum_dtype == 'weight':
        return weight_dtype
    return accum_dtype


def _acc_dtype(dtype):
    """Dtype of the log-sum-exp: FP32, or FP64 when the logits are FP64."""
    return torch.float64 if dtype == torch.float64 else torch.float32


def _compute_dtype(hidden: torch.Tensor, weight: torch.Tensor):
    """The dtype the stock nn.Linear would produce for these inputs."""
    dev = hidden.device.type
    try:
        if torch.is_autocast_enabled(dev):
            return torch.get_autocast_dtype(dev)
    except (TypeError, RuntimeError, AttributeError):
        pass
    return torch.promote_types(hidden.dtype, weight.dtype)


def _chunk_logits(h_c, w_c, b_c, temperature):
    z = torch.mm(h_c, w_c.t())
    if b_c is not None:
        z.add_(b_c)
    if temperature != 1.0:
        z.div_(temperature)
    return z


@contextlib.contextmanager
def _tf32_for_exact_16bit_operands(dw: torch.Tensor, compute_dtype: torch.dtype):
    """Allow TF32 for the FP32 dW GEMM whose operands hold 16-bit values.

    In the FP32-buffer mode both GEMM operands are BF16/FP16 values stored in FP32
    (``dz`` rounded to the compute dtype, ``h_c`` in the compute dtype). TF32 keeps
    8 exponent and 10 mantissa bits, so these values are exact in TF32 and the
    products are the same as in an FP32 SIMT GEMM; accumulation stays FP32. Only the
    summation order can differ. Without this, ``allow_tf32`` (default False) makes
    cuBLAS run the GEMM without tensor cores. CUDA only, restored afterwards, and
    skipped while torch.compile traces (the flag is process-wide state).
    """
    use = (dw.is_cuda and dw.dtype == torch.float32 and compute_dtype in _HALF_DTYPES)
    if use:
        try:
            use = not torch.compiler.is_compiling()
        except AttributeError:
            pass
    if not use:
        yield
        return
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev


class _ChunkedLinearLogprob(torch.autograd.Function):

    @staticmethod
    def forward(ctx, hidden, weight, bias, labels, temperature, chunk_size, compute_entropy, entropy_grad,
                accum_dtype):
        n, d = hidden.shape
        cdt = _compute_dtype(hidden, weight)
        dev = hidden.device.type
        with torch.autocast(device_type=dev, enabled=False):
            h = hidden.to(cdt)
            w = weight.to(cdt)
            b = bias.to(cdt) if bias is not None else None
            adt = _acc_dtype(cdt)
            lse = torch.empty(n, dtype=adt, device=hidden.device)
            logp = torch.empty(n, dtype=adt, device=hidden.device)
            ent = torch.empty(n if compute_entropy else 0, dtype=adt, device=hidden.device)
            for s in range(0, n, chunk_size):
                e = min(s + chunk_size, n)
                zf = _chunk_logits(h[s:e], w, b, temperature).to(adt)
                lse_c = torch.logsumexp(zf, dim=-1)
                lse[s:e] = lse_c
                logp[s:e] = zf.gather(1, labels[s:e].unsqueeze(1)).squeeze(1) - lse_c
                if compute_entropy:
                    p = (zf - lse_c.unsqueeze(1)).exp_()
                    # row-wise dot without a [chunk, V] product temporary
                    ez = torch.bmm(p.unsqueeze(1), zf.unsqueeze(2)).view(-1)
                    ent[s:e] = lse_c - ez
                    del p
                del zf
        ctx.save_for_backward(hidden, weight, bias, labels, lse)
        # autocast is thread-local and off in the backward thread: keep the forward's dtype
        ctx.compute_dtype = cdt
        ctx.temperature = temperature
        ctx.chunk_size = chunk_size
        ctx.entropy_grad = bool(compute_entropy and entropy_grad)
        ctx.accum_dtype = accum_dtype
        if not ctx.entropy_grad:
            ctx.mark_non_differentiable(ent)
        return logp, ent

    @staticmethod
    def backward(ctx, g_logp, g_ent):
        hidden, weight, bias, labels, lse = ctx.saved_tensors
        need_h, need_w, need_b = ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[2]
        n, d = hidden.shape
        cdt = ctx.compute_dtype
        T = ctx.temperature
        dev = hidden.device.type
        with torch.autocast(device_type=dev, enabled=False):
            h = hidden.to(cdt)
            w = weight.to(cdt)
            b = bias.to(cdt) if bias is not None else None
            adt = lse.dtype
            g_logp = g_logp.to(adt)
            use_ent = ctx.entropy_grad and g_ent is not None and g_ent.numel() == n
            if use_ent:
                g_ent = g_ent.to(adt)
            dh = torch.empty(n, d, dtype=cdt, device=hidden.device) if need_h else None
            dw = None
            if need_w:
                # the one [V, d] buffer of the backward pass
                dw = torch.zeros(weight.shape, dtype=_dw_dtype(ctx.accum_dtype, weight.dtype), device=weight.device)
            db = torch.zeros(weight.shape[0], dtype=adt, device=weight.device) if (need_b and bias is not None) else None
            for s in range(0, n, ctx.chunk_size):
                e = min(s + ctx.chunk_size, n)
                h_c = h[s:e]
                zf = _chunk_logits(h_c, w, b, T).to(adt)
                lse_c = lse[s:e].unsqueeze(1)
                if use_ent:
                    p = (zf - lse_c).exp_()
                    ez = torch.bmm(p.unsqueeze(1), zf.unsqueeze(2))  # [c, 1, 1]
                    # dH/dz = -p * (z - E_p[z]); computed in place in zf
                    zf.sub_(ez.view(-1, 1)).mul_(p).mul_(-g_ent[s:e].unsqueeze(1))
                    # dlogp/dz = onehot(y) - p
                    p.mul_(-g_logp[s:e].unsqueeze(1))
                    dz = p.add_(zf)
                    del zf
                else:
                    dz = zf.sub_(lse_c).exp_().mul_(-g_logp[s:e].unsqueeze(1))
                dz.scatter_add_(1, labels[s:e].unsqueeze(1), g_logp[s:e].unsqueeze(1))
                if T != 1.0:
                    dz.div_(T)
                if db is not None:
                    db.add_(dz.sum(0))
                dz_c = dz.to(cdt)
                if dh is not None:
                    torch.mm(dz_c, w, out=dh[s:e])
                if dw is not None:
                    if dw.dtype == cdt:
                        dw.addmm_(dz_c.t(), h_c)
                    else:
                        # round dz to the compute dtype in place (as the stock backward
                        # sees it), then accumulate in the buffer dtype: no extra [c, V]
                        with _tf32_for_exact_16bit_operands(dw, cdt):
                            if dz.dtype == dw.dtype:
                                if dz_c.dtype != dz.dtype:
                                    dz.copy_(dz_c)
                                dw.addmm_(dz.t(), h_c.to(dw.dtype))
                            else:
                                dw.addmm_(dz_c.t().to(dw.dtype), h_c.to(dw.dtype))
                del dz, dz_c
            if dh is not None:
                dh = dh.to(hidden.dtype)
            if dw is not None:
                dw = dw.to(weight.dtype)
            if db is not None:
                db = db.to(bias.dtype)
        return dh, dw, db, None, None, None, None, None, None


def chunked_linear_logprob(hidden: torch.Tensor,
                           weight: torch.Tensor,
                           bias: Optional[torch.Tensor],
                           labels: torch.Tensor,
                           temperature: float = 1.0,
                           chunk_size: int = 1024,
                           compute_entropy: bool = False,
                           entropy_grad: bool = False,
                           accum_dtype: Optional[torch.dtype] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """log_softmax(hidden @ weight^T + bias)/T gathered at ``labels``, chunked.

    Args:
        hidden: [n, d]; weight: [V, d]; bias: [V] or None; labels: [n] int64.
        compute_entropy: also return the per-row entropy of softmax(logits / T).
        entropy_grad: let gradients flow through the entropy (only when
            ``compute_entropy``); otherwise the entropy is non-differentiable.
        accum_dtype: dtype of the dW buffer. None (default): FP32 if the weight is
            BF16/FP16, else the weight dtype. 'weight': the weight dtype (a 16-bit
            buffer, rounded once per chunk). Or a torch dtype.

    Returns:
        (logprob [n], entropy [n] or None), FP32 (FP64 for FP64 inputs).
    """
    assert hidden.dim() == 2 and labels.dim() == 1 and labels.shape[0] == hidden.shape[0]
    assert chunk_size > 0
    logp, ent = _ChunkedLinearLogprob.apply(hidden, weight, bias, labels, float(temperature), int(chunk_size),
                                            bool(compute_entropy), bool(entropy_grad), accum_dtype)
    return logp, (ent if compute_entropy else None)


def _module_chunk(head_forward, temperature, compute_entropy, h_c, y_c):
    z = head_forward(h_c)
    if temperature != 1.0:
        z = z / temperature
    zf = z.to(_acc_dtype(z.dtype))
    lse = torch.logsumexp(zf, dim=-1)
    logp = zf.gather(1, y_c.unsqueeze(1)).squeeze(1) - lse
    if compute_entropy:
        p = torch.softmax(zf, dim=-1)
        ent = lse - (p * zf).sum(-1)
        return logp, ent
    return logp, None


def chunked_module_logprob(head_forward,
                           hidden: torch.Tensor,
                           labels: torch.Tensor,
                           temperature: float = 1.0,
                           chunk_size: int = 1024,
                           compute_entropy: bool = False,
                           entropy_grad: bool = False):
    """Same result as ``chunked_linear_logprob`` for any head callable.

    Each chunk runs under ``torch.utils.checkpoint`` when gradients are on, so at
    most one ``[chunk_size, V]`` logits block is alive at a time. Used for head
    modules that are not a plain ``nn.Linear`` (for example a LoRA-wrapped head).
    """
    from torch.utils.checkpoint import checkpoint
    n = hidden.shape[0]
    grad_on = torch.is_grad_enabled()
    lps, ents = [], []
    for s in range(0, n, chunk_size):
        e = min(s + chunk_size, n)
        if grad_on:
            lp, en = checkpoint(_module_chunk, head_forward, temperature, compute_entropy, hidden[s:e], labels[s:e],
                                use_reentrant=False)
        else:
            lp, en = _module_chunk(head_forward, temperature, compute_entropy, hidden[s:e], labels[s:e])
        lps.append(lp)
        if compute_entropy:
            ents.append(en if entropy_grad else en.detach())
    if n == 0:
        if grad_on:
            # Run the head on the empty chunk, so the (empty) output stays connected to
            # hidden and to the head parameters, as the nn.Linear path does (zero dW). A
            # detached result would leave this rank's loss without a grad_fn (Ulysses: a
            # rank whose slice holds only prompt tokens), and a head parameter without a
            # gradient on one rank skips FSDP's reduce-scatter there.
            lp, en = _module_chunk(head_forward, temperature, compute_entropy, hidden[0:0], labels[0:0])
            if compute_entropy and not entropy_grad:
                en = en.detach()
            return lp, en
        dt = _acc_dtype(hidden.dtype)
        empty = hidden.new_zeros(0, dtype=dt)
        return empty, (empty if compute_entropy else None)
    logp = torch.cat(lps)
    ent = torch.cat(ents) if compute_entropy else None
    return logp, ent


# ----------------------------------------------------------------------------
# Which positions are needed
# ----------------------------------------------------------------------------


def response_keep_mask_rmpad(indices: torch.Tensor, seqlen: int, response_length: int) -> torch.Tensor:
    """Bool [total_nnz]: True where a packed token's log-prob ends up in the output.

    ``_forward_micro_batch`` pads the per-token log-probs back to ``(bsz, seqlen)``
    and keeps columns ``[seqlen - response_length - 1, seqlen - 1)``. ``indices``
    are the flat ``b * seqlen + s`` positions returned by ``unpad_input``.
    """
    col = indices % seqlen
    return (col >= seqlen - response_length - 1) & (col < seqlen - 1)


def response_keep_mask_padded(batch_size: int, seqlen: int, response_length: int, device) -> torch.Tensor:
    """Bool [batch_size * seqlen] for the padded (no remove-padding) layout."""
    col = torch.arange(seqlen, device=device)
    row = (col >= seqlen - response_length - 1) & (col < seqlen - 1)
    return row.unsqueeze(0).expand(batch_size, seqlen).reshape(-1)


# ----------------------------------------------------------------------------
# Patching the head for one forward
# ----------------------------------------------------------------------------


class FusedLogprobSpec:
    """What the patched head computes in one model forward."""

    def __init__(self, labels, keep, temperature, chunk_size=1024, compute_entropy=False, entropy_grad=False,
                 accum_dtype=None):
        self.labels = labels.reshape(-1)
        self.keep = keep.reshape(-1)
        self.temperature = float(temperature)
        self.chunk_size = int(chunk_size)
        self.compute_entropy = bool(compute_entropy)
        self.entropy_grad = bool(entropy_grad)
        self.accum_dtype = accum_dtype


def _innermost(module: nn.Module) -> nn.Module:
    # FSDP1 wraps a module as `_fsdp_wrapped_module`; the weight is valid inside the
    # inner module's forward, which FSDP calls after unsharding.
    while hasattr(module, '_fsdp_wrapped_module'):
        module = module._fsdp_wrapped_module
    return module


def check_passthrough_model(model: nn.Module) -> str:
    """Raise unless the model's forward passes the head output through unchanged."""
    m = _innermost(model)
    cfg = getattr(m, 'config', None)
    model_type = getattr(cfg, 'model_type', None)
    if model_type not in PASSTHROUGH_MODEL_TYPES:
        raise ValueError(f'fused_logprob: model_type {model_type!r} is not in PASSTHROUGH_MODEL_TYPES '
                         f'{PASSTHROUGH_MODEL_TYPES}. The patched head returns (log-prob, entropy) through the '
                         f'model forward, which must not change the head output (no logit scaling or softcap). '
                         f'Check the model forward and add the type there, or set fused_logprob.enable=False.')
    return model_type


def _find_head(model: nn.Module) -> nn.Module:
    m = _innermost(model)
    head = m.get_output_embeddings() if hasattr(m, 'get_output_embeddings') else None
    if head is None:
        raise ValueError('fused_logprob: the model has no output embedding (get_output_embeddings() is None)')
    return _innermost(head)


_MISSING = object()


@contextlib.contextmanager
def patched_lm_head(model: nn.Module, spec: FusedLogprobSpec):
    """Within the block, the model's head returns per-position (log-prob, entropy).

    The output's ``logits`` field then has shape ``[..., 2]`` instead of
    ``[..., V]``; read it with ``unpack_head_output``.
    """
    check_passthrough_model(model)
    head = _find_head(model)
    saved = head.__dict__.get('forward', _MISSING)
    original_forward = head.forward
    # Only a stock Linear is equivalent to a raw weight/bias projection. A
    # subclass or a per-instance forward can apply adapters or quantization.
    is_linear = type(head) is nn.Linear and saved is _MISSING

    def fused_forward(hidden_states):
        d = hidden_states.shape[-1]
        lead = hidden_states.shape[:-1]
        h = hidden_states.reshape(-1, d)
        n = h.shape[0]
        assert spec.keep.numel() == n and spec.labels.numel() == n, \
            f'fused_logprob: {n} hidden rows vs keep {spec.keep.numel()} / labels {spec.labels.numel()}'
        idx = spec.keep.nonzero(as_tuple=False).squeeze(1)
        h_sel = h.index_select(0, idx)
        y_sel = spec.labels.index_select(0, idx)
        if is_linear:
            lp, ent = chunked_linear_logprob(h_sel, head.weight, head.bias, y_sel, spec.temperature,
                                             spec.chunk_size, spec.compute_entropy, spec.entropy_grad,
                                             spec.accum_dtype)
        else:
            lp, ent = chunked_module_logprob(original_forward, h_sel, y_sel, spec.temperature, spec.chunk_size,
                                             spec.compute_entropy, spec.entropy_grad)
        out_lp = lp.new_zeros(n).index_copy(0, idx, lp)
        if ent is not None:
            out_ent = ent.new_zeros(n).index_copy(0, idx, ent)
        else:
            out_ent = lp.new_zeros(n)
        return torch.stack([out_lp, out_ent], dim=-1).view(*lead, 2)

    head.forward = fused_forward
    try:
        yield head
    finally:
        if saved is _MISSING:
            del head.forward
        else:
            head.forward = saved


@torch.compiler.disable
def forward_with_patched_head(model: nn.Module, spec: FusedLogprobSpec, **kwargs):
    # Dynamo 2.7 can inline the stock Linear.forward despite the temporary
    # override, materializing dense logits. Keep patch, call and restore together.
    with patched_lm_head(model, spec):
        return model(**kwargs)


def unpack_head_output(logits: torch.Tensor, spec: FusedLogprobSpec):
    """Split the patched head's ``[..., 2]`` output into flat (log-prob, entropy).

    The entropy is detached unless ``spec.entropy_grad``.
    """
    n = spec.keep.numel()
    flat = logits.reshape(-1, 2)
    assert flat.shape[0] == n, f'fused_logprob: got {flat.shape[0]} rows, expected {n}'
    ent = flat[:, 1]
    if not (spec.compute_entropy and spec.entropy_grad):
        ent = ent.detach()
    return flat[:, 0], ent
