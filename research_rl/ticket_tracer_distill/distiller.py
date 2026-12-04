"""TicketPathDistiller: tri-term lottery-path-guided distillation from frozen teacher to CompactStudentLM."""

from __future__ import annotations

from dataclasses import dataclass
import math
from time import perf_counter
from typing import Sequence

import torch
from torch import nn
from torch.nn import functional as F

from .guards import assert_zero_hooks
from .student import CompactStudentConfig, CompactStudentLM
from .tracer import TicketPathArtifact


@dataclass(frozen=True)
class SupervisedExample:
    """One tokenized prompt + completion sequence (either a structured task or an LM continuation)."""

    example_id: str
    prompt_ids: tuple[int, ...]
    completion_ids: tuple[int, ...]
    kind: str  # "task" or "lm"


@dataclass(frozen=True)
class DistillConfig:
    """Matched hyperparameters shared across all student arms."""

    steps: int = 160
    batch_size: int = 4
    lr: float = 4e-3
    weight_decay: float = 0.01
    warmup_steps: int = 16
    grad_clip_norm: float = 1.0
    kl_temperature: float = 2.0
    gamma_ce: float = 0.5
    alpha_kl: float = 0.5
    beta_hid: float = 1.0
    prompt_ce_weight: float = 0.02
    prompt_kl_weight: float = 0.05
    max_seq_len: int = 192
    max_kl_positions_per_seq: int = 40
    eval_every: int = 20
    use_teacher: bool = True
    seed: int = 0


@dataclass
class DistillResult:
    """Outputs and audit trail from one distillation or scratch training run."""

    student: CompactStudentLM
    train_wall_seconds: float
    steps_executed: int
    initial_loss: float
    final_loss: float
    best_val_nll: float
    final_val_nll: float
    loss_history: list[dict[str, float]]


class TicketHiddenProjectors(nn.Module):
    """Lightweight training-only linear projectors mapping student hidden states into teacher ticket subspaces."""

    def __init__(self, student_dim: int, ticket: TicketPathArtifact) -> None:
        super().__init__()
        self.layer_names = ticket.layer_names
        self.projs = nn.ModuleList(
            [
                nn.Linear(student_dim, len(ticket.indices[name]), bias=False)
                for name in ticket.layer_names
            ]
        )
        for proj in self.projs:
            nn.init.normal_(proj.weight, mean=0.0, std=1.0 / math.sqrt(student_dim))

    def forward(self, layer_idx: int, h_student: torch.Tensor) -> torch.Tensor:
        return self.projs[layer_idx](h_student)


def make_batch_plan(num_examples: int, steps: int, batch_size: int, seed: int) -> list[list[int]]:
    """Deterministic matched batch schedule shared across arms for a given seed."""
    gen = torch.Generator(device="cpu").manual_seed(seed * 7919 + 131)
    order: list[int] = []
    plan: list[list[int]] = []
    for _ in range(steps):
        while len(order) < batch_size:
            order.extend(torch.randperm(num_examples, generator=gen).tolist())
        plan.append(order[:batch_size])
        order = order[batch_size:]
    return plan


def _prepare_batch(
    examples: Sequence[SupervisedExample],
    *,
    pad_id: int,
    max_seq_len: int,
    prompt_ce_weight: float,
    prompt_kl_weight: float,
    max_kl_positions: int,
    device: torch.device,
) -> dict[str, object]:
    """Build padded input/target/weight tensors and compact logits_to_keep positions."""
    trimmed: list[tuple[list[int], list[int], int]] = []
    for ex in examples:
        p = list(ex.prompt_ids)
        c = list(ex.completion_ids)
        total = len(p) + len(c) - 1
        if total > max_seq_len:
            keep_p = max(1, max_seq_len - len(c) + 1)
            p = p[-keep_p:]
            if len(p) + len(c) - 1 > max_seq_len:
                c = c[: max(1, max_seq_len - len(p) + 1)]
        seq_in = p + c[:-1]
        seq_tgt = p[1:] + c
        comp_start = len(p) - 1
        trimmed.append((seq_in, seq_tgt, comp_start))

    max_len = max(len(s[0]) for s in trimmed)
    bsz = len(trimmed)

    input_rows: list[list[int]] = []
    mask_rows: list[list[int]] = []
    target_rows: list[list[int]] = []
    ce_w_rows: list[list[float]] = []
    kl_w_rows: list[list[float]] = []
    keep_pos_set: set[int] = set()

    for seq_in, seq_tgt, comp_start in trimmed:
        seq_len = len(seq_in)
        pad = max_len - seq_len
        input_rows.append(seq_in + [pad_id] * pad)
        mask_rows.append([1] * seq_len + [0] * pad)
        target_rows.append(seq_tgt + [-100] * pad)

        ce_w = [prompt_ce_weight] * comp_start + [1.0] * (seq_len - comp_start) + [0.0] * pad
        kl_w = [prompt_kl_weight] * comp_start + [1.0] * (seq_len - comp_start) + [0.0] * pad
        ce_w_rows.append(ce_w)
        kl_w_rows.append(kl_w)

        # Always keep all completion positions + evenly sampled prompt positions for rich KL supervision
        comp_positions = list(range(comp_start, seq_len))
        keep_pos_set.update(comp_positions)
        budget = max(0, max_kl_positions - len(comp_positions))
        if budget > 0 and comp_start > 0:
            if comp_start <= budget:
                keep_pos_set.update(range(comp_start))
            else:
                stride = comp_start / float(budget)
                for j in range(budget):
                    keep_pos_set.add(min(comp_start - 1, int(j * stride)))

    keep_positions = sorted(keep_pos_set)
    pos_tensor = torch.tensor(keep_positions, dtype=torch.long, device=device)

    return {
        "input_ids": torch.tensor(input_rows, dtype=torch.long, device=device),
        "attention_mask": torch.tensor(mask_rows, dtype=torch.long, device=device),
        "targets": torch.tensor(target_rows, dtype=torch.long, device=device),
        "ce_weights": torch.tensor(ce_w_rows, dtype=torch.float32, device=device),
        "kl_weights": torch.tensor(kl_w_rows, dtype=torch.float32, device=device),
        "keep_positions": pos_tensor,
        "bsz": bsz,
    }


def _cosine_warmup_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_ratio: float = 0.05) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    denom = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_ratio + (1.0 - min_ratio) * cosine)


@torch.no_grad()
def _teacher_forward_and_capture(
    teacher_model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    keep_positions: torch.Tensor,
    ticket: TicketPathArtifact,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Run frozen teacher forward and capture selected ticket neuron activations (zero hook leaks)."""
    assert_zero_hooks(teacher_model, context="before_distill_teacher_forward")
    captures: dict[str, torch.Tensor] = {}
    handles = []

    def _make_pre_hook(name: str, idx_tensor: torch.Tensor):
        def _hook(_mod, inputs):
            x = inputs[0].detach()
            captures[name] = x.index_select(-1, idx_tensor.to(x.device)).float()
        return _hook

    try:
        for name in ticket.layer_names:
            idx_t = torch.tensor(ticket.indices[name], dtype=torch.long)
            mod = teacher_model.get_submodule(name)
            handles.append(mod.register_forward_pre_hook(_make_pre_hook(name, idx_t)))

        try:
            out = teacher_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                logits_to_keep=keep_positions,
            )
            t_logits = out.logits if hasattr(out, "logits") else out
        except TypeError:
            out = teacher_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            )
            full_logits = out.logits if hasattr(out, "logits") else out
            t_logits = full_logits.index_select(1, keep_positions)
    finally:
        for h in handles:
            h.remove()
        assert_zero_hooks(teacher_model, context="after_distill_teacher_forward")

    layer_acts = [captures[name] for name in ticket.layer_names]
    return t_logits.detach().float(), layer_acts


@torch.no_grad()
def evaluate_student_nll_and_kl(
    student: CompactStudentLM,
    eval_examples: Sequence[SupervisedExample],
    *,
    pad_id: int,
    device: torch.device,
    batch_size: int = 8,
    teacher_model: nn.Module | None = None,
    precomputed_teacher_logits: Sequence[torch.Tensor] | None = None,
) -> dict[str, float]:
    """Evaluate student completion/continuation NLL and exact KL(teacher || student)."""
    was_training = student.training
    student.eval()
    total_tokens = 0
    total_nll = 0.0
    total_kl = 0.0
    has_kl = (teacher_model is not None) or (precomputed_teacher_logits is not None)

    try:
        for start in range(0, len(eval_examples), batch_size):
            chunk = eval_examples[start : start + batch_size]
            max_len = max(len(ex.prompt_ids) + len(ex.completion_ids) - 1 for ex in chunk)
            rows: list[list[int]] = []
            masks: list[list[int]] = []
            pos_set: set[int] = set()
            spans: list[tuple[int, list[int]]] = []

            for ex in chunk:
                p = list(ex.prompt_ids)
                c = list(ex.completion_ids)
                seq = p + c[:-1]
                pad = max_len - len(seq)
                rows.append(seq + [pad_id] * pad)
                masks.append([1] * len(seq) + [0] * pad)
                st = len(p) - 1
                pos_set.update(range(st, st + len(c)))
                spans.append((st, c))

            positions = sorted(pos_set)
            pos_t = torch.tensor(positions, dtype=torch.long, device=device)
            ids_t = torch.tensor(rows, dtype=torch.long, device=device)
            mask_t = torch.tensor(masks, dtype=torch.long, device=device)

            s_out = student(ids_t, attention_mask=mask_t, logits_to_keep=pos_t).logits.float()

            offsets = {pos: i for i, pos in enumerate(positions)}
            s_logits_list: list[torch.Tensor] = []
            tgt_list: list[torch.Tensor] = []
            for i, (st, c) in enumerate(spans):
                off = offsets[st]
                s_logits_list.append(s_out[i, off : off + len(c)])
                tgt_list.append(torch.tensor(c, dtype=torch.long, device=device))

            s_flat = torch.cat(s_logits_list, dim=0)
            t_flat = torch.cat(tgt_list, dim=0)
            total_nll += float(F.cross_entropy(s_flat, t_flat, reduction="sum").item())
            total_tokens += int(t_flat.numel())

            if has_kl:
                if precomputed_teacher_logits is not None:
                    teach_flat = torch.cat(
                        [precomputed_teacher_logits[i] for i in range(start, start + len(chunk))],
                        dim=0,
                    ).to(device=device, dtype=torch.float32)
                else:
                    assert teacher_model is not None
                    try:
                        t_out = teacher_model(
                            input_ids=ids_t,
                            attention_mask=mask_t,
                            use_cache=False,
                            logits_to_keep=pos_t,
                        )
                        t_logits = t_out.logits if hasattr(t_out, "logits") else t_out
                    except TypeError:
                        t_out = teacher_model(input_ids=ids_t, attention_mask=mask_t, use_cache=False)
                        t_logits = (t_out.logits if hasattr(t_out, "logits") else t_out).index_select(1, pos_t)
                    teach_flat = torch.cat(
                        [t_logits[i, offsets[st] : offsets[st] + len(c)].float() for i, (st, c) in enumerate(spans)],
                        dim=0,
                    )
                log_pt = F.log_softmax(teach_flat, dim=-1)
                log_ps = F.log_softmax(s_flat, dim=-1)
                kl_sum = float((torch.exp(log_pt) * (log_pt - log_ps)).sum().item())
                total_kl += kl_sum
    finally:
        student.train(was_training)

    denom = float(max(1, total_tokens))
    out_metrics = {
        "nll": total_nll / denom,
        "tokens": float(total_tokens),
    }
    if has_kl:
        out_metrics["teacher_kl"] = total_kl / denom
    return out_metrics


class TicketPathDistiller:
    """Distill a frozen teacher into a standalone CompactStudentLM guided by a TicketPathArtifact."""

    def __init__(
        self,
        student_config: CompactStudentConfig,
        *,
        teacher_model: nn.Module | None = None,
        ticket: TicketPathArtifact | None = None,
        device: torch.device | str = "cpu",
    ) -> None:
        self.student_config = student_config
        self.teacher_model = teacher_model
        self.ticket = ticket
        self.device = torch.device(device)

    def train(
        self,
        train_examples: Sequence[SupervisedExample],
        val_examples: Sequence[SupervisedExample],
        config: DistillConfig,
        *,
        batch_plan: Sequence[Sequence[int]] | None = None,
    ) -> DistillResult:
        if not train_examples:
            raise ValueError("train_examples must be nonempty")
        if config.use_teacher and (self.teacher_model is None or self.ticket is None):
            raise ValueError("teacher_model and ticket are required when use_teacher=True")
        if self.ticket is not None and len(self.ticket.layer_names) != self.student_config.num_layers:
            raise ValueError(
                f"Student num_layers={self.student_config.num_layers} must match "
                f"ticket tracked layers={len(self.ticket.layer_names)}"
            )

        started = perf_counter()
        torch.manual_seed(config.seed)
        student = CompactStudentLM(self.student_config).to(self.device)

        projectors: TicketHiddenProjectors | None = None
        imp_weights: list[torch.Tensor] = []
        trainable_params: list[nn.Parameter] = list(student.parameters())

        if config.use_teacher and config.beta_hid > 0.0:
            assert self.ticket is not None
            projectors = TicketHiddenProjectors(self.student_config.d_model, self.ticket).to(self.device)
            trainable_params.extend(projectors.parameters())
            imp_weights = [
                self.ticket.importance_weights[name].to(device=self.device, dtype=torch.float32)
                for name in self.ticket.layer_names
            ]

        optimizer = torch.optim.AdamW(trainable_params, lr=config.lr, weight_decay=config.weight_decay)
        plan = (
            list(batch_plan)
            if batch_plan is not None
            else make_batch_plan(len(train_examples), config.steps, config.batch_size, config.seed)
        )

        if self.teacher_model is not None:
            self.teacher_model.eval()
            assert_zero_hooks(self.teacher_model, context="before_distill_loop")

        best_val_nll = float("inf")
        best_student_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
        loss_history: list[dict[str, float]] = []

        for step in range(config.steps):
            lr_now = _cosine_warmup_lr(step, config.steps, config.warmup_steps, config.lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            batch_examples = [train_examples[idx] for idx in plan[step]]
            batch = _prepare_batch(
                batch_examples,
                pad_id=self.student_config.pad_token_id,
                max_seq_len=config.max_seq_len,
                prompt_ce_weight=config.prompt_ce_weight,
                prompt_kl_weight=config.prompt_kl_weight,
                max_kl_positions=config.max_kl_positions_per_seq,
                device=self.device,
            )
            input_ids: torch.Tensor = batch["input_ids"]  # type: ignore[assignment]
            attn_mask: torch.Tensor = batch["attention_mask"]  # type: ignore[assignment]
            targets: torch.Tensor = batch["targets"]  # type: ignore[assignment]
            ce_weights: torch.Tensor = batch["ce_weights"]  # type: ignore[assignment]
            kl_weights: torch.Tensor = batch["kl_weights"]  # type: ignore[assignment]
            keep_pos: torch.Tensor = batch["keep_positions"]  # type: ignore[assignment]

            student.train()
            if projectors is not None:
                projectors.train()
            optimizer.zero_grad(set_to_none=True)

            want_hid = bool(config.use_teacher and config.beta_hid > 0.0 and projectors is not None)
            s_out = student(
                input_ids,
                attention_mask=attn_mask,
                return_hidden_states=want_hid,
                logits_to_keep=keep_pos,
            )
            s_logits_sel = s_out.logits.float()  # [B, K_pos, V]

            # 1. Hard-label cross-entropy on kept positions (includes all completion tokens + sampled prompt tokens)
            tgt_sel = targets.index_select(1, keep_pos)  # [B, K_pos]
            ce_w_sel = ce_weights.index_select(1, keep_pos)  # [B, K_pos]
            per_tok_ce = F.cross_entropy(
                s_logits_sel.reshape(-1, s_logits_sel.shape[-1]),
                tgt_sel.reshape(-1),
                ignore_index=-100,
                reduction="none",
            ).reshape_as(tgt_sel)
            loss_ce = (per_tok_ce * ce_w_sel).sum() / ce_w_sel.sum().clamp(min=1e-8)

            loss_kl = torch.zeros((), device=self.device, dtype=torch.float32)
            loss_hid = torch.zeros((), device=self.device, dtype=torch.float32)

            if config.use_teacher:
                assert self.teacher_model is not None and self.ticket is not None
                t_logits_sel, t_layer_acts = _teacher_forward_and_capture(
                    self.teacher_model, input_ids, attn_mask, keep_pos, self.ticket
                )

                # 2. Soft-distribution KL divergence at temperature T
                if config.alpha_kl > 0.0:
                    temp = config.kl_temperature
                    log_pt = F.log_softmax(t_logits_sel / temp, dim=-1)
                    log_ps = F.log_softmax(s_logits_sel / temp, dim=-1)
                    kl_tok = (torch.exp(log_pt) * (log_pt - log_ps)).sum(dim=-1) * (temp * temp)
                    kl_w_sel = kl_weights.index_select(1, keep_pos)
                    loss_kl = (kl_tok * kl_w_sel).sum() / kl_w_sel.sum().clamp(min=1e-8)

                # 3. Sparse lottery-ticket subspace hidden alignment (importance-weighted RMS-normalized MSE + Cosine)
                if want_hid:
                    assert projectors is not None and s_out.hidden_states is not None
                    valid = attn_mask.bool()
                    hid_terms: list[torch.Tensor] = []
                    for l_idx in range(len(self.ticket.layer_names)):
                        h_s = s_out.hidden_states[l_idx][valid].float()  # [M, d_model]
                        y_t = t_layer_acts[l_idx][valid].float()  # [M, K_l]
                        y_s = projectors(l_idx, h_s)  # [M, K_l]

                        z_t = y_t / (y_t.pow(2).mean(dim=-1, keepdim=True).sqrt() + 1e-5)
                        z_s = y_s / (y_s.pow(2).mean(dim=-1, keepdim=True).sqrt() + 1e-5)

                        w_l = imp_weights[l_idx]  # [K_l], mean = 1.0
                        smooth_l1 = (F.smooth_l1_loss(z_s, z_t, reduction="none", beta=1.0) * w_l[None, :]).mean()
                        sw = w_l.sqrt()[None, :]
                        cos_l = 1.0 - F.cosine_similarity(z_s * sw, z_t * sw, dim=-1).mean()
                        hid_terms.append(0.5 * smooth_l1 + 0.5 * cos_l)
                    loss_hid = torch.stack(hid_terms).mean()

            total_loss = (
                config.gamma_ce * loss_ce
                + config.alpha_kl * loss_kl
                + config.beta_hid * loss_hid
            )
            if not torch.isfinite(total_loss):
                raise RuntimeError(f"Non-finite distillation loss at step {step}")

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=config.grad_clip_norm)
            optimizer.step()

            loss_history.append(
                {
                    "step": float(step),
                    "total_loss": float(total_loss.detach().item()),
                    "loss_ce": float(loss_ce.detach().item()),
                    "loss_kl": float(loss_kl.detach().item()),
                    "loss_hid": float(loss_hid.detach().item()),
                    "lr": lr_now,
                }
            )

            if val_examples and ((step + 1) % config.eval_every == 0 or step == config.steps - 1):
                val_nll = evaluate_student_nll_and_kl(
                    student,
                    val_examples,
                    pad_id=self.student_config.pad_token_id,
                    device=self.device,
                    batch_size=max(4, config.batch_size),
                )["nll"]
                if val_nll < best_val_nll:
                    best_val_nll = val_nll
                    best_student_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}

        if self.teacher_model is not None:
            assert_zero_hooks(self.teacher_model, context="after_distill_loop")

        final_val_nll = (
            evaluate_student_nll_and_kl(
                student,
                val_examples,
                pad_id=self.student_config.pad_token_id,
                device=self.device,
                batch_size=max(4, config.batch_size),
            )["nll"]
            if val_examples
            else float("nan")
        )
        if val_examples and best_val_nll < float("inf"):
            student.load_state_dict({k: v.to(self.device) for k, v in best_student_state.items()})
        student.eval()

        return DistillResult(
            student=student,
            train_wall_seconds=perf_counter() - started,
            steps_executed=config.steps,
            initial_loss=loss_history[0]["total_loss"],
            final_loss=loss_history[-1]["total_loss"],
            best_val_nll=best_val_nll if val_examples else float("nan"),
            final_val_nll=final_val_nll,
            loss_history=loss_history,
        )
