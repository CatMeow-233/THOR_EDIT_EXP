"""Offline Qwen text inference and auditable token sampling."""

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
from time import perf_counter

import torch

from research_rl.hutter_nlu.pretrained import (
    QWEN, _hashed_files, _verify_weights, default_hub, local_snapshot, model_sha256,
)


def select_device(device="auto", *, local_rank=None):
    """Bind a CUDA worker to LOCAL_RANK, independent of its global RANK."""
    requested = str(device)
    launched = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if requested == "auto":
        if not launched and torch.backends.mps.is_available():
            requested = "mps"
        else:
            requested = "cuda" if torch.cuda.is_available() else "cpu"
    target = torch.device(requested)
    if target.type == "cuda":
        if local_rank is None and "LOCAL_RANK" in os.environ:
            local_rank = int(os.environ["LOCAL_RANK"])
        if target.index is not None and local_rank is not None and target.index != local_rank:
            raise ValueError("CUDA device index disagrees with LOCAL_RANK")
        index = target.index if target.index is not None else (0 if local_rank is None else local_rank)
        if not torch.cuda.is_available() or not 0 <= index < torch.cuda.device_count():
            raise ValueError(f"CUDA device cuda:{index} is not locally available")
        torch.cuda.set_device(index)
        return torch.device("cuda", index)
    if target.type == "mps" and torch.backends.mps.is_available():
        if launched:
            raise ValueError("A multi-rank MPS run would replicate the model on one device")
        return torch.device("mps")
    if target.type == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported or unavailable device {target}")


def load_pretrained(model_path, device, dtype):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    supplied = (local_snapshot(QWEN, default_hub()) if model_path is None else Path(model_path)).expanduser()
    if supplied.is_file():
        if supplied.suffix != ".safetensors":
            raise ValueError(f"Expected a Qwen snapshot directory or a safetensors shard: {supplied}")
        supplied = supplied.parent
    snapshot = supplied.resolve()
    shards = sorted(snapshot.glob("*.safetensors"))
    for filename in ("config.json", "tokenizer.json"):
        if not (snapshot / filename).is_file():
            raise FileNotFoundError(f"Missing offline Qwen file {snapshot / filename}")
    if not shards:
        raise FileNotFoundError(f"No local safetensors in {snapshot}")
    started = perf_counter()
    hashes = _hashed_files(
        snapshot, shards + list(snapshot.glob("*.json")) + list(snapshot.glob("*.jinja")) + list(snapshot.glob("*.txt")),
        QWEN,
    )
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    model, loading = AutoModelForCausalLM.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        dtype=dtype, attn_implementation="sdpa", output_loading_info=True,
    )
    if any(loading.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise RuntimeError(f"Incomplete Qwen checkpoint load: {loading}")
    config = model.config
    if (config.model_type, config.hidden_size, config.num_hidden_layers) != ("qwen3_5_text", 1024, 24):
        raise ValueError("The local weights must be the Qwen3.5-0.8B text model")
    consistency = _verify_weights(model, shards, QWEN)
    fingerprint = model_sha256(model)
    model.eval().requires_grad_(False).to(device)
    actual = next(model.parameters())
    raw_config = json.loads((snapshot / "config.json").read_text())
    raw_text_config = raw_config.get("text_config", raw_config)
    identity = {
        "model_id": QWEN.repo, "revision": QWEN.revision, "snapshot": str(snapshot),
        "local_path_override": model_path is not None, "local_files_only": True,
        "files": hashes, "checkpoint_text_consistency": consistency,
        "text_parameter_sha256": fingerprint, "model_class": type(model).__name__,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "device": str(actual.device), "dtype": str(actual.dtype),
        "checkpoint_dtype": raw_text_config.get("dtype", raw_text_config.get("torch_dtype")),
        "cuda_device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "global_rank": int(os.environ.get("RANK", "0")), "local_rank": device.index if device.type == "cuda" else None,
        "load_and_verify_seconds": perf_counter() - started,
    }
    return model, tokenizer, identity


@dataclass(frozen=True)
class Generation:
    prompt_index: int
    draw_index: int
    prompt_ids: list[int]
    completion_ids: list[int]
    text: str
    stop_reason: str
    model_logprobs: list[float]
    sampling_logprobs: list[float]

    @property
    def eos(self):
        return self.stop_reason == "eos"

    @property
    def truncated(self):
        return self.stop_reason == "length"


def _sample_tokens(logits, temperature, top_p, uniforms):
    if temperature == 0:
        ids = logits.argmax(dim=-1, keepdim=True)
        behavior = torch.zeros_like(ids, dtype=torch.float32)
    else:
        policy_logits = logits / temperature
        if top_p == 1:
            order = None
            probabilities = policy_logits.softmax(dim=-1)
        else:
            ordered, order = policy_logits.sort(dim=-1, descending=True)
            probabilities = ordered.softmax(dim=-1)
            discard = probabilities.cumsum(dim=-1) - probabilities >= top_p
            probabilities = probabilities.masked_fill(discard, 0)
            probabilities = probabilities / probabilities.sum(dim=-1, keepdim=True)
        cumulative = probabilities.cumsum(dim=-1)
        # Ensure rounding in the last CDF cell cannot select a zero-mass token.
        index = (cumulative <= uniforms * cumulative[:, -1:]).sum(dim=-1, keepdim=True)
        index = index.clamp(max=probabilities.shape[-1] - 1)
        ids = index if order is None else order.gather(-1, index)
        behavior = probabilities.gather(-1, index).log()
    model = logits.gather(-1, ids) - logits.logsumexp(dim=-1, keepdim=True)
    return ids.squeeze(-1), model.squeeze(-1), behavior.squeeze(-1)


class QwenIO:
    """The interface used by both stages for identical input and token accounting."""

    def encode_text(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def encode_prompt(self, prompt):
        rendered = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False,
        )
        return self.encode_text(rendered)

    def encode_completion(self, completion, *, eos=True):
        ids = self.encode_text(completion)
        if eos:
            ids.append(self.tokenizer.eos_token_id)
        return ids

    def forward(self, input_ids, attention_mask=None, **kwargs):
        tokens = torch.as_tensor(input_ids, dtype=torch.long, device=self.device)
        if tokens.ndim == 1:
            tokens = tokens.unsqueeze(0)
        if attention_mask is not None:
            attention_mask = torch.as_tensor(attention_mask, dtype=torch.long, device=self.device)
            if attention_mask.ndim == 1:
                attention_mask = attention_mask.unsqueeze(0)
        kwargs.setdefault("use_cache", False)
        return self.model(input_ids=tokens, attention_mask=attention_mask, **kwargs)

    def teacher_forcing(self, prompt_ids, completion_ids, *, temperature=1.0):
        """Return differentiable conditional log probabilities for each completion token."""
        return self.teacher_forcing_batch([(prompt_ids, completion_ids)], temperature=temperature)[0]

    def teacher_forcing_batch(self, sequences, *, temperature=1.0):
        if not math.isfinite(temperature) or temperature <= 0 or not sequences or any(len(p) == 0 or len(c) == 0 for p, c in sequences):
            raise ValueError("Teacher forcing requires nonempty prompts and completions, and temperature > 0")
        max_length = max(len(p) + len(c) - 1 for p, c in sequences)
        pad_id = self.tokenizer.pad_token_id
        rows, masks, positions = [], [], set()
        for prompt, completion in sequences:
            p, c = list(prompt), list(completion)
            padding = max_length - len(p) - len(c) + 1
            rows.append(p + c[:-1] + [pad_id] * padding)
            masks.append([1] * (len(p) + len(c) - 1) + [0] * padding)
            positions.update(range(len(p) - 1, len(p) + len(c) - 1))
        positions = sorted(positions)
        logits = self.forward(rows, masks, logits_to_keep=torch.tensor(positions, device=self.device)).logits
        offsets = {position: i for i, position in enumerate(positions)}
        result = []
        for i, (prompt, completion) in enumerate(sequences):
            start = offsets[len(prompt) - 1]
            predicted = logits[i, start : start + len(completion)].float() / temperature
            targets = torch.as_tensor(completion, dtype=torch.long, device=self.device)
            result.append(predicted.gather(-1, targets[:, None]).squeeze(-1) - predicted.logsumexp(dim=-1))
        return result

    @torch.no_grad()
    def generate(
        self, prompts, *, draws=1, max_new_tokens=24, temperature=0.0, top_p=1.0, seed=0,
        on_forward=None, use_cache=False, fixed_steps=False,
    ):
        """Generate unconstrained complete responses, creating at most one cache per call."""
        if isinstance(prompts, str):
            prompts = [prompts]
        if (not prompts or draws < 1 or max_new_tokens < 1 or not math.isfinite(temperature)
                or temperature < 0 or not 0 < top_p <= 1):
            raise ValueError("Invalid generation configuration")
        encoded = [self.encode_prompt(prompt) for prompt in prompts]
        prompt_ids = [ids for ids in encoded for _ in range(draws)]
        width = max(map(len, prompt_ids))
        rows = len(prompt_ids)
        pad = self.tokenizer.pad_token_id
        configured_eos = self.model.generation_config.eos_token_id
        stop_ids = set(configured_eos if isinstance(configured_eos, (list, tuple)) else [configured_eos])
        stop_ids.add(self.tokenizer.eos_token_id)
        tokens = torch.tensor([[pad] * (width - len(ids)) + ids for ids in prompt_ids], device=self.device)
        mask = torch.tensor([[0] * (width - len(ids)) + [1] * len(ids) for ids in prompt_ids], device=self.device)
        generator = torch.Generator(device="cpu").manual_seed(seed)
        draws_uniform = torch.rand((max_new_tokens, rows, 1), generator=generator).to(self.device)
        completions, model_lps, sample_lps = ([[] for _ in prompt_ids] for _ in range(3))
        active = [True] * rows
        cache = None
        for step in range(max_new_tokens):
            position = (mask.cumsum(dim=1) - 1).clamp(min=0)
            previous = cache is not None
            inputs = tokens[:, -1:] if previous else tokens
            input_positions = position[:, -1:] if previous else position
            event = None
            if on_forward is not None:
                new_mask = mask[:, -1:] if previous else mask
                event = {
                    "kind": "prefill" if step == 0 else "decode", "step": step, "rows": rows,
                    "physical_tokens": inputs.numel(), "effective_tokens": int(new_mask.sum().item()),
                    "cache_reused": previous, "prefix_tokens_reused": int(mask[:, :-1].sum().item()) if previous else 0,
                    "active_rows": sum(active), "input_shape": list(inputs.shape),
                }
            output = self.forward(
                inputs, mask, position_ids=input_positions, use_cache=use_cache, past_key_values=cache, logits_to_keep=1,
            )
            if event is not None:
                on_forward(event)
            cache = output.past_key_values
            ids, model_lp, sample_lp = _sample_tokens(output.logits[:, -1].float(), temperature, top_p, draws_uniform[step])
            token_ids = ids.tolist()
            model_values, sampling_values = model_lp.tolist(), sample_lp.tolist()
            for row, token in enumerate(token_ids):
                if active[row]:
                    completions[row].append(token)
                    model_lps[row].append(model_values[row])
                    sample_lps[row].append(sampling_values[row])
                    active[row] = token not in stop_ids
            if not any(active) and not fixed_steps:
                break
            new_mask = torch.tensor(active, dtype=mask.dtype, device=self.device)[:, None]
            emitted = ids[:, None].masked_fill(new_mask == 0, pad)
            tokens = torch.cat((tokens, emitted), dim=1)
            mask = torch.cat((mask, new_mask), dim=1)
        result = []
        for row, (prefix, completion) in enumerate(zip(prompt_ids, completions)):
            ended = bool(completion and completion[-1] in stop_ids)
            decoded = self.tokenizer.decode(completion[:-1] if ended else completion, clean_up_tokenization_spaces=False)
            result.append(Generation(
                row // draws, row % draws, prefix, completion, decoded, "eos" if ended else "length",
                model_lps[row], sample_lps[row],
            ))
        return result
