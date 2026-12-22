# -*- coding: utf-8 -*-
"""
Shared loader for the tests/thor_perf regression tests.

The tests import the real files under verl/ (dp_actor.py, chunked_logprob.py,
ulysses.py, core_algos.py, torch_functional.py, ...). Packages that are not needed
for the code under test and are not installed on a CPU test box (tensordict,
transformers, flash_attn, vllm, ray) are replaced by small stand-ins in
sys.modules; the verl package __init__ files (which import those) are skipped by
registering bare package modules whose __path__ points at the real directories.

THOR_REPO_ROOT can point at another checkout, as in tests/thor_fixes.
"""
import importlib
import importlib.util
import os
import sys
import types
from collections import OrderedDict

_DEFAULT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
REPO_ROOT = os.path.abspath(os.environ.get("THOR_REPO_ROOT", _DEFAULT_ROOT))


def repo_path(*parts):
    return os.path.join(REPO_ROOT, *parts)


def has_module(name):
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


class Cfg(dict):
    """dict with attribute access and .get, like an OmegaConf DictConfig."""

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError:
            raise AttributeError(k)

    def __setattr__(self, k, v):
        self[k] = v


# ---------------------------------------------------------------------------
# stand-ins
# ---------------------------------------------------------------------------


def _fake_bert_padding():
    import torch
    m = types.ModuleType("flash_attn.bert_padding")

    def rearrange(x, pattern):
        if pattern == "c b s ... -> (b s) c ...":
            c, b, s = x.shape[:3]
            return x.permute(1, 2, 0, *range(3, x.dim())).reshape(b * s, c, *x.shape[3:])
        if pattern == "b s ... -> (b s) ...":
            return x.reshape(x.shape[0] * x.shape[1], *x.shape[2:])
        raise NotImplementedError(pattern)

    def index_first_axis(x, indices):
        return x[indices]

    def unpad_input(hidden_states, attention_mask):
        seqlens = attention_mask.sum(dim=-1, dtype=torch.int32)
        indices = torch.nonzero(attention_mask.flatten(), as_tuple=False).flatten()
        cu = torch.nn.functional.pad(torch.cumsum(seqlens, dim=0, dtype=torch.int32), (1, 0))
        flat = hidden_states.reshape(-1, *hidden_states.shape[2:])
        return flat[indices], indices, cu, int(seqlens.max())

    def pad_input(hidden_states, indices, batch, seqlen):
        out = hidden_states.new_zeros(batch * seqlen, *hidden_states.shape[1:])
        out = out.index_put((indices,), hidden_states)
        return out.view(batch, seqlen, *hidden_states.shape[1:])

    m.rearrange, m.index_first_axis, m.unpad_input, m.pad_input = rearrange, index_first_axis, unpad_input, pad_input
    return m


def _stub(name, **attrs):
    m = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(m, k, v)
    return m


def _pkg(name, *rel):
    m = types.ModuleType(name)
    m.__path__ = [repo_path(*rel)]
    return m


_INSTALLED = False


def install():
    """Register the stand-ins and bare verl packages (idempotent)."""
    global _INSTALLED
    if _INSTALLED:
        return
    class _Dummy:
        pass
    mods = {
        "tensordict": _stub("tensordict", TensorDict=_Dummy),
        "transformers": _stub("transformers", PreTrainedTokenizer=_Dummy),
        "transformers.generation": _stub("transformers.generation"),
        "transformers.generation.logits_process": _stub("transformers.generation.logits_process",
                                                        TemperatureLogitsWarper=_Dummy,
                                                        TopKLogitsWarper=_Dummy,
                                                        TopPLogitsWarper=_Dummy),
        "flash_attn": _stub("flash_attn"),
        "flash_attn.bert_padding": _fake_bert_padding(),
        "verl": _pkg("verl", "verl"),
        "verl.utils": _pkg("verl.utils", "verl", "utils"),
        "verl.trainer": _pkg("verl.trainer", "verl", "trainer"),
        "verl.trainer.ppo": _pkg("verl.trainer.ppo", "verl", "trainer", "ppo"),
        "verl.workers": _pkg("verl.workers", "verl", "workers"),
        "verl.workers.actor": _pkg("verl.workers.actor", "verl", "workers", "actor"),
        "verl.workers.sharding_manager": _pkg("verl.workers.sharding_manager", "verl", "workers",
                                              "sharding_manager"),
    }
    mods["flash_attn"].bert_padding = mods["flash_attn.bert_padding"]
    mods["verl"].DataProto = _Dummy
    # The stand-ins are used even where the real packages are installed: the tests run
    # on CPU tensors, and the real flash_attn cross-entropy only takes CUDA tensors.
    # Run this directory in its own process (unittest discover -s tests/thor_perf).
    sys.modules.update(mods)
    # BasePPOActor from the real base.py
    base = importlib.import_module("verl.workers.actor.base")
    sys.modules["verl.workers.actor"].BasePPOActor = base.BasePPOActor
    _INSTALLED = True


def load(dotted):
    install()
    return importlib.import_module(dotted)


def dp_actor():
    install()
    return importlib.import_module("verl.workers.actor.dp_actor")


# ---------------------------------------------------------------------------
# tiny causal LM with the HF interface the actor uses
# ---------------------------------------------------------------------------


class ModelOutput(OrderedDict):
    """Like transformers' ModelOutput: an OrderedDict with attribute access.

    FSDP attaches its root pre-backward hook by walking the forward output; it walks
    OrderedDict subclasses (keeping the class) but not arbitrary objects.
    """

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError:
            raise AttributeError(k)


def tiny_lm(vocab=64, dim=16, tied=False, bias=False, dtype=None, lora_head=False, seed=0, model_type="qwen2"):
    import torch
    from torch import nn

    torch.manual_seed(seed)

    class LoraHead(nn.Module):
        """Stand-in for a LoRA-wrapped head: frozen base Linear plus trainable A/B."""

        def __init__(self, base, r=4, scale=0.5):
            super().__init__()
            self.base_layer = base
            self.base_layer.weight.requires_grad_(False)
            self.lora_A = nn.Linear(base.in_features, r, bias=False)
            self.lora_B = nn.Linear(r, base.out_features, bias=False)
            nn.init.normal_(self.lora_B.weight, std=0.1)
            self.scale = scale

        def forward(self, x):
            return self.base_layer(x) + self.scale * self.lora_B(self.lora_A(x))

    class TinyLM(nn.Module):

        def __init__(self):
            super().__init__()
            # forward returns lm_head(h) unchanged, as the Qwen2 forward does
            self.config = types.SimpleNamespace(model_type=model_type)
            self.embed = nn.Embedding(vocab, dim)
            self.mix = nn.Linear(dim, dim)
            self.norm_w = nn.Parameter(torch.ones(dim) + 0.1 * torch.randn(dim))
            head = nn.Linear(dim, vocab, bias=bias)
            if tied:
                head.weight = self.embed.weight
            self.lm_head = LoraHead(head) if lora_head else head

        def get_output_embeddings(self):
            return self.lm_head

        def forward(self, input_ids, attention_mask=None, position_ids=None, use_cache=False, **kw):
            h = self.embed(input_ids)
            h = h + torch.tanh(self.mix(h))
            h = h * self.norm_w
            return ModelOutput(logits=self.lm_head(h))

    m = TinyLM()
    if dtype is not None:
        m = m.to(dtype)
    return m


def make_actor(model, fused=None, entropy_no_grad=False, sp=1, eager_entropy=True):
    """DataParallelPPOActor around `model`; fused=None (stock) or a dict for fused_logprob."""
    mod = dp_actor()
    cfg = Cfg(use_remove_padding=True,
              ulysses_sequence_parallel_size=sp,
              entropy_no_grad_if_coeff_zero=entropy_no_grad)
    if fused is not None:
        cfg["fused_logprob"] = Cfg(dict(enable=True, **fused))
    actor = mod.DataParallelPPOActor(cfg, model, actor_optimizer=None)
    if eager_entropy:
        import verl.utils.torch_functional as verl_F
        actor.compute_entropy_from_logits = verl_F.entropy_from_logits
    return actor


def micro_batch(batch=3, prompt_len=5, resp_len=6, vocab=64, seed=1):
    """Left-padded prompts, right-padded responses, as the rollout produces them."""
    import torch
    g = torch.Generator().manual_seed(seed)
    seqlen = prompt_len + resp_len
    input_ids = torch.randint(1, vocab, (batch, seqlen), generator=g)
    attn = torch.ones(batch, seqlen, dtype=torch.long)
    for b in range(batch):
        lp = int(torch.randint(0, prompt_len - 1, (1,), generator=g))  # left pad of the prompt
        rp = int(torch.randint(0, resp_len - 1, (1,), generator=g))  # right pad of the response
        attn[b, :lp] = 0
        if rp:
            attn[b, seqlen - rp:] = 0
    input_ids = input_ids * attn
    pos = (torch.cumsum(attn, dim=1) - 1).clamp(min=0)
    return {
        "input_ids": input_ids,
        "attention_mask": attn,
        "position_ids": pos,
        "responses": input_ids[:, -resp_len:],
    }
