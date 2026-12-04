"""Load pinned local pretrained snapshots and verify the evaluated tensor bytes."""

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import torch
from huggingface_hub.constants import is_offline_mode
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

from .guards import ProtocolError, sha256_file


@dataclass(frozen=True)
class Snapshot:
    repo: str
    revision: str
    dtype: torch.dtype
    checkpoint_sha256: str | None


QWEN = Snapshot("Qwen/Qwen3.5-0.8B", "4d58a7b524cd33ed843d5125be8cd8f0a452d9bf",
                torch.float32, "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696")
GPT2 = Snapshot("openai-community/gpt2", "607a30d783dfa663caf39e06633721c8d4cfcd7e",
                torch.float32, None)
PROBE_TEXT = "The answer is"
TOKENIZER_SHA256 = {
    QWEN: "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    GPT2: "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6",
}


class SnapshotUnavailable(ProtocolError):
    """A local revision is missing files needed for a pretrained forward."""


def local_snapshot(spec, hub):
    return hub / f"models--{spec.repo.replace('/', '--')}" / "snapshots" / spec.revision


def default_hub():
    home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    return Path(os.environ.get("HF_HUB_CACHE", home / "hub"))


def _bytes(tensor):
    return memoryview(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())


def tensor_sha256(tensor):
    return hashlib.sha256(_bytes(tensor)).hexdigest()


def model_sha256(model):
    digest = hashlib.sha256()
    named = [(f"state:{key}", val) for key, val in model.state_dict().items()]
    named.extend((f"buffer:{key}", val) for key, val in model.named_buffers())
    for key, value in sorted(named):
        digest.update(json.dumps((key, list(value.shape), str(value.dtype))).encode())
        digest.update(_bytes(value))
    return digest.hexdigest()


def _verify_tensor(key, actual, expected):
    expected = expected.to(dtype=actual.dtype)
    if tuple(expected.shape) != tuple(actual.shape) or tensor_sha256(expected) != tensor_sha256(actual):
        raise ProtocolError(f"快照和已加载张量字节不同 {key}")


def _verify_weights(model, paths, spec):
    """Compare all executed text tensors against the safetensors payload."""
    state = dict(model.named_parameters(remove_duplicate=False))
    checked = {}
    excluded = []
    for path in paths:
        with safe_open(path, framework="pt", device="cpu") as weights:
            for source in weights.keys():
                if spec == QWEN and source.startswith(("model.visual.", "mtp.")):
                    excluded.append(source)
                    continue
                key = source.replace("model.language_model.", "model.", 1) if spec == QWEN else source
                if spec == GPT2 and key not in state and f"transformer.{key}" in state:
                    key = f"transformer.{key}"
                if key not in state or key in checked:
                    raise ProtocolError(f"检查点张量映射不符 {source}")
                saved = weights.get_tensor(source)
                _verify_tensor(key, state[key], saved)
                checked[key] = str(saved.dtype)
    missing = set(state).difference(checked)
    tied = {"lm_head.weight"} == missing and (
        model.get_input_embeddings().weight is model.get_output_embeddings().weight)
    if missing and not tied:
        raise ProtocolError(f"存在未验证模型张量 {sorted(missing)}")
    return {"matched_tensors": len(checked), "tied_names": sorted(missing),
            "source_dtypes": sorted(set(checked.values())),
            "executed_parameter_dtypes": sorted({str(value.dtype) for value in state.values()}),
            "skipped_nontext_checkpoint_tensors": len(excluded)}


def _hashed_files(snapshot, paths, spec):
    hashes = {}
    for path in sorted(set(paths)):
        digest = sha256_file(path)
        blob = path.resolve().name
        if path.is_symlink() and len(blob) == 64 and digest != blob:
            raise ProtocolError(f"缓存内容寻址验证失败 {path.name}")
        if path.name == "tokenizer.json" and digest != TOKENIZER_SHA256[spec]:
            raise ProtocolError("本地 tokenizer 内容与固定修订不一致")
        if path.name.endswith(".safetensors"):
            if spec.checkpoint_sha256 and digest != spec.checkpoint_sha256:
                raise ProtocolError(f"固定检查点 SHA-256 不符 {path.name}")
            if spec == GPT2 and (not path.is_symlink() or len(blob) != 64):
                raise ProtocolError("GPT-2 必须来自固定修订内可验证的内容寻址 safetensors")
        hashes[path.name] = digest
    return hashes


def _assert_offline():
    if any(os.environ.get(key) != "1" for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")):
        raise ProtocolError("必须在导入 Hugging Face 前启用离线变量")
    if not is_offline_mode():
        raise ProtocolError("Hugging Face 未进入离线模式")


def try_local_pretrained(spec, hub):
    _assert_offline()
    snapshot = local_snapshot(spec, hub)
    start = perf_counter()
    try:
        tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    except (OSError, ValueError) as error:
        if (snapshot / "tokenizer.json").is_file():
            raise SnapshotUnavailable(f"{spec.repo} tokenizer {snapshot}: {error}") from error
        return None, {"repo": spec.repo, "revision": spec.revision, "snapshot": str(snapshot),
                      "status": "local_tokenizer_missing", "load_error": str(error),
                      "probe_wall_seconds": perf_counter() - start}
    token_ids = tokenizer.encode(PROBE_TEXT, add_special_tokens=False)
    weight_files = sorted(snapshot.glob("*.safetensors"))
    load_start = perf_counter()
    try:
        model, info = AutoModelForCausalLM.from_pretrained(
            snapshot, local_files_only=True, trust_remote_code=False, use_safetensors=True,
            dtype=spec.dtype, attn_implementation="sdpa", output_loading_info=True,
        )
    except (OSError, ValueError) as error:
        if not weight_files or not (snapshot / "config.json").is_file():
            return None, {
                "repo": spec.repo, "revision": spec.revision, "snapshot": str(snapshot),
                "status": "local_weights_or_config_missing", "tokenizer_probe_ids": token_ids,
                "files": _hashed_files(snapshot, list(snapshot.glob("*.json")), spec),
                "load_error": str(error), "probe_wall_seconds": perf_counter() - start,
            }
        raise
    if any(info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ProtocolError(f"不完整的 pretrained 加载 {info}")
    model.eval().requires_grad_(False)
    load_seconds = perf_counter() - load_start
    hash_start = perf_counter()
    files = weight_files + list(snapshot.glob("*.json")) + list(snapshot.glob("*.txt"))
    file_hashes = _hashed_files(snapshot, files, spec)
    consistency = _verify_weights(model, weight_files, spec)
    checkpoint_hash_seconds = perf_counter() - hash_start
    sentinel = model.get_input_embeddings().weight[0]
    generator = torch.Generator(device="cpu").manual_seed(9842)
    random_values = torch.randn(sentinel.shape, generator=generator).to(sentinel.dtype)
    try:
        _verify_tensor("random substitution", random_values, sentinel)
    except ProtocolError:
        random_rejected = True
    else:
        raise ProtocolError("随机替换反例通过了真实权重校验")
    hash_start = perf_counter()
    before_sha = model_sha256(model)
    state_hash_seconds = perf_counter() - hash_start
    forward_start = perf_counter()
    with torch.no_grad():
        tokens = torch.tensor([token_ids], dtype=torch.long)
        out = model(input_ids=tokens, attention_mask=torch.ones_like(tokens), use_cache=False,
                    output_hidden_states=True, logits_to_keep=1)
    if not out.logits.isfinite().all() or not out.hidden_states[-1].isfinite().all():
        raise ProtocolError("预训练主干探针包含非有限值")
    evidence = {
        "status": "offline_pretrained_verified", "repo": spec.repo, "revision": spec.revision,
        "snapshot": str(snapshot), "files": file_hashes, "model_class": type(model).__name__,
        "probe_text": PROBE_TEXT, "tokenizer_probe_ids": token_ids,
        "forward_probe": {"logits_shape": list(out.logits.shape), "hidden_shape": list(out.hidden_states[-1].shape),
                          "logits_sha256": tensor_sha256(out.logits), "device": str(out.logits.device)},
        "consistency": consistency, "random_replacement_rejected": random_rejected,
        "model_sha256_before": before_sha, "model_load_wall_seconds": load_seconds,
        "tokenizer_load_wall_seconds": load_start - start,
        "snapshot_and_consistency_wall_seconds": checkpoint_hash_seconds,
        "model_initial_hash_wall_seconds": state_hash_seconds,
        "forward_probe_wall_seconds": perf_counter() - forward_start,
        "model_parameter_storage_bytes": sum(p.numel() * p.element_size() for p in model.parameters()),
    }
    return (model, tokenizer), evidence
