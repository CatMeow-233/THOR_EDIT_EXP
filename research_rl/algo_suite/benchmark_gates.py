"""Audit sample isolation across all scorer and candidate ledgers."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict

_MODULE_TAGS = {
    "editing": ("editing", "editing_shared", "exp_weight_search", "exp_safe_synthesis"),
    "block_rl": ("block_rl",),
}
_SUPPORT_ROLE = re.compile(r"\b(?:support|train|training|search|calibration|old probe)\b")
_EVALUATION_ROLE = re.compile(
    r"\b(?:eval|evaluation|ood|test|holdout|held out|counterfactual|no scaffold|unscaffolded|de scaffolded)\b"
)


def canonical_json(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _words(value: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", value.lower()))


def _valid_id(sample_id: str, module: str, seed: int, role: str) -> bool:
    words = f" {_words(sample_id)} "
    role_words = _words(role)
    module_tags = _MODULE_TAGS.get(module, (module,))
    if f" {role_words} " not in words or not any(f" {_words(tag)} " in words for tag in module_tags):
        return False
    # Require the seed preceding the role, or an explicitly tagged seed elsewhere.
    seed_text = re.escape(str(seed))
    role_pattern = r"[^a-z0-9]+".join(role_words.split())
    identifier = sample_id.lower()
    prefix = re.split(rf"(?<![a-z0-9]){role_pattern}(?![a-z0-9])", identifier, maxsplit=1)[0]
    return bool(re.search(rf"(?<![a-z0-9+-]){seed_text}(?![a-z0-9])", prefix)
                or re.search(rf"(?<![a-z0-9])(?:seed[_.:/= ]*|s){seed_text}(?![a-z0-9])", identifier))


def _valid_role(phase: str, role: str) -> bool:
    words = _words(role)
    evaluation = bool(_EVALUATION_ROLE.search(words)) or words == "train templates"
    support = bool(_SUPPORT_ROLE.search(words))
    return bool(words) and (not evaluation if phase == "support" else evaluation or not support)


def _manifest(rows: list[tuple[str, str]]) -> dict:
    return {"count": len(rows), "sha256": sha256(canonical_json(sorted(rows)))}


def check_record_isolation(ledgers) -> dict:
    """Accept (phase, module, seed, records) ledgers and audit them as one corpus."""
    phases: dict[str, list] = {"support": [], "evaluation": []}
    by_role: dict[tuple, list] = defaultdict(list)
    hashes: dict[str, set] = defaultdict(set)
    ids: Counter = Counter()
    invalid = []
    for phase, module, seed, records in ledgers:
        source = {"phase": phase, "module": module, "seed": seed}
        if phase not in phases or not isinstance(records, list) or not records:
            invalid.append({**source, "reason": "missing nonempty records list or unknown phase"})
            continue
        for index, record in enumerate(records):
            record = record if isinstance(record, dict) else {}
            sample_id, role, digest = (record.get(field) for field in ("id", "role", "content_sha256"))
            if not all(isinstance(item, str) and item for item in (sample_id, role, digest)):
                invalid.append({**source, "index": index, "reason": "missing id, role, or content sha256"})
                continue
            if not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
                invalid.append({**source, "id": sample_id, "reason": "invalid content sha256"})
                continue
            if not _valid_role(phase, role) or not _valid_id(sample_id, module, seed, role):
                invalid.append({**source, "id": sample_id, "role": role, "reason": "role or id disagrees with source"})
            digest = digest.lower()
            ids[sample_id] += 1
            phases[phase].append((sample_id, digest))
            by_role[phase, module, seed, role].append((sample_id, digest))
            hashes[digest].add((phase, module, _words(role)))

    duplicate_ids = sorted(sample_id for sample_id, count in ids.items() if count > 1)
    support_eval, eval_roles = [], []
    for digest, groups in sorted(hashes.items()):
        evaluation = sorted(group[1:] for group in groups if group[0] == "evaluation")
        if evaluation and any(group[0] == "support" for group in groups):
            support_eval.append({"content_sha256": digest, "groups": sorted(groups)})
        if len(evaluation) > 1:
            eval_roles.append({"content_sha256": digest, "roles": evaluation})
    return {
        "pass": all(phases.values()) and not (invalid or duplicate_ids or support_eval or eval_roles),
        "support": _manifest(phases["support"]),
        "evaluation": _manifest(phases["evaluation"]),
        "roles": [
            {"phase": phase, "module": module, "seed": seed, "role": role, **_manifest(rows)}
            for (phase, module, seed, role), rows in sorted(by_role.items())
        ],
        "invalid_record_count": len(invalid),
        "invalid_record_examples": invalid[:10],
        "duplicate_id_count": len(duplicate_ids),
        "duplicate_id_examples": duplicate_ids[:10],
        "support_evaluation_content_overlap": len(support_eval),
        "support_evaluation_examples": support_eval[:10],
        "evaluation_role_content_overlap": len(eval_roles),
        "evaluation_role_examples": eval_roles[:10],
    }
