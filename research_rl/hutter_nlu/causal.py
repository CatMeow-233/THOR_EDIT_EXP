"""Causal teacher-forcing rows and isolated continuation forks."""

from copy import deepcopy
from dataclasses import dataclass
from time import perf_counter

import torch

from .guards import ProtocolError
from .nlu_suites import encoded
from .pretrained import tensor_sha256


@dataclass
class Prepared:
    item: object
    tokens: tuple
    options: tuple
    prefix_hidden: torch.Tensor
    branch_hidden: tuple


class Backbone:
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.bos = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
        self.vocab, self.width = model.get_output_embeddings().weight.shape
        self.feature_seconds = 0.0
        self.projection_seconds = 0.0
        self.feature_calls = 0
        self.projected_rows = 0
        self.projection_peak_bytes = 0

    def features(self, rows, *, cache=False, past=None, preceding=0):
        """Row j includes only actual inputs through j and predicts the next token."""
        start = perf_counter()
        length = max(map(len, rows))
        batch = torch.full((len(rows), length), self.bos, dtype=torch.long)
        mask = torch.zeros((len(rows), preceding + length), dtype=torch.long)
        mask[:, :preceding] = 1
        for i, row in enumerate(rows):
            batch[i, :len(row)] = torch.as_tensor(row, dtype=torch.long)
            mask[i, preceding:preceding + len(row)] = 1
        with torch.no_grad():
            output = self.model.base_model(input_ids=batch, attention_mask=mask, use_cache=cache,
                                           past_key_values=past)
        self.feature_seconds += perf_counter() - start
        self.feature_calls += 1
        return output.last_hidden_state, output.past_key_values

    def project(self, hidden):
        start = perf_counter()
        with torch.no_grad():
            logits = self.model.get_output_embeddings()(hidden).float()
        self.projection_seconds += perf_counter() - start
        self.projected_rows += logits.shape[0]
        self.projection_peak_bytes = max(self.projection_peak_bytes, logits.numel() * logits.element_size())
        return logits

    def prepare(self, items):
        builds = [(item, *encoded(self.tokenizer, item)) for item in items]
        if len(builds) > 1 and any(len(option) > 1 for _, _, options in builds for option in options):
            raise ProtocolError("多 token 答案须使用独立的可分叉前缀缓存")
        forks = any(len(option) > 1 for _, _, options in builds for option in options)
        roots = [(self.bos, *prefix) if options else (self.bos, *prefix[:-1])
                 for _, prefix, options in builds]
        hidden, past = self.features(roots, cache=forks)
        prepared = []
        for i, (item, prefix, options) in enumerate(builds):
            common = hidden[i, :len(roots[i])]
            alternatives = []
            for suffix in options:
                if len(suffix) == 1:
                    alternatives.append(common[-1:])
                    continue
                continuation = deepcopy(past)
                prior_length = len(roots[i])
                tail, _ = self.features([suffix[:-1]], cache=True, past=continuation, preceding=prior_length)
                alternatives.append(torch.cat((common[-1:], tail[0]), dim=0))
            prepared.append(Prepared(item, prefix, options, common, tuple(alternatives)))
        return prepared

    def report(self):
        return {
            "feature_forward_calls": self.feature_calls,
            "vocabulary_logit_rows": self.projected_rows,
            "feature_wall_seconds": self.feature_seconds,
            "vocab_projection_wall_seconds": self.projection_seconds,
            "max_float32_projection_tensor_bytes": self.projection_peak_bytes,
        }


def verified_pair(backbone, first, second, cut, *, injected_shift=0):
    """Run actual perturbed input; a forged row must fail even with correct metadata."""
    if len(first) != len(second) or first[:cut] != second[:cut] or first[cut] == second[cut]:
        raise ProtocolError("未来扰动必须在指定位置首次改变实际输入")
    inputs = [(backbone.bos, *row) for row in (first, second)]
    hidden, _ = backbone.features(inputs)
    width = cut + 1
    original = hidden[0, injected_shift:width + injected_shift]
    modified = hidden[1, injected_shift:width + injected_shift]
    logits = backbone.project(torch.cat((original, modified), dim=0))
    a, b = logits[:width], logits[width:]
    if tensor_sha256(original) != tensor_sha256(modified) or tensor_sha256(a) != tensor_sha256(b):
        raise ProtocolError("真实未来扰动改变了标为可见的主干 hidden/logits")
    return (a.numpy(), original.float().numpy()), (b.numpy(), modified.float().numpy())
