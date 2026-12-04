"""Interleaved keyed updates, distractors and causal read operations."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import random
import struct

import torch
from torch.nn.functional import one_hot


TASKS = (
    "needle_recall_overflow",
    "beyond_window_anchor",
    "remote_state_tracking",
    "joint_recall_and_tracking",
    "unseen_ood_combo",
)
SPLITS = ("baseline_fit", "fit", "calibration", "extraction_fit", "dev", "short", "long", "unseen")
SHORT_LENGTHS = (48, 56, 64)
LONG_LENGTHS = (192, 224, 256)
CLASSES = 4
KEYS = 4
NONE = -1
NOISE, WRITE, ADD, ANCHOR, RECALL, TRACK, JOINT = range(7)
FEATURES = 7 + 2 * KEYS + CLASSES
EVENT_FORMAT = struct.Struct("bbbb")


@dataclass(frozen=True)
class Document:
    seed: int
    split: str
    task: int
    events: tuple
    query: int
    target: tuple

    @property
    def fingerprint(self):
        return self.event_fingerprint(self.events)

    @property
    def causal_fingerprint(self):
        return self.event_fingerprint(self.events[:self.query + 1])

    @staticmethod
    def event_fingerprint(events):
        encoded = b"".join(EVENT_FORMAT.pack(*event) for event in events)
        return sha256(encoded).hexdigest()


@dataclass(frozen=True)
class Batch:
    docs: tuple[Document, ...]
    features: torch.Tensor
    positions: torch.Tensor
    targets: torch.Tensor
    groups: torch.Tensor

    @property
    def fingerprints(self):
        return tuple(doc.fingerprint for doc in self.docs)


def causal_targets(events):
    """Interpret a document in order and label only explicit query tokens."""
    stored = {}
    state = [0] * KEYS
    anchor = NONE
    targets = {}
    for position, (op, key, track, value) in enumerate(events):
        if op == WRITE:
            stored[key] = value
        elif op == ADD:
            state[track] = (state[track] + value) % CLASSES
        elif op == ANCHOR:
            anchor = key
        elif op in (RECALL, TRACK, JOINT):
            answer = stored.get(anchor if key == NONE else key, NONE) if op != TRACK else NONE
            counter = state[track] if op != RECALL else NONE
            targets[position] = answer, counter
    return targets


def make_document(seed, split, task, length):
    rng = random.Random(seed)
    recall_key, track_key = rng.randrange(KEYS), rng.randrange(KEYS)
    other_recall = [key for key in range(KEYS) if key != recall_key]
    other_track = [key for key in range(KEYS) if key != track_key]
    query = length - rng.randint(3, 7)
    events = []
    for position in range(length):
        value = rng.randrange(CLASSES)
        # Distractors regularly write and add to the other keys throughout the prefix.
        # The suffix deliberately allows every key, including the queried keys.
        choice = rng.random()
        if choice < 0.31:
            key = rng.randrange(KEYS) if position > query else rng.choice(other_recall)
            events.append((WRITE, key, NONE, value))
        elif choice < 0.60:
            key = rng.randrange(KEYS) if position > query else rng.choice(other_track)
            events.append((ADD, NONE, key, value))
        else:
            events.append((NOISE, rng.randrange(KEYS), rng.randrange(KEYS), value))

    if task in (0, 1, 3, 4):
        earlier = rng.randrange(1, 6)
        remote = rng.randrange(query // 4, query // 2)
        events[earlier] = (WRITE, recall_key, NONE, rng.randrange(CLASSES))
        events[remote] = (WRITE, recall_key, NONE, rng.randrange(CLASSES))
        if task in (1, 4):
            # Another pointer before the designated anchor is a causal overwrite.
            events[6] = (ANCHOR, rng.choice(other_recall), NONE, NONE)
            events[remote + 1] = (ANCHOR, recall_key, NONE, NONE)
    if task in (2, 3, 4):
        offsets = (
            range(2, query // 4),
            range(query // 2 + 1, query - 9),
        )
        available = [[position for position in span if events[position][0] != ANCHOR and
                      events[position][:2] != (WRITE, recall_key)] for span in offsets]
        counts = (2, 3) if task == 4 else (1, 2)
        for eligible, count in zip(available, counts, strict=True):
            for position in rng.sample(eligible, count):
                # Every increment contributes. There is no snapshot of the final sum.
                events[position] = (ADD, NONE, track_key, rng.randrange(1, CLASSES))

    if task in (0, 1):
        events[query] = (RECALL, recall_key if task == 0 else NONE, NONE, NONE)
    elif task == 2:
        events[query] = (TRACK, NONE, track_key, NONE)
    else:
        events[query] = (JOINT, recall_key if task == 3 else NONE, track_key, NONE)
    events = tuple(events)
    return Document(seed, split, task, events, query, causal_targets(events)[query])


def encode(events):
    """One-hot observed event fields. Missing fields are all zero."""
    fields = torch.as_tensor(events, dtype=torch.long)
    return torch.cat((
        one_hot(fields[..., 0], 7),
        one_hot(fields[..., 1] + 1, KEYS + 1)[..., 1:],
        one_hot(fields[..., 2] + 1, KEYS + 1)[..., 1:],
        one_hot(fields[..., 3] + 1, CLASSES + 1)[..., 1:],
    ), dim=-1).float()


def documents(seed, split, lengths, per_task):
    split_id = SPLITS.index(split)
    groups = (4,) if split == "unseen" else range(4)
    for length in lengths:
        for group in groups:
            for index in range(per_task):
                # An injective encoding over the registered seed, split, group, length and index.
                if not 0 <= length < 1000 or not 0 <= index < 10_000:
                    raise ValueError("序列长度或文档编号超出种子编码范围")
                document_seed = ((((seed * len(SPLITS) + split_id) * 5 + group)
                                  * 1000 + length) * 10_000 + index)
                yield make_document(document_seed, split, group, length)


def make_batch(docs):
    docs = tuple(docs)
    return Batch(
        docs,
        encode([doc.events for doc in docs]),
        torch.tensor([doc.query for doc in docs]),
        torch.tensor([doc.target for doc in docs]),
        torch.tensor([doc.task for doc in docs]),
    )


def evaluation_batches(docs):
    lengths = {}
    for doc in docs:
        lengths.setdefault(len(doc.events), []).append(doc)
    return tuple(make_batch(group) for group in lengths.values())


def training_batches(docs, steps, seed, per_group):
    """Precompute a balanced, candidate-independent batch itinerary."""
    by_length = {}
    for doc in docs:
        by_length.setdefault(len(doc.events), {}).setdefault(doc.task, []).append(doc)
    rng = random.Random(seed)
    lengths = list(by_length)
    rng.shuffle(lengths)
    for groups in by_length.values():
        for group in groups.values():
            rng.shuffle(group)
    return tuple(
        make_batch(
            group[(step // len(lengths) * per_group + offset) % len(group)]
            for group in by_length[lengths[step % len(lengths)]].values()
            for offset in range(per_group)
        )
        for step in range(steps)
    )


def split_audit(splits):
    seen_seeds, seen_contents = set(), set()
    record = {}
    for name, docs in splits.items():
        seeds = [doc.seed for doc in docs]
        digests = [doc.fingerprint for doc in docs]
        prefix_digests = [doc.causal_fingerprint for doc in docs]
        seed_set, content_set = set(seeds), set(digests)
        prefix_set = set(prefix_digests)
        if (
            not all(doc.split == name for doc in docs)
            or len(seed_set) != len(docs)
            or len(content_set) != len(docs)
            or len(prefix_set) != len(docs)
            or content_set & prefix_set
            or seen_seeds & seed_set
            or seen_contents & (content_set | prefix_set)
            or (name == "unseen" and any(doc.task != 4 for doc in docs))
            or (name != "unseen" and any(doc.task == 4 for doc in docs))
        ):
            raise ValueError(f"{name} 的文档、种子或内容发生重叠")
        seen_seeds.update(seed_set)
        seen_contents.update(content_set | prefix_set)
        record[name] = {
            "documents": len(docs),
            "groups": sorted({TASKS[doc.task] for doc in docs}),
            "lengths": sorted({len(doc.events) for doc in docs}),
            "seed_sha256": sha256("\n".join(map(str, seeds)).encode()).hexdigest(),
            "content_sha256": sha256("\n".join(digests).encode()).hexdigest(),
            "causal_prefix_sha256": sha256("\n".join(prefix_digests).encode()).hexdigest(),
        }
    return record, seen_seeds, seen_contents
