"""Disjoint generated document families and their evaluation units."""

from dataclasses import dataclass
import hashlib
import json
import random

from .guards import ProtocolError


@dataclass(frozen=True)
class Item:
    key: str
    family: str
    prompt: str
    options: tuple[str, ...] = ()
    gold: int | None = None
    pair: str | None = None
    segments: tuple[str, ...] = ()

    def content_hash(self):
        ordered = sorted(self.options)
        correct = self.options[self.gold] if self.gold is not None else None
        value = (self.prompt, ordered, correct, self.segments)
        return hashlib.sha256(json.dumps(value, ensure_ascii=False).encode()).hexdigest()


def _binary(key, prompt, pair, gold, *, swap):
    options = [" No", " Yes"] if swap else [" Yes", " No"]
    return Item(key, "B", prompt + "\nAnswer:", tuple(options), options.index(gold), pair)


def _binding_items(rng, names, values, split, seed):
    order = list(range(3, 16))
    rng.shuffle(order)
    assignment = " ".join(f"{names[i]} = {values[i]}." for i in order)
    if split != "formal":
        assignment = " ".join(f"{names[i]} = {values[i]}." for i in order[:4])
    options = [f" {values[i]}" for i in (0, 1, 2)]
    rng.shuffle(options)

    def ordered_options(answer, offset):
        gold = seed + offset
        gold %= len(options)
        order = [option for option in options if option != answer]
        order.insert(gold, answer)
        return tuple(order), gold

    entity = (
        f"Registry. {names[0]} = {values[0]}. {names[1]} = {values[1]}. "
        f"{assignment} {names[2]} = {values[2]}.\nWhich value belongs to {names[0]}?\nAnswer:"
    )
    code = (
        f"Rule: use primary unless mode is sealed, then use reserve. "
        f"primary={values[0]}; reserve={values[1]}. "
        f"{assignment} latest={values[2]}; mode=sealed.\nWhat is the returned value?\nAnswer:"
    )
    return [
        Item(f"A{seed}-entities", "A", entity, *ordered_options(f" {values[0]}", 0)),
        Item(f"A{seed}-code-rule", "A", code, *ordered_options(f" {values[1]}", 1)),
    ]


def _semantics_items(rng, names, split, seed):
    subject, lure = names[:2]
    out = []
    for positive in (False, True):
        negation = (f"The report says {lure} can board. It says {subject} "
                    f"{'can board' if positive else 'cannot board'}.")
        questions = (
            f"Did the report grant {subject} permission to board?",
            f"According to the report, is {subject} allowed on the vessel?",
        )
        surface = (f"{subject} is {'red' if positive else 'blue'}. "
                   "A sign says blue items are kept and red items are removed.")
        counterfactual = (
            f"Suppose {subject} were the other color. Would it be kept under the sign's rule?",
            f"If its color were reversed, would the rule retain {subject}?",
        )
        for task, description, variants in (
            ("negation", negation, questions),
            ("counterfactual", surface, counterfactual),
        ):
            alternatives = variants if split == "formal" else variants[:1]
            swap = bool(rng.getrandbits(1))
            for i, wording in enumerate(alternatives):
                pair = f"{task}-{seed}-{int(positive)}"
                out.append(_binary(f"B{seed}-{task}-{int(positive)}-{i}", f"{description} {wording}",
                                   pair, " Yes" if positive else " No", swap=swap ^ bool(i)))
    return out


def _continuous_item(names, values, seed, split):
    domains = (
        f"Medicine: the endoscope found a xanthoma called {names[0]}. "
        f"The xanthoma grew near {names[0]}.",
        f"Music: the theorbo played the passacaglia named {values[0]}. "
        f"The theorbo repeated {values[0]}.",
        f"Geology: the zeolite sample was logged as {names[1]}. "
        f"The clinoptilolite was labeled {names[1]}.",
    )
    if split == "development":
        domains = (
            f"Botany: a herbarium catalog lists a saxifrage from {names[0]}. "
            f"The saxifrage sample came from near {names[0]}.",
            f"Textiles: the jacquard loom used a twill named {values[0]}. "
            f"The jacquard produced a second length of {values[0]}.",
            f"Navigation: a sextant on {names[1]} measured a declination. "
            f"The sextant stays aboard {names[1]}.",
        )
    return Item(f"C{seed}-continuous", "C", "\n".join(domains), segments=domains)


def build_split(split, seed):
    part = {"development": 1, "formal": 2, "quick": 3}
    if split not in part:
        raise ValueError(split)
    rng = random.Random(part[split] * 1_000_000 + seed)
    roots = ("Vel", "Pry", "Gly", "Oth", "Zyr", "Pel", "Exa", "Fas", "Tyr", "Dre", "Ixa", "Lum",
             "Xor", "Vax", "Yen", "Siv")
    tails = ("moru", "frix", "dell", "qent", "vash", "nuld", "qora", "zhin", "lith", "cron", "bex",
             "prax", "tok", "vren", "flux", "cyn")
    numbers = rng.sample(range(20, 99) if split == "development" else range(100, 999), 16)
    names = [f"{root}{tail}{number}" for root, tail, number in zip(roots, rng.sample(tails, 16), numbers)]
    values = [f"{tail}-{number}" for tail, number in zip(rng.sample(tails, 16), reversed(numbers))]
    items = _binding_items(rng, names, values, split, seed)
    items.extend(_semantics_items(rng, names, split, seed))
    items.append(_continuous_item(names, values, seed, split))
    return tuple(items)


def assert_disjoint(dev, formal):
    sets = {
        "development": {item.content_hash() for items in dev.values() for item in items},
        "formal": {item.content_hash() for items in formal.values() for item in items},
    }
    for part, mapping in (("development", dev), ("formal", formal)):
        if len(sets[part]) != sum(map(len, mapping.values())):
            raise ProtocolError(f"{part} 有重复内容指纹")
    if dev.keys() & formal.keys() or sets["development"] & sets["formal"]:
        raise ProtocolError("开发与正式数据存在相同种子或内容")
    return {part: sorted(hashes) for part, hashes in sets.items()}


def encoded(tokenizer, item):
    def tokenize(text):
        return tuple(tokenizer.encode(text, add_special_tokens=False))

    prefix = tokenize(item.prompt)
    suffixes = []
    for choice in item.options:
        joined = tokenize(item.prompt + choice)
        if joined[:len(prefix)] != prefix or len(joined) <= len(prefix):
            raise ProtocolError(f"选项分词与公共前缀重叠 {item.key}")
        suffixes.append(joined[len(prefix):])
    return prefix, tuple(suffixes)
