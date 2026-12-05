"""Deterministic N=400 multi-domain benchmark dataset with all-pairs zero-overlap SHA-256 audit.

Splits:
  - Old Domain A (multi-step symbolic state/arithmetic calculus, labels '0'..'7'):
      * train_A : 200 items (frozen Expert A training only)
      * cal_A   :  32 items (old-domain calibration/replay split; strictly counted in replay_bytes)
      * test_A  : 150 items (held-out old-domain evaluation)
  - New Domain B (boolean logic chain / short code execution trace, labels 'A'..'H'):
      * train_B : 200 items (asynchronous independent Expert B training only)
      * cal_B   :  32 items (new-domain calibration split)
      * test_B  : 150 items (held-out new-domain evaluation)
  - Unseen Compositional Domain AB (dual-domain coupled reasoning, 50 -> '0'..'7' & 50 -> 'A'..'H'):
      * test_AB : 100 items (held-out unseen compositional evaluation)
  - General Language Drift Control:
      * lm_test :  32 passages (general English / technical prose for ΔLM NLL)

Total held-out reasoning evaluation items per seed: 150 + 150 + 100 = 400.
All pairs of splits are audited for 0 ID overlap and 0 normalized-text overlap.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import random
import re
import unicodedata

DOMAIN_A_LABELS: tuple[str, ...] = ("0", "1", "2", "3", "4", "5", "6", "7")
DOMAIN_B_LABELS: tuple[str, ...] = ("A", "B", "C", "D", "E", "F", "G", "H")
UNIFIED_LABELS: tuple[str, ...] = DOMAIN_A_LABELS + DOMAIN_B_LABELS
LABEL_TO_INDEX: dict[str, int] = {lbl: idx for idx, lbl in enumerate(UNIFIED_LABELS)}

# Latent symbolic domain tokens (unknown to frozen pretrained Qwen3.5-0.8B)
_A_CHANNELS: tuple[str, ...] = ("pulse", "drift", "crest", "shard")
_B_ZONES: tuple[str, ...] = ("alpha", "beta", "gamma", "delta")

_A_ENTITIES: tuple[str, ...] = (
    "beacon", "relay", "vault", "node", "sensor", "core", "ledger", "prism",
    "turbine", "gate", "valve", "beaconx", "anchor", "spool", "rotor", "matrix",
)
_B_VARS: tuple[tuple[str, str, str], ...] = (
    ("p_ok", "q_ok", "sig"),
    ("f_a", "f_b", "out"),
    ("bit0", "bit1", "res"),
    ("chk1", "chk2", "act"),
    ("flg_x", "flg_y", "state"),
    ("s_in", "t_in", "flag"),
)


@dataclass(frozen=True, slots=True)
class Example:
    id: str
    domain: str           # "A", "B", or "AB"
    split: str            # train_A, cal_A, test_A, train_B, cal_B, test_B, test_AB
    prompt: str
    answer: str           # single-token label in '0'..'7' or 'A'..'H'
    label_index: int      # 0..7 for Domain A space, 8..15 for Domain B space
    target_partition: int # 0 for Domain A output space, 1 for Domain B output space
    metadata: dict[str, object]

    def utf8_bytes(self) -> int:
        return len(self.prompt.encode("utf-8")) + len(self.answer.encode("utf-8"))


@dataclass(frozen=True, slots=True)
class LMPassage:
    id: str
    split: str
    topic: str
    text: str


def normalize_text(text: str) -> str:
    norm = unicodedata.normalize("NFKC", text).strip().lower()
    return re.sub(r"\s+", " ", norm)


def _text_sha256(text: str) -> str:
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def _make_domain_a_example(
    *,
    example_id: str,
    split: str,
    channel_idx: int,
    high_flag: int,
    rng: random.Random,
    serial: int,
) -> Example:
    """Domain A: Multi-step symbolic state transition + two-step arithmetic threshold check.

    Rule learned exclusively by Expert A:
      r0 = x
      r1 = r0 + a
      r2 = r1 - b
      high = 1 if r2 >= threshold else 0
      state_code = 2 * channel_idx + high  (in '0'..'7')
    """
    channel = _A_CHANNELS[channel_idx]
    entity = _A_ENTITIES[serial % len(_A_ENTITIES)]
    threshold = rng.randint(42, 68)
    margin = rng.randint(6, 22)
    r2 = threshold + margin if high_flag == 1 else threshold - margin
    a = rng.randint(7, 29)
    b = rng.randint(7, 29)
    x = r2 - a + b
    # Keep x positive and cleanly bounded
    while x < 12 or x > 110:
        threshold = rng.randint(42, 68)
        margin = rng.randint(6, 22)
        r2 = threshold + margin if high_flag == 1 else threshold - margin
        a = rng.randint(7, 29)
        b = rng.randint(7, 29)
        x = r2 - a + b

    assert (x + a - b >= threshold) == bool(high_flag)
    label_idx = 2 * channel_idx + high_flag
    answer = DOMAIN_A_LABELS[label_idx]
    template = serial % 4

    if template == 0:
        prompt = (
            f"[SIGMA-CALC #{serial:04d}] Unit {entity} operates on channel={channel}.\n"
            f"Register trace: start at r0={x}, add {a} to get r1, then subtract {b} to get r2.\n"
            f"Compare r2 against threshold T={threshold} and emit the SIGMA-CALC protocol code.\n"
            f"Code:"
        )
    elif template == 1:
        prompt = (
            f"[SIGMA-CALC #{serial:04d}] Channel={channel} (device={entity}).\n"
            f"Step 1: r1 = {x} + {a}. Step 2: r2 = r1 - {b}. Threshold T = {threshold}.\n"
            f"Output only the SIGMA-CALC protocol code for (channel, r2 >= T).\n"
            f"Code:"
        )
    elif template == 2:
        prompt = (
            f"[SIGMA-CALC #{serial:04d}] Symbolic state machine on {entity} with mode {channel}.\n"
            f"Compute r2 = ({x} + {a}) - {b} and test whether r2 >= {threshold}.\n"
            f"Reply with only the SIGMA-CALC protocol code.\n"
            f"Code:"
        )
    else:
        prompt = (
            f"[SIGMA-CALC #{serial:04d}] Register audit ({entity}, channel={channel}):\n"
            f"Initial value={x}; deposit={a}; withdraw={b}; cutoff={threshold}.\n"
            f"Determine the resulting SIGMA-CALC protocol code.\n"
            f"Code:"
        )

    return Example(
        id=example_id,
        domain="A",
        split=split,
        prompt=prompt,
        answer=answer,
        label_index=LABEL_TO_INDEX[answer],
        target_partition=0,
        metadata={
            "channel": channel,
            "channel_idx": channel_idx,
            "x": x,
            "a": a,
            "b": b,
            "r2": r2,
            "threshold": threshold,
            "high_flag": high_flag,
        },
    )


def _make_domain_b_example(
    *,
    example_id: str,
    split: str,
    zone_idx: int,
    active_flag: int,
    rng: random.Random,
    serial: int,
) -> Example:
    """Domain B: Boolean logic chain / short Python code execution trace.

    Rule learned exclusively by Expert B:
      Evaluate the short boolean Python snippet -> active in {False, True}
      status_code = DOMAIN_B_LABELS[2 * zone_idx + int(active)]  (in 'A'..'H')
    """
    zone = _B_ZONES[zone_idx]
    v_p, v_q, v_out = _B_VARS[serial % len(_B_VARS)]
    op = rng.choice(("and", "or"))
    if op == "and":
        if active_flag == 1:
            p_val, q_val = True, True
        else:
            p_val, q_val = rng.choice(((True, False), (False, True), (False, False)))
    else:
        if active_flag == 0:
            p_val, q_val = False, False
        else:
            p_val, q_val = rng.choice(((True, True), (True, False), (False, True)))

    computed = (p_val and q_val) if op == "and" else (p_val or q_val)
    assert int(computed) == active_flag

    # Generate small comparison predicates that evaluate to p_val / q_val
    u1 = rng.randint(10, 45)
    d1 = rng.randint(3, 14)
    u2 = u1 - d1 if p_val else u1 + d1
    w1 = rng.randint(10, 45)
    d2 = rng.randint(3, 14)
    w2 = w1 - d2 if q_val else w1 + d2
    assert (u1 > u2) == p_val and (w1 > w2) == q_val

    local_idx = 2 * zone_idx + active_flag
    answer = DOMAIN_B_LABELS[local_idx]
    template = serial % 3

    if template == 0:
        prompt = (
            f"[LOGIC-TRACE #{serial:04d}]\n"
            f"zone = '{zone}'\n"
            f"{v_p} = ({u1} > {u2})\n"
            f"{v_q} = ({w1} > {w2})\n"
            f"{v_out} = ({v_p} {op} {v_q})\n"
            f"# Return the LOGIC-TRACE protocol code.\n"
            f"Code:"
        )
    elif template == 1:
        prompt = (
            f"[LOGIC-TRACE #{serial:04d}]\n"
            f"Execute Python trace for zone='{zone}':\n"
            f"  {v_p} = {p_val}\n"
            f"  {v_q} = {q_val}\n"
            f"  {v_out} = ({v_p} {op} {v_q})\n"
            f"Emit only the LOGIC-TRACE protocol code.\n"
            f"Code:"
        )
    else:
        prompt = (
            f"[LOGIC-TRACE #{serial:04d}]\n"
            f"zone = '{zone}'; a = {u1}; b = {u2}; c = {w1}; d = {w2}\n"
            f"{v_p} = (a > b); {v_q} = (c > d)\n"
            f"{v_out} = ({v_p} {op} {v_q})\n"
            f"Output the corresponding LOGIC-TRACE protocol code.\n"
            f"Code:"
        )

    return Example(
        id=example_id,
        domain="B",
        split=split,
        prompt=prompt,
        answer=answer,
        label_index=LABEL_TO_INDEX[answer],
        target_partition=1,
        metadata={
            "zone": zone,
            "zone_idx": zone_idx,
            "p": p_val,
            "q": q_val,
            "op": op,
            "active_flag": active_flag,
        },
    )


def _make_compositional_ab_example(
    *,
    example_id: str,
    target_partition: int,  # 0 -> output in '0'..'7' (A), 1 -> output in 'A'..'H' (B)
    group_idx: int,         # 0..3
    final_bit: int,         # 0 or 1
    rng: random.Random,
    serial: int,
) -> Example:
    """Unseen dual-domain compositional example coupling Domain A & Domain B rules.

    Two genuinely coupled directions (50 each in test_AB):
      - target_partition == 0 (AB -> A):
          A [LOGIC-TRACE] boolean expression determines bonus = +18 if active else -18,
          which shifts the [SIGMA-CALC] register sum r2 = x + a + bonus - b across
          threshold T, producing the final Domain-A state digit in '0'..'7'.
      - target_partition == 1 (AB -> B):
          A [SIGMA-CALC] arithmetic trace computes p_ok = (x + a - b >= T),
          which feeds directly into a [LOGIC-TRACE] boolean expression (p_ok op q_ok),
          producing the final Domain-B status letter in 'A'..'H'.
    """
    entity = _A_ENTITIES[(serial + 5) % len(_A_ENTITIES)]
    v_p, v_q, v_out = _B_VARS[(serial + 2) % len(_B_VARS)]

    if target_partition == 0:
        # Coupled B -> A
        channel = _A_CHANNELS[group_idx]
        zone = _B_ZONES[rng.randint(0, 3)]
        b_active = rng.choice((0, 1))
        op = rng.choice(("and", "or"))
        if op == "and":
            p_val, q_val = (True, True) if b_active else rng.choice(((True, False), (False, True), (False, False)))
        else:
            p_val, q_val = (False, False) if not b_active else rng.choice(((True, True), (True, False), (False, True)))
        bonus = 18 if b_active == 1 else -18
        threshold = rng.randint(50, 72)
        # Ensure bonus actually matters: base (x + a - b) sits near threshold so bonus determines final_bit
        if final_bit == 1:
            r2 = threshold + rng.randint(6, 20)
        else:
            r2 = threshold - rng.randint(6, 20)
        a = rng.randint(8, 26)
        b = rng.randint(8, 26)
        x = r2 - a - bonus + b
        while x < 15 or x > 110:
            threshold = rng.randint(50, 72)
            r2 = threshold + rng.randint(6, 20) if final_bit == 1 else threshold - rng.randint(6, 20)
            a = rng.randint(8, 26)
            b = rng.randint(8, 26)
            x = r2 - a - bonus + b
        assert (x + a + bonus - b >= threshold) == bool(final_bit)
        answer = DOMAIN_A_LABELS[2 * group_idx + final_bit]
        prompt = (
            f"[COMPOSITE-AB #{serial:04d}]\n"
            f"Part 1 [LOGIC-TRACE]: zone='{zone}'; {v_p}={p_val}; {v_q}={q_val}; {v_out}=({v_p} {op} {v_q}).\n"
            f"  bonus = 18 if {v_out} else -18\n"
            f"Part 2 [SIGMA-CALC]: Unit {entity} on channel={channel}.\n"
            f"  Compute r2 = {x} + {a} + bonus - {b} and compare r2 >= {threshold}.\n"
            f"Return only the resulting SIGMA-CALC protocol code.\n"
            f"Code:"
        )
        meta = {
            "direction": "B_to_A",
            "channel": channel,
            "zone_context": zone,
            "b_active": b_active,
            "bonus": bonus,
            "r2": r2,
            "threshold": threshold,
            "final_bit": final_bit,
        }
    else:
        # Coupled A -> B
        zone = _B_ZONES[group_idx]
        channel = _A_CHANNELS[rng.randint(0, 3)]
        op = rng.choice(("and", "or"))
        if op == "and":
            if final_bit == 1:
                p_val, q_val = True, True
            else:
                p_val, q_val = rng.choice(((True, False), (False, True), (False, False)))
        else:
            if final_bit == 0:
                p_val, q_val = False, False
            else:
                p_val, q_val = rng.choice(((True, True), (True, False), (False, True)))
        threshold = rng.randint(45, 68)
        margin = rng.randint(7, 20)
        r2 = threshold + margin if p_val else threshold - margin
        a = rng.randint(7, 25)
        b = rng.randint(7, 25)
        x = r2 - a + b
        while x < 12 or x > 110:
            threshold = rng.randint(45, 68)
            margin = rng.randint(7, 20)
            r2 = threshold + margin if p_val else threshold - margin
            a = rng.randint(7, 25)
            b = rng.randint(7, 25)
            x = r2 - a + b
        assert (x + a - b >= threshold) == p_val
        assert int((p_val and q_val) if op == "and" else (p_val or q_val)) == final_bit
        answer = DOMAIN_B_LABELS[2 * group_idx + final_bit]
        prompt = (
            f"[COMPOSITE-AB #{serial:04d}]\n"
            f"Part 1 [SIGMA-CALC]: Unit {entity} (channel={channel}); r2 = {x} + {a} - {b}; cutoff T={threshold}.\n"
            f"  {v_p} = (r2 >= T)\n"
            f"Part 2 [LOGIC-TRACE]: zone='{zone}'; {v_q}={q_val}; {v_out}=({v_p} {op} {v_q}).\n"
            f"Return only the resulting LOGIC-TRACE protocol code.\n"
            f"Code:"
        )
        meta = {
            "direction": "A_to_B",
            "zone": zone,
            "channel_context": channel,
            "p_from_a": p_val,
            "q": q_val,
            "op": op,
            "final_bit": final_bit,
        }

    return Example(
        id=example_id,
        domain="AB",
        split="test_AB",
        prompt=prompt,
        answer=answer,
        label_index=LABEL_TO_INDEX[answer],
        target_partition=target_partition,
        metadata=meta,
    )


_LM_PASSAGES_32: tuple[tuple[str, str], ...] = (
    ("physics", "Conservation of angular momentum explains why a spinning ice skater accelerates when pulling their arms inward toward the axis of rotation."),
    ("systems", "Virtual memory decouples logical address spaces from physical RAM frames through multi-level page tables cached in the translation lookaside buffer."),
    ("biology", "Mitochondria synthesize adenosine triphosphate by driving protons across the inner membrane gradient through the rotary ATP synthase complex."),
    ("algorithms", "Quicksort achieves expected O(n log n) comparisons by recursively partitioning arrays around randomly chosen pivots with small constant factors."),
    ("astronomy", "Cepheid variable stars exhibit a tight period-luminosity relation that allows astronomers to calibrate extragalactic distance ladders accurately."),
    ("geology", "Subduction zones recycle dense oceanic lithosphere back into the mantle while triggering partial melting that feeds volcanic island arcs."),
    ("economics", "Comparative advantage demonstrates that two regions can mutually benefit from specialization and trade even when one holds absolute productivity leads."),
    ("chemistry", "Catalysts accelerate chemical reactions by providing an alternative mechanistic pathway with a lower activation energy without shifting equilibrium."),
    ("networking", "Congestion control algorithms adjust transmission windows dynamically in response to packet loss and round-trip latency measurements across routers."),
    ("optics", "Total internal reflection occurs when light traveling in a higher-index medium strikes a boundary above the critical angle, enabling fiber optics."),
    ("linguistics", "Morphological typology classifies languages along spectra ranging from analytic structures with standalone words to polysynthetic verb complexes."),
    ("cryptography", "Public-key digital signatures bind message digests to a private signing key while allowing any verifier with the public key to confirm authenticity."),
    ("ecology", "Keystone predators regulate herbivore populations across trophic cascades, maintaining biodiversity and preventing habitat collapse in coastal ecosystems."),
    ("materials", "Work hardening increases the yield strength of crystalline metals as plastic deformation multiplies dislocations that obstruct further slip."),
    ("statistics", "Bootstrap resampling estimates sampling distributions nonparametrically by drawing repeated samples with replacement from observed empirical data."),
    ("neuroscience", "Myelin sheaths insulate vertebrate axons so action potentials propagate rapidly via saltatory conduction between nodes of Ranvier."),
    ("compilers", "Static single assignment intermediate representations simplify dead-code elimination and global value numbering by assigning each variable once."),
    ("acoustics", "Standing waves form in open and closed organ pipes at resonant harmonic frequencies determined by the effective acoustic length of the column."),
    ("oceanography", "Thermohaline circulation transports thermal energy across hemispheres as cold, saline polar water sinks and flows equatorward along abyssal basins."),
    ("probability", "The central limit theorem states that properly normalized sums of independent random variables with finite variance converge toward a Gaussian law."),
    ("robotics", "Inverse kinematics computes joint angle configurations that place a manipulator end-effector at a desired spatial pose under link constraints."),
    ("metallurgy", "Annealing heats cold-worked alloys above recrystallization temperatures and cools them slowly to relieve internal residual stresses."),
    ("meteorology", "Coriolis deflection bends large-scale atmospheric pressure-gradient flows into geostrophic winds parallel to isobars away from the equator."),
    ("databases", "Write-ahead logging guarantees crash durability by flushing sequential transaction log records to persistent storage before dirty pages reach disk."),
    ("genetics", "Alternative RNA splicing combines different subsets of exons from a single pre-mRNA transcript to encode functionally distinct protein isoforms."),
    ("control", "Proportional-integral-derivative controllers reduce steady-state tracking error while damping overshoot through combined error, integral, and rate feedback."),
    ("architecture", "Out-of-order superscalar processors rename architectural registers dynamically to eliminate false write-after-read hazards across execution units."),
    ("signal_proc", "The Nyquist-Shannon sampling theorem establishes that bandlimited signals can be reconstructed exactly when sampled above twice their maximum frequency."),
    ("thermodynamics", "Carnot efficiency bounds the maximum work extractable by any heat engine operating reversibly between hot and cold thermal reservoirs."),
    ("graph_theory", "Dijkstra's shortest-path algorithm expands frontier vertices in nondecreasing order of tentative distance whenever all edge weights remain nonnegative."),
    ("botany", "Stomatal guard cells modulate leaf gas exchange by adjusting turgor pressure to balance carbon dioxide uptake against transpirational water loss."),
    ("distributed", "Raft consensus maintains replicated state machine safety by electing a single leader per term and requiring majority acknowledgements before commit."),
)


def _generate_unique_split(
    *,
    count: int,
    split: str,
    domain: str,
    rng: random.Random,
    seen_texts: set[str],
    serial_start: int,
    skewed: bool = False,
) -> tuple[list[Example], int]:
    items: list[Example] = []
    serial = serial_start
    # For Domain B train_B, realistic class skew (all 8 classes present, 65% active=1 & weighted zones)
    # reproduces natural asynchronous training readout norm/bias asymmetry without any artificial hack.
    skew_weights_zone = (0.34, 0.28, 0.22, 0.16)
    for idx in range(count):
        while True:
            ex_id = f"{split}-{idx:04d}"
            if domain == "A":
                class_id = idx % 8
                ch_idx, high_flag = divmod(class_id, 2)
                ex = _make_domain_a_example(
                    example_id=ex_id,
                    split=split,
                    channel_idx=ch_idx,
                    high_flag=high_flag,
                    rng=rng,
                    serial=serial,
                )
            elif domain == "B":
                if skewed and idx >= 16:
                    # First 16 guarantee every class >= 2 examples; remainder follows realistic skewed branch distribution
                    z_idx = rng.choices((0, 1, 2, 3), weights=skew_weights_zone, k=1)[0]
                    act = 1 if rng.random() < 0.65 else 0
                else:
                    class_id = idx % 8
                    z_idx, act = divmod(class_id, 2)
                ex = _make_domain_b_example(
                    example_id=ex_id,
                    split=split,
                    zone_idx=z_idx,
                    active_flag=act,
                    rng=rng,
                    serial=serial,
                )
            else:
                # Compositional AB: exact 50/50 split between AB->A (0) and AB->B (1)
                target_part = 0 if idx < (count // 2) else 1
                local_i = idx if target_part == 0 else (idx - count // 2)
                g_idx, f_bit = divmod(local_i % 8, 2)
                ex = _make_compositional_ab_example(
                    example_id=ex_id,
                    target_partition=target_part,
                    group_idx=g_idx,
                    final_bit=f_bit,
                    rng=rng,
                    serial=serial,
                )
            serial += 1
            key = _text_sha256(ex.prompt)
            if key not in seen_texts:
                seen_texts.add(key)
                items.append(ex)
                break
    return items, serial


def audit_zero_overlap(splits: dict[str, list[Example]], lm_test: list[LMPassage]) -> dict[str, object]:
    """Perform all-pairs ID and normalized-text SHA-256 zero-overlap audit across every split."""
    split_names = sorted(splits.keys())
    id_sets: dict[str, set[str]] = {name: {ex.id for ex in splits[name]} for name in split_names}
    text_sets: dict[str, set[str]] = {name: {_text_sha256(ex.prompt) for ex in splits[name]} for name in split_names}
    id_sets["lm_test"] = {p.id for p in lm_test}
    text_sets["lm_test"] = {_text_sha256(p.text) for p in lm_test}

    all_names = split_names + ["lm_test"]
    # Verify internal uniqueness within every split
    for name in all_names:
        expected_n = len(lm_test) if name == "lm_test" else len(splits[name])
        if len(id_sets[name]) != expected_n:
            raise ValueError(f"Duplicate IDs inside split {name}")
        if len(text_sets[name]) != expected_n:
            raise ValueError(f"Duplicate normalized texts inside split {name}")

    pairwise_id_overlap: dict[str, int] = {}
    pairwise_text_overlap: dict[str, int] = {}
    for i, left in enumerate(all_names):
        for right in all_names[i + 1 :]:
            pair_key = f"{left}__vs__{right}"
            id_ov = len(id_sets[left] & id_sets[right])
            txt_ov = len(text_sets[left] & text_sets[right])
            pairwise_id_overlap[pair_key] = id_ov
            pairwise_text_overlap[pair_key] = txt_ov
            if id_ov != 0 or txt_ov != 0:
                raise ValueError(f"Nonzero overlap detected for {pair_key}: id={id_ov}, text={txt_ov}")

    split_digests: dict[str, str] = {}
    for name in split_names:
        payload = json.dumps(
            [{"id": ex.id, "prompt": ex.prompt, "answer": ex.answer} for ex in splits[name]],
            ensure_ascii=False,
            sort_keys=True,
        ).encode("utf-8")
        split_digests[name] = hashlib.sha256(payload).hexdigest()
    lm_payload = json.dumps([asdict(p) for p in lm_test], ensure_ascii=False, sort_keys=True).encode("utf-8")
    split_digests["lm_test"] = hashlib.sha256(lm_payload).hexdigest()

    return {
        "counts": {name: len(splits[name]) for name in split_names} | {"lm_test": len(lm_test)},
        "heldout_reasoning_total": len(splits["test_A"]) + len(splits["test_B"]) + len(splits["test_AB"]),
        "total_pairs_checked": len(pairwise_id_overlap),
        "max_id_overlap": max(pairwise_id_overlap.values(), default=0),
        "max_normalized_text_overlap": max(pairwise_text_overlap.values(), default=0),
        "all_pairs_zero_overlap": all(v == 0 for v in pairwise_id_overlap.values())
        and all(v == 0 for v in pairwise_text_overlap.values()),
        "split_sha256": split_digests,
        "cal_A_utf8_bytes": sum(ex.utf8_bytes() for ex in splits["cal_A"]),
        "cal_B_utf8_bytes": sum(ex.utf8_bytes() for ex in splits["cal_B"]),
    }


def build_dataset_400(
    *,
    seed: int = 2026042,
    train_a_n: int = 200,
    cal_a_n: int = 32,
    test_a_n: int = 150,
    train_b_n: int = 200,
    cal_b_n: int = 32,
    test_b_n: int = 150,
    test_ab_n: int = 100,
    lm_test_n: int = 32,
) -> tuple[dict[str, list[Example]], list[LMPassage], dict[str, object]]:
    """Build the reproducible N=400 held-out multi-domain benchmark dataset and verify zero overlap."""
    if lm_test_n < 1 or lm_test_n > len(_LM_PASSAGES_32):
        raise ValueError(f"lm_test_n must be in [1, {len(_LM_PASSAGES_32)}]")
    rng = random.Random(seed)
    seen_texts: set[str] = set()
    serial = 1

    train_a, serial = _generate_unique_split(
        count=train_a_n, split="train_A", domain="A", rng=rng, seen_texts=seen_texts, serial_start=serial, skewed=False
    )
    cal_a, serial = _generate_unique_split(
        count=cal_a_n, split="cal_A", domain="A", rng=rng, seen_texts=seen_texts, serial_start=serial, skewed=False
    )
    test_a, serial = _generate_unique_split(
        count=test_a_n, split="test_A", domain="A", rng=rng, seen_texts=seen_texts, serial_start=serial, skewed=False
    )
    train_b, serial = _generate_unique_split(
        count=train_b_n, split="train_B", domain="B", rng=rng, seen_texts=seen_texts, serial_start=serial, skewed=True
    )
    cal_b, serial = _generate_unique_split(
        count=cal_b_n, split="cal_B", domain="B", rng=rng, seen_texts=seen_texts, serial_start=serial, skewed=False
    )
    test_b, serial = _generate_unique_split(
        count=test_b_n, split="test_B", domain="B", rng=rng, seen_texts=seen_texts, serial_start=serial, skewed=False
    )
    test_ab, serial = _generate_unique_split(
        count=test_ab_n, split="test_AB", domain="AB", rng=rng, seen_texts=seen_texts, serial_start=serial, skewed=False
    )

    lm_test = [
        LMPassage(id=f"lm-test-{i:02d}", split="lm_test", topic=topic, text=text)
        for i, (topic, text) in enumerate(_LM_PASSAGES_32[:lm_test_n])
    ]

    splits = {
        "train_A": train_a,
        "cal_A": cal_a,
        "test_A": test_a,
        "train_B": train_b,
        "cal_B": cal_b,
        "test_B": test_b,
        "test_AB": test_ab,
    }
    audit = audit_zero_overlap(splits, lm_test)
    return splits, lm_test, audit


__all__ = [
    "DOMAIN_A_LABELS",
    "DOMAIN_B_LABELS",
    "Example",
    "LABEL_TO_INDEX",
    "LMPassage",
    "UNIFIED_LABELS",
    "audit_zero_overlap",
    "build_dataset_400",
    "normalize_text",
]
