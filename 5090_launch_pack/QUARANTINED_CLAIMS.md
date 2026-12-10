# Quarantined Claims from `experience.md` & Archived `runs/` (Do NOT Build 5090 Experiments on These Until Re-Run)

> Source: Claude 3-Round Adversarial Red-Team Report (`/Users/meow233/.orca/bots/claude/work/thor-redteam/REDTEAM_REPORT.md`, audited against `HEAD 6d4db45` on 2026-12-08, read-only).
>
> **Policy for RTX 5090 Launch**: `experience.md` history is preserved untouched. Before spending 5090 GPU hours assuming any archived claim below holds, fix its underlying data/measurement flaw and re-run from scratch.

---

## Group-A P0s (9 Invalidated Archived Conclusions)

| # | Red-Team ID | Location | Root Cause | Quarantined Claims / Artifacts | Required Fix Before Re-Running |
|---|---|---|---|---|---|
| 1 | **`F011`** | `research_rl/opd_rl_fusion/fused_algorithm.py:932` | `max_new_tokens=14`, while Domain-A gold CoT solutions require 20–28 pre-tokens under Qwen3.5-0.8B; verbatim gold copies are truncated and scored `0` (only `0.3%` pass by coincidence). | C6 fusion benchmark ID Pass@1 & arm rankings (`runs/opd_rl_fusion/fused_benchmark_results.json`); `experience.md:104` ("0.8B 弱教師上限 33.61%") and Law 9 (`experience.md:111`). | Increase `max_new_tokens >= 64` (add startup assertion that gold CoT token length fits with margin), then re-run C6. |
| 2 | **`R2-main-rrl-c1_advisor_baselines-2`** | `research_rl/c1_advisor_baselines/datasets_400.py:104` | Domain-A `entity = _A_ENTITIES[serial % 16]`, `#serial`, and template `serial % 4` deterministically map to `label_index == (serial-1) % 8` identically across `train_A`, `cal_A`, and `test_A` (`0/382` exceptions across all seeds). | C1 old-domain accuracy (`450/450 = 1.0`), composite overall accuracy, and significance over BiC (`runs/c1_advisor_baselines/results.json`; `experience.md:99, 118, 133`). | Decouple `entity`, `template`, and `#serial` from `class_id` using `rng`; add surface-feature mutual-information audit; re-run C1. |
| 3 | **`F016`** | `research_rl/c1_advisor_baselines/benchmark.py:623` | `method5` (`TLC-Assemble + SPARC`) evaluates task prompts with `readout_concat` + SPARC affine correction, but evaluates LM NLL via shortcut `lm_nll = base_lm_nll` whenever CREST rejects (`rejected_fraction=1.0` on all 3 seeds). Other methods replace logits with their own readout. | `experience.md:99` ("C1: TLC-Assemble + SPARC … 0.0000 ΔLM, A 級 KEEP"); `runs/c1_advisor_baselines/results.json` `method5.delta_lm_nll == 0.0`. | Measure `method5` LM NLL through `evaluate_lm_nll(readout_weight=readout_concat, ...)` (+ SPARC affine if active on task path) for apples-to-apples ΔLM. |
| 4 | **`R2-main-rrl-c1_neural_reconciler-1`** | `research_rl/c1_neural_reconciler/datafree_synth.py:429` | 32/64 synthetic `syn_AB` prompts copy the exact `test_AB`-exclusive tail (`Return only the resulting SIGMA-CALC/LOGIC-TRACE protocol code.\nCode:`) and context ordering (`B` before `A` for target `A`, vice versa). | `experience.md:133` (§6.1 #46: "zero test_AB template leakage", unseen composition `test_AB 39.33%`, "+10.67 to +16.00 pp over all 6 baselines"). | Replace `syn_AB` tails with non-test wording, randomize context order, add n-gram/tail-line leakage audit, and re-run #46 with `syn_AB` ablation. |
| 5 | **`F015`** | `hetero-formula-rsi-v3-52`: `research_rl/hetero_formula_rsi_v3/datasets_v3.py:126` | Semantic leakage: `50/200` items in `heldout_id_200` (`40/67` `fsm_2step`, `8/67` `py_branch`) are semantically identical to `eval_train` (differing only in tag/variable name); `fsm_2step` space has only `96` states for `~190` ID draws. | FormulaNet V2 & V3 in-domain numbers and `zero_overlap_verified=True` (`runs/hetero_formula_rsi_v3/results.json`, `docs/thor_paper_v4/` §6). | Deduplicate & audit on canonical semantic keys `(s0, st1, st0, sig1, sig2)` / `(x, thresh, a, b)`; expand FSM parameter space; re-run & re-seal. |
| 6 | **`F007`** | `research_rl/emergence_widening_v3_crash_neg/benchmark.py:1804` | All 5 arms within a seed share global RNG state; `ProtectedExpandableLayer` dropout diverges between `arm3` and `arm4` from step 1 before any hard pruning. `seed 0` pruned `0` channels yet was counted as an `arm4` win. | `runs/emergence_widening_v3_crash_neg/results.json` (`litmus_verdicts.arm4_vs_arm3`); `experience.md:103` ("#38 硬歸零 … 3/3 勝純軟控制"). | Reset global/MPS RNG (or pass a per-arm private `torch.Generator`) at the start of `_run_single_arm_v3`; re-run and exclude zero-pruned seeds from pruning attribution. |
| 7 | **`F002`** | `research_rl/ticket_tracer_distill/benchmark.py:579` (root cause: `student.py:341`) | Speed timing passes `eos_token_id=-1, stop_token_ids=[]`, but `student.py:341` merges config `stop_token_ids`, so student stops at `1` generated token (`EOS`) instead of `24` steps. | `runs/ticket_tracer_distill/results.json` (`175.42 tok/s`, `51.66x` speedup); `experience.md:22, 56` (`168.8 tok/s`, `28.4x` via same pattern in `track_c_ticket_distill.py:1018`). | Add `fixed_steps: bool = False` flag to `generate()` ignoring all stop tokens, assert `len(gen) == 24`, and re-benchmark both scripts. |
| 8 | **`F018`** | `research_rl/ticket_tracer_distill/benchmark.py:228` | Paired with `F002`: teacher runs all 24 fixed decode steps, while its token numerator counts only tokens before EOS, artificially deflating teacher tok/s and inflating student speedup ratio. | Same archived speedup claims as `F002` (`51.66x` / `28.4x`; `docs/thor_paper_v4/` §7). | Compute teacher & student tok/s with identical fixed-step count (`24 / wall_s`) and assert both generated `24` steps. |
| 9 | **`R3-concl-L28-1`** | `research_rl/lottery_ternary/byte_matched_experiment.py:565` | Global top-k block selection (`keep_units=134`) allocated `0` blocks to bias-free `lm_head.weight` on `2x64 seed0` (`eq` & `shuffle`, both `native` and `strict` — 4 rows). Models output uniform logits (`NLL == ln(64) = 4.15888`, `delta == 0.0`) and were included as "zero forgetting" wins. | `runs/lottery_ternary/results.json` (`2x64 seed0` `eq`/`shuffle` rows & aggregate forgetting tables); `experience.md:28` (basis for `CUT` verdict contains 4 dead-model rows). | Guarantee >=1 block per layer (especially `lm_head.weight`) before global top-k, add dead-model gate (`NLL == ln(V)` & `delta == 0` => FAIL), and re-run `byte_matched`. |

---

## Stacked C1 Warning (4 Compounding Defects on One Claim Line)

The archived **C1 (`TLC-Assemble + SPARC` / `C1 Neural Reconciler`)** headline ("A-grade KEEP", "ICML primary track") is simultaneously compromised by **4 independent issues**:
1. **`R2-main-rrl-c1_advisor_baselines-2`** (P0): Domain-A entity/serial/template label leakage.
2. **`R2-main-rrl-c1_neural_reconciler-1`** (P0): `syn_AB` verbatim copy of `test_AB` tail prompt & ordering.
3. **`F016`** (P0): `0.0000 ΔLM` shortcut bypassing `readout_concat`.
4. **Statistical Family (`F013` et al., P1)**: Pooling `3 seeds × same test set` as independent paired samples in McNemar/Wilson/bootstrap tests (replicating frozen baseline 3×).

**Action**: Treat all C1 archived numbers as **QUARANTINED** until all 4 defects are fixed and re-run cleanly.

---

## Cross-Cutting P1 Families Also Requiring Caution

1. **Seed-Pooling Statistical Family (12 findings across 7 benchmarks)**:
   - Affects FormulaNet V1 & V3, both C1 benchmarks, C6, Cross-Vocab Bridge, and Gen-2.
   - Do **not** pool `N_items × N_seeds` on the same test set as independent McNemar/Wilson samples; report per-seed means/SDs and run paired tests per seed (or seed-level hierarchical bootstrap) with frozen baselines evaluated once.
2. **Overstated Claims in `experience.md` (27 findings: 16 P1 + 11 P2)**:
   - Notable examples flagged by Red-Team:
     - Trained meta-controller matches random operator selection.
     - Distilled student `Pass@1 = 20.83%` equals constant-answer baseline.
     - Domain-C FSM test answers all equal the initial state.
     - "Rollbacks dropped 11 -> 2" was caused by changing trigger threshold, not hard zeroing.
     - C6 summary omitted that the analytic tail-bucket arm significantly lost to biased top-k.
3. **Paper Impact (`docs/thor_paper_v4/`)**:
   - §6 (FormulaNet V2/V3 ID numbers -> `F015`) and §7 (hard zeroing `F007`, ticket-tracer speed `F002/F018`, C1 `F016/R2-*`, C6 `F011`) should carry explicit caveats or re-run numbers before external submission.
