"""One-line CLI for THOR Fast High-Concurrency Eval Engine.

Subcommands:
  - `eval`:    High-concurrency dataset evaluation with streaming JSONL + `--resume`
  - `compare`: Paired exact McNemar comparison of two eval JSONL files
  - `bench`:   Live concurrency throughput sweep (`req/s`, `output tok/s`, `p50/p95/p99`)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Sequence

from .backends import (
    BACKEND_PRESETS,
    BackendClient,
    BackendConfig,
    GenerationParams,
    surogate_serve_command,
)
from .engine import EvalConfig, FastEvalEngine, bench_throughput, load_dataset
from .verifiers import compare_runs


def _parse_int_csv(raw: str) -> tuple[int, ...]:
    vals: list[int] = []
    for part in raw.split(","):
        s = part.strip()
        if not s:
            continue
        v = int(s)
        if v < 1:
            raise argparse.ArgumentTypeError(f"expected positive integer, got {s!r}")
        vals.append(v)
    if not vals:
        raise argparse.ArgumentTypeError("list must contain at least one integer")
    return tuple(vals)


def _add_backend_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--backend",
        choices=sorted(BACKEND_PRESETS.keys()),
        default="surogate",
        help="Serving backend preset (default: surogate).",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="Override OpenAI-compatible base URL (e.g. http://127.0.0.1:8080/v1).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model name or 'auto' to detect from /v1/models (defaults to preset).",
    )
    parser.add_argument(
        "--mode",
        choices=("auto", "completions", "chat"),
        default="auto",
        help="Endpoint mode: /v1/completions (TLC base) or /v1/chat/completions (chat/instruct).",
    )
    parser.add_argument(
        "--api-key-env",
        default="OPENAI_API_KEY",
        help="Environment variable name holding optional Bearer API key (never logged).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="Per-request HTTP socket timeout in seconds (default: 120).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=5,
        help="Max automatic backoff retries on 429/5xx or broken keep-alive sockets (default: 5).",
    )
    parser.add_argument(
        "--insecure-tls",
        action="store_true",
        help="Disable TLS certificate verification for self-signed HTTPS endpoints.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.thor_fast_eval",
        description="THOR Fast High-Concurrency Eval Engine (Surogate / SGLang / vLLM / MLX).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ------------------------------------------------------------------ eval
    p_eval = sub.add_parser(
        "eval",
        help="Evaluate a JSONL/JSON dataset with high concurrency and crash-safe resume.",
    )
    _add_backend_args(p_eval)
    p_eval.add_argument("--dataset", required=True, help="Path to input JSONL or JSON dataset.")
    p_eval.add_argument(
        "--output",
        default=None,
        help="Path to streaming output JSONL file (required for --resume).",
    )
    p_eval.add_argument(
        "--summary-json",
        default=None,
        help="Optional path to write full JSON summary (metrics + telemetry).",
    )
    p_eval.add_argument(
        "--concurrency",
        type=int,
        default=64,
        help="Number of concurrent HTTP keep-alive worker threads (default: 64).",
    )
    p_eval.add_argument(
        "--k",
        type=int,
        default=1,
        help="Number of rollouts per item for Pass@K evaluation (default: 1).",
    )
    p_eval.add_argument(
        "--pass-ks",
        type=_parse_int_csv,
        default=None,
        help="Comma-separated K values for unbiased Pass@K reporting (e.g. 1,4,8).",
    )
    p_eval.add_argument(
        "--verifier",
        default="auto",
        help="Verifier: auto | boxed_math | exact_numeric | multiple_choice | exact_str.",
    )
    p_eval.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing --output JSONL, skipping completed (item_id, sample_idx).",
    )
    p_eval.add_argument(
        "--resume-skip-errors",
        action="store_true",
        help="When resuming, also skip previously failed records instead of retrying them.",
    )
    p_eval.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evaluate only the first N items from the dataset.",
    )
    p_eval.add_argument("--max-tokens", type=int, default=512, help="Max output tokens (default: 512).")
    p_eval.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default: 0.0).")
    p_eval.add_argument("--top-p", type=float, default=1.0, help="Nucleus top-p (default: 1.0).")
    p_eval.add_argument(
        "--stop",
        action="append",
        default=[],
        help="Stop sequence (repeatable, e.g. --stop '\\n\\n' --stop 'Question:').",
    )
    p_eval.add_argument("--seed", type=int, default=None, help="Optional base RNG seed.")
    p_eval.add_argument("--logprobs", type=int, default=None, help="Optional logprobs count.")
    p_eval.add_argument("--system-prompt", default=None, help="Optional system prompt (chat mode).")
    p_eval.add_argument("--fsync", action="store_true", help="Call fsync after every JSONL line.")
    p_eval.add_argument("--json", action="store_true", help="Print machine-readable JSON summary to stdout.")
    p_eval.add_argument("--quiet", action="store_true", help="Suppress stderr progress updates.")

    # ------------------------------------------------------------------ compare
    p_cmp = sub.add_parser(
        "compare",
        help="Head-to-head paired exact McNemar comparison of two eval JSONL runs.",
    )
    p_cmp.add_argument("run_a", help="Baseline eval JSONL file (Run A).")
    p_cmp.add_argument("run_b", help="Candidate eval JSONL file (Run B, e.g. TLC-folded).")
    p_cmp.add_argument(
        "--sample-idx",
        type=int,
        default=0,
        help="Canonical sample_idx to pair per item_id (default: 0).",
    )
    p_cmp.add_argument("--output-json", default=None, help="Optional path to save comparison JSON.")
    p_cmp.add_argument("--json", action="store_true", help="Print machine-readable JSON to stdout.")

    # ------------------------------------------------------------------ bench
    p_bench = sub.add_parser(
        "bench",
        help="Quick live throughput sweep measuring server tok/s, req/s, and p99 latency.",
    )
    _add_backend_args(p_bench)
    p_bench.add_argument(
        "--concurrencies",
        type=_parse_int_csv,
        default=(1, 8, 32, 64),
        help="Comma-separated concurrency levels (default: 1,8,32,64).",
    )
    p_bench.add_argument(
        "--duration-per-level",
        type=float,
        default=2.5,
        help="Seconds per concurrency level (default: 2.5 -> ~10s total for 4 levels).",
    )
    p_bench.add_argument(
        "--total-duration",
        type=float,
        default=None,
        help="Optional total sweep duration in seconds (overrides --duration-per-level).",
    )
    p_bench.add_argument("--max-tokens", type=int, default=128, help="Max output tokens (default: 128).")
    p_bench.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default: 0.0).")
    p_bench.add_argument("--prompt", default=None, help="Optional custom benchmark prompt.")
    p_bench.add_argument("--output-json", default=None, help="Optional path to save benchmark JSON.")
    p_bench.add_argument("--json", action="store_true", help="Print machine-readable JSON to stdout.")

    return parser


def _make_backend_config(args: argparse.Namespace) -> BackendConfig:
    return BackendConfig(
        backend=args.backend,
        base_url=args.base_url,
        model=args.model,
        mode=args.mode,
        api_key_env=args.api_key_env,
        timeout_s=args.timeout,
        max_retries=args.max_retries,
        verify_tls=not bool(getattr(args, "insecure_tls", False)),
    )


def _format_eval_report(summary_dict: dict[str, Any]) -> str:
    m = summary_dict["metrics"]
    t = summary_dict["telemetry"]
    ci = m["wilson_ci_95"]
    lines = [
        "=== THOR Fast Eval Summary ===",
        f"Backend : {summary_dict['backend']['backend']} ({summary_dict['backend']['base_url']})",
        f"Model   : {summary_dict['model']}  |  Mode: {summary_dict['mode']}",
        f"Items   : {summary_dict['n_dataset_items']} (k={summary_dict['k']}, "
        f"resumed={summary_dict['resumed_existing']}, executed={summary_dict['executed_this_run']})",
        f"Pass@1  : {m['pass_at_1'] * 100:.2f}%  "
        f"(95% Wilson CI: [{ci[0] * 100:.2f}%, {ci[1] * 100:.2f}%])",
    ]
    if len(m.get("pass_at_k", {})) > 1:
        ks_str = ", ".join(
            f"Pass@{k}={v * 100:.2f}%" for k, v in sorted(m["pass_at_k"].items(), key=lambda x: int(x[0]))
        )
        lines.append(f"Pass@K  : {ks_str}")
    lines.append(
        f"Speed   : {t['output_tok_per_s']:.1f} out tok/s | {t['prompt_tok_per_s']:.1f} in tok/s | "
        f"{t['req_per_s']:.1f} req/s | wall={t['wall_time_s']:.2f}s"
    )
    lines.append(
        f"Latency : p50={t['latency_p50_ms']:.1f}ms | p95={t['latency_p95_ms']:.1f}ms | "
        f"p99={t['latency_p99_ms']:.1f}ms | max={t['latency_max_ms']:.1f}ms"
    )
    lines.append(
        f"Health  : errors={t['n_errors']}/{t['requests']} ({t['error_rate'] * 100:.2f}%) | "
        f"retries={t['total_retries']}"
    )
    by_domain = m.get("by_domain") or {}
    if len(by_domain) > 1:
        lines.append("--- Per-Domain Breakdown ---")
        for dom, dm in by_domain.items():
            dci = dm["wilson_ci_95"]
            lines.append(
                f"  {dom:<20} n={dm['n_items']:<5} Pass@1={dm['pass_at_1'] * 100:6.2f}% "
                f"[{dci[0] * 100:5.2f}%, {dci[1] * 100:5.2f}%]"
            )
    if summary_dict.get("output_path"):
        lines.append(f"Output  : {summary_dict['output_path']}")
    return "\n".join(lines)


def _format_compare_report(res: dict[str, Any]) -> str:
    sig = "SIGNIFICANT (p < 0.05)" if res["significant_05"] else "not significant (p >= 0.05)"
    lines = [
        "=== THOR Paired McNemar Comparison ===",
        f"Run A   : {res['run_a']}  -> {res['acc_a'] * 100:.2f}% "
        f"(95% CI [{res['ci_a'][0] * 100:.2f}%, {res['ci_a'][1] * 100:.2f}%])",
        f"Run B   : {res['run_b']}  -> {res['acc_b'] * 100:.2f}% "
        f"(95% CI [{res['ci_b'][0] * 100:.2f}%, {res['ci_b'][1] * 100:.2f}%])",
        f"Paired  : n={res['n_paired']} (only_a={res['n_only_a']}, only_b={res['n_only_b']})",
        f"Delta   : {res['delta_pp']:+.2f} pp  |  n11={res['n11']}, n10(A>B)={res['n10']}, "
        f"n01(B>A)={res['n01']}, n00={res['n00']}",
        f"McNemar : exact two-sided p = {res['p_value']:.6g}  [{sig}]",
    ]
    by_domain = res.get("by_domain") or {}
    if len(by_domain) > 1:
        lines.append("--- Per-Domain Paired Breakdown ---")
        for dom, dm in by_domain.items():
            lines.append(
                f"  {dom:<20} n={dm['n_paired']:<5} A={dm['acc_a'] * 100:6.2f}% "
                f"B={dm['acc_b'] * 100:6.2f}% delta={dm['delta_pp']:+6.2f}pp "
                f"(n10={dm['n10']}, n01={dm['n01']}, p={dm['p_value']:.4g})"
            )
    return "\n".join(lines)


def _format_bench_report(res: dict[str, Any]) -> str:
    lines = [
        "=== THOR Live Throughput Sweep ===",
        f"Backend : {res['backend']['backend']} ({res['backend']['base_url']})",
        f"Model   : {res['model']}  |  Mode: {res['mode']}  |  max_tokens={res['max_tokens']}",
        f"{'Conc':>6}  {'Reqs':>6}  {'Req/s':>9}  {'Out tok/s':>11}  {'In tok/s':>10}  "
        f"{'p50 ms':>8}  {'p95 ms':>8}  {'p99 ms':>8}  {'Err%':>6}",
        "-" * 88,
    ]
    for lv in res["levels"]:
        lines.append(
            f"{lv['concurrency']:>6}  {lv['requests']:>6}  {lv['req_per_s']:>9.2f}  "
            f"{lv['output_tok_per_s']:>11.1f}  {lv['prompt_tok_per_s']:>10.1f}  "
            f"{lv['latency_p50_ms']:>8.1f}  {lv['latency_p95_ms']:>8.1f}  "
            f"{lv['latency_p99_ms']:>8.1f}  {lv['error_rate'] * 100:>5.1f}%"
        )
    return "\n".join(lines)


def _cmd_eval(args: argparse.Namespace) -> int:
    if args.resume and not args.output:
        print("error: --resume requires --output <path.jsonl>", file=sys.stderr)
        return 2

    backend_cfg = _make_backend_config(args)
    items = load_dataset(args.dataset, limit=args.limit)
    if not items:
        print(f"error: dataset {args.dataset!r} contains 0 items", file=sys.stderr)
        return 2

    gen_params = GenerationParams(
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        stop=tuple(args.stop or ()),
        seed=args.seed,
        n=1,
        logprobs=args.logprobs,
        system_prompt=args.system_prompt,
    )
    pass_ks = args.pass_ks if args.pass_ks is not None else ((1, args.k) if args.k > 1 else (1,))
    eval_cfg = EvalConfig(
        backend_config=backend_cfg,
        generation_params=gen_params,
        concurrency=args.concurrency,
        k=args.k,
        pass_ks=pass_ks,
        verifier=args.verifier,
        resume=args.resume,
        resume_skip_errors=args.resume_skip_errors,
        fsync_each_write=args.fsync,
    )

    last_report_t = [0.0]

    def progress_cb(done: int, total: int) -> None:
        if args.quiet:
            return
        now = time.monotonic()
        if done == total or (now - last_report_t[0]) >= 1.0:
            last_report_t[0] = now
            pct = (100.0 * done / total) if total else 100.0
            print(f"[thor_fast_eval] {done}/{total} ({pct:.1f}%)", file=sys.stderr, flush=True)

    try:
        # Fast pre-flight health check when model=='auto' or to provide helpful error hint
        with BackendClient(backend_cfg) as probe:
            hc = probe.health_check()
            if not hc["healthy"] and backend_cfg.model == "auto":
                hint = (
                    f"\nHint: launch Surogate with:\n  {surogate_serve_command()}"
                    if backend_cfg.backend == "surogate"
                    else ""
                )
                print(
                    f"error: server at {backend_cfg.base_url} failed /models check: {hc['error']}{hint}",
                    file=sys.stderr,
                )
                return 1

        engine = FastEvalEngine(eval_cfg)
        summary = engine.run(items, output_path=args.output, progress_callback=progress_cb)
    except Exception as exc:
        print(f"error: evaluation failed: {exc}", file=sys.stderr)
        return 1

    summary_dict = summary.to_dict()
    if args.summary_json:
        sp = Path(args.summary_json)
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(summary_dict, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(summary_dict, indent=2, ensure_ascii=False))
    else:
        print(_format_eval_report(summary_dict))
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    res = compare_runs(args.run_a, args.run_b, sample_idx=args.sample_idx)
    if args.output_json:
        op = Path(args.output_json)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        print(_format_compare_report(res))
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    backend_cfg = _make_backend_config(args)
    concurrencies = args.concurrencies
    if args.total_duration is not None:
        dur_per_level = max(0.05, args.total_duration / max(1, len(concurrencies)))
    else:
        dur_per_level = args.duration_per_level

    kwargs: dict[str, Any] = {
        "concurrencies": concurrencies,
        "duration_per_level_s": dur_per_level,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
    }
    if args.prompt is not None:
        kwargs["prompt"] = args.prompt

    try:
        res = bench_throughput(backend_cfg, **kwargs)
    except Exception as exc:
        hint = (
            f"\nHint: launch Surogate with:\n  {surogate_serve_command()}"
            if backend_cfg.backend == "surogate"
            else ""
        )
        print(f"error: bench failed: {exc}{hint}", file=sys.stderr)
        return 1

    if args.output_json:
        op = Path(args.output_json)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        print(_format_bench_report(res))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "eval":
        return _cmd_eval(args)
    if args.command == "compare":
        return _cmd_compare(args)
    if args.command == "bench":
        return _cmd_bench(args)
    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
