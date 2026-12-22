#!/usr/bin/env python3
"""Card check for actor.fused_logprob (V3) and actor.entropy_no_grad_if_coeff_zero (V1).

Runs the real DataParallelPPOActor._forward_micro_batch (remove-padding path) on a
packed micro-batch of a given token count, once per arm, forward + backward, and
prints for each arm: peak CUDA memory above the starting point, median time, and
the log-prob / entropy / head-gradient difference against the stock arm.

Arms: stock | stock_ent_nograd (entropy without gradient) | fused (default
dw_accum_dtype: FP32 dW buffer for the BF16 head) | fused_ent_nograd (fused with
the entropy without gradient: the pairing for entropy_coeff = 0) | fused_bf16acc
(dw_accum_dtype: weight, a BF16 dW buffer rounded once per chunk).

By default only the LM head (and the tied embedding) is trainable, so the peak
difference is the head path's (logits, their gradient, entropy). The transformer
still runs forward with gradient checkpointing; its activation memory is common to
all arms. This is a measurement of the head path, not of a full training step.

GPU (training machine, verl env with flash-attn):
    python3 5090_launch_pack/check_fused_logprob.py --model <hf_model_dir> \
        --tokens 8192 16384 49152 --chunk-size 1024 --out outputs/fused_logprob_check.json

CPU self-test of this script (tiny random model, no transformers, no memory numbers):
    OMP_NUM_THREADS=1 python3 -B 5090_launch_pack/check_fused_logprob.py --tiny-cpu
"""
import argparse
import json
import os
import statistics
import sys
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

ARMS = {
    "stock": (None, True),
    "stock_ent_nograd": (None, False),
    "fused": ({"dw_accum_dtype": "auto"}, True),
    "fused_ent_nograd": ({"dw_accum_dtype": "auto"}, False),
    "fused_bf16acc": ({"dw_accum_dtype": "weight"}, True),
}


def _packed_batch(torch, tokens, seq_len, resp_len, vocab, device, seed):
    g = torch.Generator().manual_seed(seed)
    bsz = max(1, tokens // seq_len)
    ids = torch.randint(1, vocab, (bsz, seq_len), generator=g)
    attn = torch.ones(bsz, seq_len, dtype=torch.long)
    for b in range(bsz):  # some left padding in the prompt, some right padding in the response
        lp = int(torch.randint(0, max(1, (seq_len - resp_len) // 4), (1,), generator=g))
        rp = int(torch.randint(0, max(1, resp_len // 4), (1,), generator=g))
        attn[b, :lp] = 0
        if rp:
            attn[b, seq_len - rp:] = 0
    ids = ids * attn
    pos = (torch.cumsum(attn, 1) - 1).clamp(min=0)
    mb = {"input_ids": ids, "attention_mask": attn, "position_ids": pos, "responses": ids[:, -resp_len:]}
    return {k: v.to(device) for k, v in mb.items()}


def _run_arm(torch, actor, model, mb, temperature, entropy_grad, repeats, cuda):
    head_params = [p for p in model.parameters() if p.requires_grad]
    times, peak, out = [], None, None
    for it in range(repeats + 1):  # first iteration is warm-up
        for p in head_params:
            p.grad = None
        if cuda:
            torch.cuda.synchronize()
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        ent, lp = actor._forward_micro_batch(dict(mb), temperature=temperature, entropy_grad=entropy_grad)
        loss = lp.float().sum()
        if ent.requires_grad:
            loss = loss + 0.0 * ent.float().sum()  # entropy_coeff = 0, as run_code_grpo.sh
        loss.backward()
        if cuda:
            torch.cuda.synchronize()
            p_now = torch.cuda.max_memory_allocated() - base
            peak = p_now if peak is None else max(peak, p_now)
        if it:
            times.append(time.perf_counter() - t)
        out = (lp.detach().float(), ent.detach().float(), [p.grad.detach().float().clone() for p in head_params])
    return out, peak, statistics.median(times)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", help="HF model directory (GPU mode)")
    ap.add_argument("--tokens", type=int, nargs="+", default=[8192, 16384])
    ap.add_argument("--seq-len", type=int, default=4000)
    ap.add_argument("--resp-len", type=int, default=3200)
    ap.add_argument("--chunk-size", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--train-all", action="store_true", help="make every parameter trainable (needs much more memory)")
    ap.add_argument("--tiny-cpu", action="store_true", help="CPU self-test with a tiny random model")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import torch
    if args.tiny_cpu:
        sys.path.insert(0, os.path.join(REPO, "tests", "thor_perf"))
        import _harness as H
        mod = H.dp_actor()
        model = H.tiny_lm(vocab=512, dim=32, dtype=torch.float32)
        vocab, device, cuda = 512, "cpu", False
        args.seq_len, args.resp_len, args.tokens = 64, 48, [512]

        def make_cfg(fused):
            c = H.Cfg(use_remove_padding=True, ulysses_sequence_parallel_size=1)
            if fused is not None:
                c["fused_logprob"] = H.Cfg(dict(enable=True, chunk_size=args.chunk_size, **fused))
            return c
    else:
        if not args.model:
            ap.error("--model is required unless --tiny-cpu")
        sys.path.insert(0, REPO)
        from omegaconf import OmegaConf
        from transformers import AutoModelForCausalLM
        import verl
        assert os.path.dirname(os.path.abspath(verl.__file__)).startswith(REPO), \
            f"imported verl from {verl.__file__}, not from this repository; set PYTHONPATH={REPO}"
        from verl.workers.actor import dp_actor as mod
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16,
                                                     attn_implementation="flash_attention_2").cuda()
        model.config.use_cache = False
        model.gradient_checkpointing_enable()
        vocab, device, cuda = model.config.vocab_size, "cuda", True

        def make_cfg(fused):
            d = dict(use_remove_padding=True, ulysses_sequence_parallel_size=1)
            if fused is not None:
                d["fused_logprob"] = dict(enable=True, chunk_size=args.chunk_size, **fused)
            return OmegaConf.create(d)

    if not args.train_all:
        head = model.get_output_embeddings()
        for p in model.parameters():
            p.requires_grad_(False)
        for p in head.parameters():
            p.requires_grad_(True)
    model.train()

    report = {"model": args.model or "tiny-cpu", "chunk_size": args.chunk_size, "temperature": args.temperature,
              "train_all": args.train_all, "torch": torch.__version__, "rows": []}
    if cuda:
        report["device"] = torch.cuda.get_device_name()
    for tokens in args.tokens:
        mb = _packed_batch(torch, tokens, args.seq_len, args.resp_len, vocab, device, seed=tokens)
        n_tok = int(mb["attention_mask"].sum())
        ref = None
        for arm in args.arms:
            fused, ent_grad = ARMS[arm]
            actor = mod.DataParallelPPOActor(make_cfg(fused), model, actor_optimizer=None)
            if args.tiny_cpu:
                import verl.utils.torch_functional as verl_F
                actor.compute_entropy_from_logits = verl_F.entropy_from_logits
            try:
                (lp, ent, grads), peak, med = _run_arm(torch, actor, model, mb, args.temperature, ent_grad,
                                                       args.repeats, cuda)
            except torch.cuda.OutOfMemoryError as e:  # report the arm as out of memory
                report["rows"].append({"tokens": n_tok, "arm": arm, "oom": str(e).splitlines()[0]})
                print(f"tokens={n_tok:6d} {arm:17s} OOM")
                torch.cuda.empty_cache()
                continue
            row = {"tokens": n_tok, "arm": arm, "peak_mib": None if peak is None else peak / 2**20,
                   "median_s": med}
            if arm == "stock":
                ref = (lp, ent, grads)
            elif ref is not None:
                m = mb["attention_mask"][:, -args.resp_len:].bool()
                row["logprob_max_abs_diff"] = (lp - ref[0])[m].abs().max().item()
                row["logprob_mean_abs_diff"] = (lp - ref[0])[m].abs().mean().item()
                row["entropy_max_abs_diff"] = (ent - ref[1])[m].abs().max().item()
                row["head_grad_rel_max_diff"] = max(((a - b).abs().max() / b.abs().max()).item()
                                                    for a, b in zip(grads, ref[2]))
            report["rows"].append(row)
            print(json.dumps(row))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
