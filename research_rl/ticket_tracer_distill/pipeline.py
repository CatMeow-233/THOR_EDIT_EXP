"""End-to-end TicketTracerDistillationPipeline, disjoint dual dataset builder, and standalone cold inference."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
from time import perf_counter
from typing import Sequence

import torch

from research_rl.blackbox_tlc_nsr.real_tasks import (
    Task,
    _arithmetic,
    _trace,
    build_tasks,
    verify_answer,
)

from .distiller import DistillConfig, DistillResult, SupervisedExample, TicketPathDistiller
from .guards import (
    ROOT,
    assert_zero_hooks,
    normalize_text,
    verify_zero_split_overlap,
)
from .student import CompactStudentConfig, CompactStudentLM
from .tracer import (
    TicketPathArtifact,
    discover_tracked_layers,
    evaluate_masked_teacher_fidelity,
    train_neural_ticket_tracer,
)

FIXED_REPO_DOCS: tuple[str, ...] = (
    "README.md",
    "docs/research_rl/README.md",
    "docs/research_rl/DEPLOY_GPU.md",
    "docs/research_rl/API.md",
)

# Strictly disjoint 4-option commonsense training & validation questions (zero overlap with real_tasks._COMMONSENSE).
_TRAIN_COMMONSENSE: tuple[tuple[str, tuple[str, str, str, str], str], ...] = (
    ("Which item protects your head while riding a bicycle?", ("A scarf", "A helmet", "A mitten", "A belt"), "B"),
    ("夜晚在没有路灯的小路上行走，应该带什么照明？", ("手电筒", "雨伞", "筷子", "梳子"), "A"),
    ("To slice a loaf of bread cleanly, which kitchen tool works best?", ("A whisk", "A ladle", "A serrated knife", "A peeler"), "C"),
    ("想把冰块更快融化成水，哪种做法最有效？", ("放进冰柜", "裹上棉被", "放在阴凉处", "放在温水旁"), "D"),
    ("Which instrument measures body temperature?", ("A thermometer", "A compass", "A ruler", "A stopwatch"), "A"),
    ("衣服上沾了灰尘，最适合用来刷掉灰尘的是什么？", ("勺子", "软毛刷", "剪刀", "钉子"), "B"),
    ("What should you put on an envelope before mailing a letter?", ("A bookmark", "A rubber band", "A postage stamp", "A paper clip"), "C"),
    ("要把两张木板牢牢钉在一起，需要铁钉和哪件工具？", ("铅笔", "毛巾", "水杯", "锤子"), "D"),
    ("Which device helps you see distant stars more clearly?", ("A telescope", "A microscope", "A toaster", "A stapler"), "A"),
    ("煮汤时觉得太淡，通常会加入少量什么调味？", ("糖果", "食盐", "面粉", "冰块"), "B"),
    ("If a potted houseplant has completely dry soil, what does it need?", ("Paint", "Sand", "Water", "Glue"), "C"),
    ("冬天出门下雪刮风，穿哪件衣物最保暖？", ("短袖衫", "凉鞋", "泳衣", "羽绒服"), "D"),
    ("Which tool removes a screw from wood?", ("A screwdriver", "A paintbrush", "A fork", "A funnel"), "A"),
    ("想把写错的铅笔字擦掉，应该使用什么？", ("尺子", "橡皮擦", "胶水", "回形针"), "B"),
    ("Where should fresh milk be stored after opening?", ("On a sunny windowsill", "Inside a closet", "In a refrigerator", "Next to a radiator"), "C"),
    ("游泳时为了防止池水进眼睛，应该佩戴什么？", ("墨镜", "耳机", "手套", "泳镜"), "D"),
    ("Which object shows which direction is north?", ("A compass", "A calculator", "A kettle", "A pillow"), "A"),
    ("要把纸张裁成两半，最方便的工具是什么？", ("牙刷", "剪刀", "钥匙", "铃铛"), "B"),
    ("What do you use to unlock a padlocked door?", ("A candle", "A feather", "A key", "A napkin"), "C"),
    ("下雨天步行去学校，为了不被淋湿应该带上什么？", ("风筝", "扇子", "墨水", "雨伞"), "D"),
    ("Which appliance heats soup quickly in a microwave-safe bowl?", ("A microwave oven", "A washing machine", "A vacuum cleaner", "A ceiling fan"), "A"),
    ("想把散落在地上的纸屑扫干净，需要簸箕和什么？", ("杯子", "扫帚", "镜子", "书签"), "B"),
    ("To check the exact weight of a bag of apples, what should you use?", ("A clock", "A protractor", "A scale", "A lantern"), "C"),
    ("画画时想把颜料涂在画布上，通常用什么工具？", ("筷子", "扳手", "钳子", "画笔"), "D"),
    ("Which item keeps hot coffee warm during a commute?", ("An insulated thermos", "A mesh bag", "A paper plate", "A colander"), "A"),
    ("晚上睡觉觉得房间太亮，可以拉上什么遮光？", ("桌布", "窗帘", "地毯", "围裙"), "B"),
    ("What should you wear on your hands when taking a hot tray from an oven?", ("Cotton socks", "Swim fins", "Oven mitts", "Reading glasses"), "C"),
    ("想给瘪了的自行车轮胎打气，应该使用什么？", ("水壶", "剪刀", "梳子", "打气筒"), "D"),
    ("Which item is designed to hold loose documents together in a binder?", ("A hole punch", "A soup spoon", "A whistle", "A teapot"), "A"),
    ("切完洋葱后手上有异味，用什么清洗最合适？", ("沙子", "肥皂和清水", "干纸巾", "面粉"), "B"),
    ("To light a birthday candle, which item is needed?", ("An eraser", "A ruler", "A match or lighter", "A sponge"), "C"),
    ("想看清书页上极小的印刷文字，可以用什么辅助？", ("望远镜", "指南针", "闹钟", "放大镜"), "D"),
)

_VAL_COMMONSENSE: tuple[tuple[str, tuple[str, str, str, str], str], ...] = (
    ("Which kitchen tool drains boiled pasta from hot water?", ("A colander", "A rolling pin", "A toaster", "A corkscrew"), "A"),
    ("要在黑板上写字，老师通常会使用什么？", ("毛笔", "粉笔", "钢笔", "蜡烛"), "B"),
    ("What helps keep rain out of your shoes when walking through puddles?", ("Sandals", "Slippers", "Rain boots", "Dress socks"), "C"),
    ("想把一页纸粘贴到笔记本上，应该用什么？", ("橡皮", "铅笔", "尺子", "固体胶"), "D"),
)


def _make_choice_task(task_id: str, split: str, question: str, choices: tuple[str, ...], answer: str) -> Task:
    options = "\n".join(f"{letter}. {opt}" for letter, opt in zip("ABCD", choices, strict=True))
    prompt = f"{question}\n{options}\nReply with only the option letter."
    return Task(
        id=task_id,
        domain="commonsense",
        split=split,
        prompt=prompt,
        answer=answer,
        answer_style="choice",
        source="Authored disjoint 4-option commonsense task for TicketTracer distillation.",
        choices=choices,
        content=f"{question}\n{options}",
    )


def _extract_doc_lm_chunks(
    root: Path,
    *,
    num_train_lm: int,
    num_bg_lm: int,
) -> tuple[tuple[Task, ...], tuple[Task, ...]]:
    """Read-only extraction of disjoint prose/technical chunks from the 4 fixed repo docs."""
    raw_chunks: list[tuple[str, str]] = []
    seen_norm: set[str] = set()

    for rel in FIXED_REPO_DOCS:
        doc_path = root / rel
        if not doc_path.is_file():
            continue
        text = doc_path.read_text(encoding="utf-8")
        # Split on blank lines into clean paragraphs, stripping fenced code blocks and headings-only lines
        blocks = [blk.strip() for blk in text.split("\n\n") if blk.strip()]
        buf = ""
        for blk in blocks:
            cleaned = " ".join(line.strip() for line in blk.splitlines() if not line.strip().startswith("```"))
            if len(cleaned) < 40:
                continue
            buf = (buf + " " + cleaned).strip() if buf else cleaned
            if len(buf) >= 160:
                chunk = buf[:340].strip()
                norm = normalize_text(chunk)
                if norm not in seen_norm and len(chunk) >= 100:
                    seen_norm.add(norm)
                    raw_chunks.append((rel, chunk))
                buf = ""
        if len(buf) >= 100:
            chunk = buf[:340].strip()
            norm = normalize_text(chunk)
            if norm not in seen_norm:
                seen_norm.add(norm)
                raw_chunks.append((rel, chunk))

    needed = num_train_lm + num_bg_lm
    if len(raw_chunks) < needed:
        raise RuntimeError(f"Expected at least {needed} unique doc chunks from 4 repo docs, got {len(raw_chunks)}")

    train_lm = tuple(
        Task(
            id=f"doc-lm-train-{i:02d}",
            domain="lm",
            split="train",
            prompt=chunk,
            answer="",
            answer_style="plain",
            source=f"Read-only repo doc excerpt: {rel}",
            content=chunk,
        )
        for i, (rel, chunk) in enumerate(raw_chunks[:num_train_lm])
    )
    bg_lm = tuple(
        Task(
            id=f"doc-bg-{i:02d}",
            domain="bg_lm",
            split="bg",
            prompt=chunk,
            answer="",
            answer_style="plain",
            source=f"Read-only repo doc background excerpt: {rel}",
            content=chunk,
        )
        for i, (rel, chunk) in enumerate(raw_chunks[num_train_lm : num_train_lm + num_bg_lm])
    )
    return train_lm, bg_lm


@dataclass(frozen=True)
class DisjointDataset:
    """Strictly zero-overlap task + language modeling + background dataset."""

    train_tasks: tuple[Task, ...]
    train_lm: tuple[Task, ...]
    bg_lm: tuple[Task, ...]
    val_tasks: tuple[Task, ...]
    val_lm: tuple[Task, ...]
    test_tasks: tuple[Task, ...]
    test_lm: tuple[Task, ...]
    overlap_audit: dict[str, object]

    @property
    def train_all(self) -> tuple[Task, ...]:
        return self.train_tasks + self.train_lm

    @property
    def val_all(self) -> tuple[Task, ...]:
        return self.val_tasks + self.val_lm

    @property
    def test_all(self) -> tuple[Task, ...]:
        return self.test_tasks + self.test_lm


def build_disjoint_dataset(*, quick: bool = False, root: Path = ROOT) -> DisjointDataset:
    """Build strictly zero-overlap train / val / heldout_test (+ train-side bg) splits."""
    raw = build_tasks(quick=False)

    if quick:
        train_a = raw["train_a"][:8]
        train_b = raw["train_b"][:8]
        train_cs = tuple(
            _make_choice_task(f"cs-train-{i:02d}", "train", q, ch, ans)
            for i, (q, ch, ans) in enumerate(_TRAIN_COMMONSENSE[:8])
        )
        val_tasks = raw["dev_a"][:2] + raw["dev_b"][:2] + tuple(
            _make_choice_task(f"cs-val-{i:02d}", "dev", q, ch, ans)
            for i, (q, ch, ans) in enumerate(_VAL_COMMONSENSE[:2])
        )
        test_tasks = raw["test_a"][:4] + raw["test_b"][:4] + raw["test_combo"][:4] + raw["commonsense_test"][:4]
        val_lm = raw["lm_dev"][:2]
        test_lm = raw["lm_test"][:4]
        train_lm, bg_lm = _extract_doc_lm_chunks(root, num_train_lm=8, num_bg_lm=8)
        train_tasks = train_a + train_b + train_cs
    else:
        extra_a = tuple(
            Task(f"a-train-ext-{i:02d}", "a", "train", *(_arithmetic(100 + i)),
                 "Disjoint extended arithmetic training task", content=_arithmetic(100 + i)[0])
            for i in range(16)
        )
        extra_b_list: list[Task] = []
        for i in range(16):
            prompt, ans, style, code = _trace(100 + i)
            extra_b_list.append(
                Task(f"b-train-ext-{i:02d}", "b", "train", prompt, ans, style,
                     "Disjoint extended Python trace training task", content=code)
            )
        train_cs = tuple(
            _make_choice_task(f"cs-train-{i:02d}", "train", q, ch, ans)
            for i, (q, ch, ans) in enumerate(_TRAIN_COMMONSENSE)
        )
        train_tasks = raw["train_a"] + raw["train_b"] + extra_a + tuple(extra_b_list) + train_cs
        val_cs = tuple(
            _make_choice_task(f"cs-val-{i:02d}", "dev", q, ch, ans)
            for i, (q, ch, ans) in enumerate(_VAL_COMMONSENSE)
        )
        val_tasks = raw["dev_a"] + raw["dev_b"] + val_cs
        test_tasks = raw["test_a"] + raw["test_b"] + raw["test_combo"] + raw["commonsense_test"]
        val_lm = raw["lm_dev"]
        test_lm = raw["lm_test"]
        train_lm, bg_lm = _extract_doc_lm_chunks(root, num_train_lm=24, num_bg_lm=20)

    train_all = train_tasks + train_lm
    val_all = val_tasks + val_lm
    test_all = test_tasks + test_lm

    overlap_audit = verify_zero_split_overlap(train_all, val_all, test_all)
    # Also audit that background probes have zero overlap with val or heldout test
    bg_audit = verify_zero_split_overlap(bg_lm, val_all, test_all)
    overlap_audit["bg_zero_overlap_with_val_test"] = bool(bg_audit["zero_overlap_verified"])
    overlap_audit["bg_count"] = len(bg_lm)
    overlap_audit["breakdown"] = {
        "train_tasks": len(train_tasks),
        "train_lm": len(train_lm),
        "val_tasks": len(val_tasks),
        "val_lm": len(val_lm),
        "test_tasks": len(test_tasks),
        "test_lm": len(test_lm),
    }

    return DisjointDataset(
        train_tasks=train_tasks,
        train_lm=train_lm,
        bg_lm=bg_lm,
        val_tasks=val_tasks,
        val_lm=val_lm,
        test_tasks=test_tasks,
        test_lm=test_lm,
        overlap_audit=overlap_audit,
    )


def encode_supervised_examples(
    runtime,
    items: Sequence[Task],
    *,
    max_lm_tokens: int = 96,
) -> list[SupervisedExample]:
    """Encode Task or LM items into SupervisedExample using QwenRuntime's exact tokenizer interface."""
    encoded: list[SupervisedExample] = []
    for item in items:
        if item.answer_style == "plain":
            toks = runtime.encode_text(item.prompt)[:max_lm_tokens]
            if len(toks) < 6:
                continue
            mid = max(4, len(toks) // 2)
            encoded.append(
                SupervisedExample(
                    example_id=item.id,
                    prompt_ids=tuple(toks[:mid]),
                    completion_ids=tuple(toks[mid:]),
                    kind="lm",
                )
            )
        else:
            p_ids = runtime.encode_prompt(item.prompt)
            c_ids = runtime.encode_completion(item.answer, eos=True)
            encoded.append(
                SupervisedExample(
                    example_id=item.id,
                    prompt_ids=tuple(p_ids),
                    completion_ids=tuple(c_ids),
                    kind="task",
                )
            )
    return encoded


def make_student_config_from_runtime(
    runtime,
    *,
    d_emb: int = 48,
    d_model: int = 192,
    num_layers: int = 4,
    num_heads: int = 6,
    mlp_dim: int = 512,
) -> CompactStudentConfig:
    """Create a CompactStudentConfig aligned to the teacher's exact tokenizer & vocabulary."""
    configured_eos = getattr(runtime.model.generation_config, "eos_token_id", runtime.tokenizer.eos_token_id)
    if isinstance(configured_eos, (list, tuple)):
        stops = tuple(sorted({int(x) for x in configured_eos} | {int(runtime.tokenizer.eos_token_id)}))
    else:
        stops = tuple(sorted({int(configured_eos), int(runtime.tokenizer.eos_token_id)}))
    return CompactStudentConfig(
        vocab_size=int(runtime.model.config.vocab_size),
        d_emb=d_emb,
        d_model=d_model,
        num_layers=num_layers,
        num_heads=num_heads,
        mlp_dim=mlp_dim,
        eos_token_id=int(runtime.tokenizer.eos_token_id),
        pad_token_id=int(runtime.tokenizer.pad_token_id),
        stop_token_ids=stops,
        tokenizer_path=str(runtime.identity["snapshot"]),
    )


def _sync_device(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


class TicketTracerDistillationPipeline:
    """End-to-end production pipeline: extract-ticket -> distill -> standalone infer."""

    def __init__(
        self,
        *,
        device: str = "mps",
        dtype: str = "float32",
        model_path: str | None = None,
        top_blocks: int = 4,
    ) -> None:
        self.device_str = device
        self.dtype_str = dtype
        self.model_path = model_path
        self.top_blocks = top_blocks
        self._runtime = None

    def load_teacher(self):
        if self._runtime is None:
            from research_rl.blackbox_tlc_nsr.qwen_experts import QwenRuntime
            self._runtime = QwenRuntime.load(
                self.model_path,
                device=self.device_str,
                dtype=self.dtype_str,
                top_blocks=self.top_blocks,
            )
        return self._runtime

    def extract_ticket(
        self,
        artifact_dir: Path | str,
        *,
        keep_ratio: float = 0.25,
        tracer_steps: int = 32,
        batch_size: int = 4,
        lr: float = 8e-3,
        seed: int = 0,
        quick: bool = False,
        root: Path = ROOT,
    ) -> tuple[TicketPathArtifact, Path, Path]:
        runtime = self.load_teacher()
        runtime.assert_pristine()
        dataset = build_disjoint_dataset(quick=quick, root=root)
        train_all_enc = encode_supervised_examples(runtime, dataset.train_all)
        train_pairs = [(ex.prompt_ids, ex.completion_ids) for ex in train_all_enc]
        bg_seqs = [runtime.encode_text(item.prompt)[:96] for item in dataset.bg_lm]
        val_all_enc = encode_supervised_examples(runtime, dataset.val_all)
        val_pairs = [(ex.prompt_ids, ex.completion_ids) for ex in val_all_enc]

        specs = discover_tracked_layers(runtime.model, top_blocks=self.top_blocks)
        ticket, _ = train_neural_ticket_tracer(
            runtime.model,
            specs,
            train_pairs,
            bg_seqs,
            pad_id=runtime.tokenizer.pad_token_id,
            device=runtime.device,
            keep_ratio=keep_ratio,
            steps=tracer_steps,
            batch_size=batch_size,
            lr=lr,
            seed=seed,
        )
        fidelity = evaluate_masked_teacher_fidelity(
            runtime.model,
            ticket,
            val_pairs,
            pad_id=runtime.tokenizer.pad_token_id,
            device=runtime.device,
            batch_size=batch_size,
        )
        ticket.fidelity_self_check = fidelity
        assert_zero_hooks(runtime.model, context="pipeline_extract_ticket")
        runtime.assert_pristine()
        pt_path, json_path = ticket.save(artifact_dir)
        return ticket, pt_path, json_path

    def distill_student(
        self,
        ticket_path: Path | str,
        artifact_dir: Path | str,
        *,
        steps: int = 160,
        batch_size: int = 4,
        lr: float = 4e-3,
        seed: int = 0,
        quick: bool = False,
        root: Path = ROOT,
    ) -> tuple[CompactStudentLM, DistillResult, Path, Path]:
        runtime = self.load_teacher()
        runtime.assert_pristine()
        ticket = TicketPathArtifact.load(ticket_path)
        dataset = build_disjoint_dataset(quick=quick, root=root)
        train_enc = encode_supervised_examples(runtime, dataset.train_all)
        val_enc = encode_supervised_examples(runtime, dataset.val_all)

        s_cfg = make_student_config_from_runtime(runtime, num_layers=len(ticket.layer_names))
        distiller = TicketPathDistiller(
            s_cfg,
            teacher_model=runtime.model,
            ticket=ticket,
            device=runtime.device,
        )
        d_cfg = DistillConfig(
            steps=steps,
            batch_size=batch_size,
            lr=lr,
            warmup_steps=max(2, steps // 10),
            eval_every=max(5, steps // 4),
            use_teacher=True,
            seed=seed,
        )
        result = distiller.train(train_enc, val_enc, d_cfg)
        assert_zero_hooks(runtime.model, context="pipeline_distill_student")
        runtime.assert_pristine()

        metadata = {
            "distilled_from": runtime.identity["model_id"],
            "ticket_method": ticket.method,
            "ticket_keep_ratio": ticket.actual_keep_ratio(),
            "seed": seed,
            "steps": steps,
            "best_val_nll": result.best_val_nll,
            "train_wall_seconds": result.train_wall_seconds,
        }
        model_path, cfg_path = result.student.save_pretrained(artifact_dir, metadata=metadata)
        return result.student, result, model_path, cfg_path


def infer_standalone(
    artifact_dir: Path | str,
    prompt: str,
    *,
    device: str = "auto",
    max_new_tokens: int = 24,
    temperature: float = 0.0,
    top_p: float = 1.0,
    seed: int = 0,
    use_chat_template: bool = True,
) -> dict[str, object]:
    """Cold-load ONLY CompactStudentLM + tokenizer (zero teacher loading!) and generate text."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    from transformers import AutoTokenizer

    if device == "auto":
        if torch.backends.mps.is_available():
            dev = torch.device("mps")
        elif torch.cuda.is_available():
            dev = torch.device("cuda")
        else:
            dev = torch.device("cpu")
    else:
        dev = torch.device(device)

    load_t0 = perf_counter()
    student, config, metadata = CompactStudentLM.load_pretrained(artifact_dir, device=dev, dtype=torch.float32)
    load_seconds = perf_counter() - load_t0

    tok_path = config.tokenizer_path
    if not tok_path or not Path(tok_path).exists():
        from research_rl.hutter_nlu.pretrained import QWEN, default_hub, local_snapshot
        tok_path = str(local_snapshot(QWEN, default_hub()))
    tokenizer = AutoTokenizer.from_pretrained(tok_path, local_files_only=True, trust_remote_code=False)

    if use_chat_template:
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        prompt_ids = tokenizer.encode(rendered, add_special_tokens=False)
    else:
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)

    # Warmup 1 token to exclude first-kernel compile overhead from throughput benchmark
    _ = student.generate([prompt_ids], max_new_tokens=1, temperature=0.0, use_cache=True)
    _sync_device(dev)

    gen_t0 = perf_counter()
    generated_batch = student.generate(
        [prompt_ids],
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        seed=seed,
        use_cache=True,
    )
    _sync_device(dev)
    gen_seconds = max(1e-6, perf_counter() - gen_t0)

    gen_ids = generated_batch[0]
    stops = set(config.stop_token_ids) | {config.eos_token_id}
    ended = bool(gen_ids and gen_ids[-1] in stops)
    clean_ids = gen_ids[:-1] if ended else gen_ids
    decoded = tokenizer.decode(clean_ids, clean_up_tokenization_spaces=False)

    ckpt_path = Path(artifact_dir) / "student_model.pt"
    ckpt_mb = ckpt_path.stat().st_size / (1024.0 * 1024.0) if ckpt_path.is_file() else 0.0
    param_mb = sum(p.numel() * p.element_size() for p in student.parameters()) / (1024.0 * 1024.0)

    return {
        "teacher_loaded": False,
        "device": str(dev),
        "artifact_dir": str(Path(artifact_dir).resolve()),
        "prompt": prompt,
        "generated_text": decoded,
        "generated_token_ids": gen_ids,
        "generated_tokens": len(gen_ids),
        "stop_reason": "eos" if ended else "length",
        "cold_load_seconds": load_seconds,
        "generate_seconds": gen_seconds,
        "tokens_per_second": float(len(gen_ids)) / gen_seconds,
        "student_params": student.param_count(),
        "student_param_memory_mb": round(param_mb, 2),
        "student_checkpoint_mb": round(ckpt_mb, 2),
        "metadata": metadata,
    }
