#!/usr/bin/env python3
"""真人录音 → 整轨人声 audio/voice.wav + 逐句时间 audio/alignment.json（与合成配音同一格式，时间线直接可用）。

  .cache/tts-venv/bin/python tools/voice_from_recording.py                 # 读 audio/rec/01.* … 08.*（格式不限）
  .cache/tts-venv/bin/python tools/voice_from_recording.py --rec 目录 --out 目录 --model medium

做了什么：
  1. 每段录音用 Whisper 转写（带逐字时间），再按拼音把转写结果和口播稿逐句对上，同音错字不影响；
  2. 念错后重念的部分、段首段尾的杂音会被认成「稿子以外的内容」并剪掉（重念时保留后一遍）；
  3. 句与句之间保留朗读者自己的停顿（限制在 MIN_GAP–MAX_GAP 之间），timing.json 要求更长的地方（如「先猜一下」）补足；
  4. 没有录音的段落按字幕阅读时间留白，方便只录一段先看样片；
  5. 轻度降噪、响度归一到 -16 LUFS。不变速、不改音高。
原始录音只在本机读取：audio/rec/ 已写进 .gitignore，不进版本库。
"""
import argparse
import json
import pathlib
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import build_timeline as BT  # noqa: E402

ROOT = BT.ROOT
SR = 48000
MIN_GAP, MAX_GAP = 0.18, 1.4     # 保留朗读者自己的句间停顿，但限制在这个范围
LEAD, TRAIL = 0.05, 0.10         # 每句前后多留的一点余量
FADE = 0.010
CLEAN = "highpass=f=70,afftdn=nr=10:nf=-45"   # 轻度降噪：只压底噪，不动人声
DIG = dict(zip("0123456789", "零一二三四五六七八九"))
PROMPT = "以下是普通话的句子。感知机、权重、神经元、零点六、一点二。"


def decode(path, sr, af=None):
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(path)] + (["-af", af] if af else []) + \
          ["-f", "f32le", "-ac", "1", "-ar", str(sr), "-"]
    return np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, np.float32).copy()


def pinyin(c):
    from pypinyin import lazy_pinyin
    return lazy_pinyin(c)[0]


def fuzzy(p):   # 平翘舌、前后鼻音、n/l 不分：口音或识别误差
    for a, b in (("zh", "z"), ("ch", "c"), ("sh", "s")):
        if p.startswith(a):
            p = b + p[len(a):]
    if p.endswith("ng"):
        p = p[:-1]
    return "l" + p[1:] if p.startswith("n") else p


def tokens(text):
    """文字 → 发音单位：汉字取拼音，数字按读法，连续英文字母算一个词。返回 [(单位, 原文位置)]"""
    out, i = [], 0
    while i < len(text):
        c = text[i]
        if c in DIG:
            out.append((pinyin(DIG[c]), i))
        elif c == "." and 0 < i < len(text) - 1 and text[i - 1].isdigit() and text[i + 1].isdigit():
            out.append(("dian", i))
        elif "\u4e00" <= c <= "\u9fff":
            out.append((pinyin(c), i))
        elif c.isascii() and c.isalpha():
            j = i
            while j < len(text) and text[j].isascii() and text[j].isalpha():
                j += 1
            out.append((text[i:j].lower(), i))
            i = j
            continue
        i += 1
    return out


def transcribe(model, a16, prompt):
    segs, _ = model.transcribe(a16, language="zh", word_timestamps=True, initial_prompt=prompt,
                               condition_on_previous_text=False, vad_filter=False, beam_size=5)
    asr = []   # (单位, 开始, 结束, 原字)
    for s in segs:
        for w in s.words or []:
            tk = tokens(w.word)
            for k, (p, ci) in enumerate(tk):
                t0 = w.start + (w.end - w.start) * k / len(tk)
                t1 = w.start + (w.end - w.start) * (k + 1) / len(tk)
                asr.append((p, float(t0), float(t1), w.word.strip()))
    return asr


def align(script, asr, bounds):
    """全局对齐。script/asr 是发音单位序列；bounds 是句子边界位置（在这些位置上，稿子以外的内容代价很低）。
    返回 (match, pair)：match[i] = 读音相同的 asr 下标或 -1；pair 还包含位置对上但被听成别的字的。
    重念时倾向后一遍（匹配分随 asr 位置略增）。"""
    n, m = len(script), len(asr)
    fz_s, fz_a = [fuzzy(x) for x in script], [fuzzy(x) for x in asr]
    S = np.full((n + 1, m + 1), -1e9)
    P = np.zeros((n + 1, m + 1), np.int8)   # 1 匹配/替换  2 稿子缺  3 录音多
    S[0, 0] = 0
    ins = [0.15 if i in bounds else 0.7 for i in range(n + 1)]
    for j in range(1, m + 1):
        S[0, j], P[0, j] = S[0, j - 1] - ins[0], 3
    for i in range(1, n + 1):
        S[i, 0], P[i, 0] = S[i - 1, 0] - 1.0, 2
        si, fi = script[i - 1], fz_s[i - 1]
        row, prev = S[i], S[i - 1]
        for j in range(1, m + 1):
            sc = (2.0 if si == asr[j - 1] else 1.5 if fi == fz_a[j - 1] else -1.0) + 1e-4 * j
            a, b, c = prev[j - 1] + sc, prev[j] - 1.0, row[j - 1] - ins[i]
            if a >= b and a >= c:
                row[j], P[i, j] = a, 1
            elif c >= b:
                row[j], P[i, j] = c, 3
            else:
                row[j], P[i, j] = b, 2
    match, pair = [-1] * n, [-1] * n
    i, j = n, m
    while i > 0 or j > 0:
        p = P[i, j]
        if p == 1:
            pair[i - 1] = j - 1                      # 位置对上了（字可能被听错）
            if fz_s[i - 1] == fz_a[j - 1]:
                match[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif p == 2:
            i -= 1
        else:
            j -= 1
    return match, pair


def speech_mask(x, sr):
    """10 ms 一帧的有声/无声判断（门限 = 底噪 + 12 dB）"""
    hop = sr // 100
    k = len(x) // hop
    rms = np.sqrt((x[:k * hop].reshape(k, hop) ** 2).mean(1) + 1e-12)
    db = 20 * np.log10(rms)
    thr = max(np.percentile(db, 10) + 12, db.max() - 45)
    m = db > thr
    return np.convolve(m.astype(np.float32), np.ones(5) / 5, "same") > 0.3


def runs_of(mask):
    """有声段列表 [(开始秒, 结束秒)]"""
    out, k, n = [], 0, len(mask)
    while k < n:
        if mask[k]:
            e = k
            while e < n and mask[e]:
                e += 1
            out.append((k / 100, e / 100))
            k = e
        else:
            k += 1
    return out


def snap(runs, t0, t1, lo, hi):
    """句子的真实起止：Whisper 的逐字时间常把句首标早、句尾标晚（贴到相邻句子上），所以按有声段来定。
    lo / hi 是上一句最后一个字、下一句第一个字的内部时刻：跨过它们的有声段属于相邻句子。
    句首 = 第一个「结束于 t0 之后、且完全在 lo 之后」的有声段的开头；句尾对称。
    找不到（两句连着念，中间没有静音）就用 Whisper 的时间。"""
    on = next((a for a, b in runs if b >= t0 - 0.1 and a > lo and a < t1), None)
    off = next((b for a, b in reversed(runs) if a <= t1 + 0.1 and b < hi and b > t0), None)
    on = max(t0, lo) if on is None else on
    off = min(t1, hi) if off is None else off
    return on, max(off, on + 0.05)


def retake(sp, stoks, a16, mask, model, rate):
    """Whisper 会把「念一半又从头重念」的重复部分吞掉，这种句子只是时长异常。
    做法：时长明显偏长的句子，从句内每个停顿之后重新转写一次；如果后半截就是完整的一句，前面的就是废掉的那一遍。"""
    dur = sp["off"] - sp["on"]
    if dur < 1.35 * len(stoks) * rate + 0.4:
        return None
    f0, f1 = int(sp["on"] * 100), int(sp["off"] * 100)
    cands, k = [], f0
    while k < f1:
        if not mask[k]:
            e = k
            while e < f1 and not mask[e]:
                e += 1
            if e - k >= 25 and e < f1:
                cands.append(e / 100)
            k = e
        else:
            k += 1
    for c in reversed(cands):        # 从最靠后的停顿试起：能剪得最多
        clip = a16[int(max(c - 0.08, 0) * 16000): int((sp["off"] + 0.15) * 16000)]
        got = [t[0] for t in transcribe(model, clip, PROMPT)]
        m, _ = align(stoks, got, {0, len(stoks)})
        if sum(j >= 0 for j in m) >= 0.85 * len(stoks):
            return c
    return "long"


def process_scene(sc, path, model, log):
    sents = [s for _, _, s in BT.iter_sentences(sc)]
    stok, bounds, rng = [], {0}, []
    for s in sents:
        tk = [p for p, _ in tokens(s["text"])]
        rng.append((len(stok), len(stok) + len(tk)))
        stok += tk
        bounds.add(len(stok))
    # 提示词只给术语，不能给稿子原文：给了原文，模型会把开头当成「已经念过」而跳过
    a16 = decode(path, 16000)
    asr = transcribe(model, a16, PROMPT)
    x = decode(path, SR, CLEAN)
    mask = speech_mask(x, SR)
    dur = len(x) / SR
    match, pair = align(stok, [a[0] for a in asr], bounds)
    used = set(j for j in pair if j >= 0)
    spans = []
    for (a, b), s in zip(rng, sents):
        js = [j for j in pair[a:b] if j >= 0]
        cov = sum(j >= 0 for j in match[a:b]) / max(1, b - a)
        if not js:
            spans.append(None)
            log["warn"].append(f"{s['id']} 没在录音里找到：{s['text']}")
            continue
        j0, j1 = min(js), max(js)
        cuts, run = [], []          # 句内多出来的内容（重念、口误）：连续 3 个以上就剪掉
        for j in range(j0, j1 + 1):
            if j in used:
                if len(run) >= 3:
                    cuts.append((asr[run[0]][1], asr[run[-1]][2], "".join(dict.fromkeys(asr[k][3] for k in run))))
                run = []
            else:
                run.append(j)
        if cov < 0.7:
            heard = "".join(dict.fromkeys(asr[k][3] for k in range(j0, j1 + 1)))
            log["warn"].append(f"{s['id']} 只对上 {cov:.0%}：稿子「{s['text']}」 听到「{heard}」")
        spans.append({"j0": j0, "j1": j1, "t0": asr[j0][1], "t1": asr[j1][2], "cuts": cuts, "cov": cov,
                      "in0": max(asr[j0][2] - 0.05, asr[j0][1]), "w0": asr[j0][2] - asr[j0][1],
                      "in1": min(asr[j1][1] + 0.05, asr[j1][2]), "w1": asr[j1][2] - asr[j1][1]})
    # 句子边界吸附到静音；相邻两句之间如果夹着稿子以外的内容，就认为中间被剪过
    prev = None
    have = [sp for sp in spans if sp]
    runs = runs_of(mask)
    for k, sp in enumerate(have):
        lo = have[k - 1]["in1"] if k else -1.0
        hi = have[k + 1]["in0"] if k + 1 < len(have) else dur + 1.0
        sp["on"], sp["off"] = snap(runs, sp["t0"], sp["t1"], lo, hi)
    for sp in spans:
        if not sp:
            continue
        if prev and sp["on"] < prev["off"]:          # 两句的边界互相越过：取中点
            prev["off"] = sp["on"] = (prev["off"] + sp["on"]) / 2
        sp["clean_before"] = bool(prev) and all(j in used for j in range(prev["j1"] + 1, sp["j0"]))
        prev = sp
    # 念一半重念：按句长异常检测
    ok = [(sp["off"] - sp["on"]) / (b - a) for (a, b), sp in zip(rng, spans) if sp and b > a]
    rate = float(np.median(ok)) if ok else 0.25
    for (a, b), s, sp in zip(rng, sents, spans):
        if not sp:
            continue
        r = retake(sp, stok[a:b], a16, mask, model, rate)
        if r == "long":
            log["warn"].append(f"{s['id']} 比正常念法长不少，可能有口误没剪干净，请听一下：{s['text']}")
        elif r:
            log["cut"].append(f"{s['id']} 句首重念，剪掉前一遍 {r - sp['on']:.1f} s：{s['text']}")
            sp["on"], sp["clean_before"] = r, False
    extra = [asr[j] for j in range(len(asr)) if j not in used]
    if extra:
        log["cut"].append(f"{sc['id']} 剪掉稿子以外的内容 {len(extra)} 个字：" + "".join(dict.fromkeys(e[3] for e in extra))[:80])
    return sents, spans, x


def piece(x, t0, t1, cuts, fade_in=True, fade_out=True):
    segs, a = [], t0
    for c0, c1, _ in cuts:
        segs.append((a, c0))
        a = c1
    segs.append((a, t1))
    parts = []
    for k, (u, v) in enumerate(segs):
        y = x[int(max(u, 0) * SR): int(v * SR)].copy()
        n = min(int(FADE * SR), len(y) // 2)
        if n and (fade_in or k > 0):
            y[:n] *= np.linspace(0, 1, n)
        if n and (fade_out or k < len(segs) - 1):
            y[-n:] *= np.linspace(1, 0, n)
        parts.append(y)
    return np.concatenate(parts) if parts else np.zeros(0, np.float32)


def loudnorm(src, dst):
    common = "I=-16:TP=-1.5:LRA=11"
    err = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(src), "-af", f"loudnorm={common}:print_format=json",
                          "-f", "null", "-"], capture_output=True, text=True, check=True).stderr
    m = json.loads(err[err.rindex("{"): err.rindex("}") + 1])
    af = (f"loudnorm={common}:linear=true:measured_I={m['input_i']}:measured_TP={m['input_tp']}"
          f":measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:offset={m['target_offset']},aresample={SR}:resampler=soxr")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-af", af, "-ar", str(SR), "-ac", "1",
                    "-c:a", "pcm_s24le", str(dst)], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rec", default=str(ROOT / "audio" / "rec"))
    ap.add_argument("--out", default=str(ROOT / "audio"))
    ap.add_argument("--model", default="small", help="Whisper 模型：small（默认）或 medium（更准、更慢）")
    args = ap.parse_args()
    rec, out = pathlib.Path(args.rec), pathlib.Path(args.out)
    script = BT.load_script()
    timing = json.loads((ROOT / "script" / "timing.json").read_text(encoding="utf-8"))
    rd = timing["reading"]
    files = {}
    for sc in script["scenes"]:
        c = sorted(p for p in rec.glob(sc["id"] + ".*") if p.suffix.lower() not in (".json", ".txt"))
        if c:
            files[sc["id"]] = c[0]
    if not files:
        print(f"{rec} 里没有 01.* … 08.* 的录音")
        return 1
    from faster_whisper import WhisperModel
    model = WhisperModel(args.model, device="cpu", compute_type="int8")
    log = {"warn": [], "cut": []}
    track, align_out, t = [], {}, 0.0

    def silence(d):
        nonlocal t
        n = int(round(d * SR))
        track.append(np.zeros(n, np.float32))
        t += n / SR

    scenes = script["scenes"]
    for k, sc in enumerate(scenes):
        silence(sc["pre"] if k == 0 else scenes[k - 1]["tail"] + sc["pre"])
        if sc["id"] not in files:      # 没录的段：按字幕阅读时间留白
            first = True
            for pi, si, s in BT.iter_sentences(sc):
                if not first:
                    silence(s.get("gap", rd["gap_para"] if si == 0 else rd["gap_sent"]))
                elif "gap" in s:
                    silence(s["gap"])
                d = sum(BT.read_time(BT.clean_sub(c), rd) for c in BT.chunk_texts(s["text"]))
                align_out[s["id"]] = {"start": BT.r3(t), "end": BT.r3(t + d)}
                silence(d)
                first = False
            continue
        sents, spans, x = process_scene(sc, files[sc["id"]], model, log)
        order = [(s, sp, si) for (pi, si, s), sp in zip(BT.iter_sentences(sc), spans)]
        n = len(order)

        def read_dur(s):
            return sum(BT.read_time(BT.clean_sub(c), rd) for c in BT.chunk_texts(s["text"]))

        # 相邻两句之间：tight = 连着念的，不拆开；否则算出要留多长的停顿
        joint = []
        for i in range(n - 1):
            (s0, a, _), (s1, b, si1) = order[i], order[i + 1]
            default = (BT.GAP_PARA if si1 == 0 else BT.GAP_SENT) + 0.1
            nat = b["on"] - a["off"] if a and b and b["clean_before"] else None
            need = s1.get("gap", 0)
            if nat is not None and nat < 0.12 and need <= MIN_GAP:
                joint.append(("tight", nat))
            else:
                want = default if nat is None else min(max(nat, MIN_GAP), MAX_GAP)
                joint.append(("gap", max(want, need), nat))
        if "gap" in order[0][0]:
            silence(order[0][0]["gap"])
        trail_prev = 0.0
        for i, (s, sp, si) in enumerate(order):
            jp = joint[i - 1] if i else None
            jn = joint[i] if i < n - 1 else None
            if not sp:        # 这句没录到：留出阅读时间，画面照常走
                if jp:
                    silence(max(0.0, jp[1] - trail_prev))
                d = read_dur(s)
                align_out[s["id"]] = {"start": BT.r3(t), "end": BT.r3(t + d)}
                silence(d)
                trail_prev = 0.0
                continue
            if jp and jp[0] == "tight":
                lead = jp[1] / 2
            else:
                nat = jp[2] if jp else None
                lead = LEAD if nat is None else min(LEAD, max(nat, 0) / 2)
                if jp:
                    silence(max(0.0, jp[1] - trail_prev - lead))
            if jn and jn[0] == "tight":
                trail = jn[1] / 2
            else:
                nat = jn[2] if jn else None
                trail = TRAIL if nat is None else min(TRAIL, max(nat, 0) / 2)
            y = piece(x, sp["on"] - lead, sp["off"] + trail, sp["cuts"],
                      fade_in=not (jp and jp[0] == "tight"), fade_out=not (jn and jn[0] == "tight"))
            align_out[s["id"]] = {"start": BT.r3(t + lead), "end": BT.r3(t + len(y) / SR - trail)}
            track.append(y)
            t += len(y) / SR
            trail_prev = trail
            for c0, c1, txt in sp["cuts"]:
                log["cut"].append(f"{s['id']} 句内剪掉 {c1 - c0:.1f} s：{txt}")
    silence(scenes[-1]["tail"])
    y = np.concatenate(track)
    out.mkdir(parents=True, exist_ok=True)
    raw = out / "_voice_raw.wav"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-",
                    "-c:a", "pcm_f32le", str(raw)], input=y.astype("<f4").tobytes(), check=True)
    loudnorm(raw, out / "voice.wav")
    raw.unlink()
    (out / "alignment.json").write_text(json.dumps(align_out, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "voice_meta.json").write_text(json.dumps({
        "kind": "human", "source": "分段真人录音，由 tools/voice_from_recording.py 对齐、剪接",
        "segments": sorted(files), "sample_rate": SR}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (out / "rec_report.json").write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"已写出 {out / 'voice.wav'}（{len(y) / SR:.2f} s），录了 {len(files)} 段：{' '.join(sorted(files))}")
    for line in log["cut"]:
        print("  剪：", line)
    for line in log["warn"]:
        print("  ⚠ ", line)
    if not log["warn"]:
        print("  每一句都对上了")
    return 0


if __name__ == "__main__":
    sys.exit(main())
