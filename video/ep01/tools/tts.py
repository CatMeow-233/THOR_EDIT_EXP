#!/usr/bin/env python3
"""合成配音：逐句合成口播稿，拼成整轨 audio/voice.wav，并写出逐句对齐 audio/alignment.json。

模型：Kokoro-82M-v1.1-zh（Apache-2.0，本地 CPU 推理）。在 tools/requirements-tts.txt 所述环境里运行：
  .cache/tts-venv/bin/python tools/tts.py                 # 全片，默认音色
  .cache/tts-venv/bin/python tools/tts.py --voice zf_006  # 换音色
  .cache/tts-venv/bin/python tools/tts.py --only 01 --out <目录>   # 只合成一段试听

做法：
  - 每句单独合成，去掉首尾静音后按口播稿的停顿规则排布（与估算时间线同一套 gap / pre / tail）。
  - 句子的起止时刻在拼接时就已确定，直接写进 alignment.json，不需要再做语音对齐。
  - 不对音频做变速；语速只由模型的 speed 参数决定（默认 1.0）。
  - 读音修正见 script/tts_pron.json，只改送进模型的文字，字幕不变。
  - 输出 48 kHz / 24-bit / 单声道，响度 -16 LUFS，真峰值 ≤ -1.5 dBTP。
"""
import argparse
import hashlib
import json
import pathlib
import subprocess
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import build_timeline as BT  # noqa: E402

ROOT = BT.ROOT
SR = 24000
REPO = "hexgrad/Kokoro-82M-v1.1-zh"
DEFAULT_VOICE = "zm_011"
GAP_PAD = 0.10   # 合成语音句间略留得比估算宽一点，听感更从容


def load_pron():
    return json.loads((ROOT / "script" / "tts_pron.json").read_text(encoding="utf-8"))


def make_pipeline(pron):
    import torch
    from kokoro import KModel, KPipeline
    from pypinyin import load_phrases_dict, load_single_dict
    torch.set_num_threads(max(1, torch.get_num_threads()))
    eng = pron["english"]

    def en_callable(t):
        t = t.strip()
        if t not in eng:
            raise KeyError(f"口播稿里出现了未登记读音的英文：{t!r}（请在 script/tts_pron.json 的 english 中补上）")
        return eng[t]

    model = KModel(repo_id=REPO).eval()
    pipe = KPipeline(lang_code="z", repo_id=REPO, model=model, en_callable=en_callable)
    # 须在模型自带词典加载之后覆盖
    load_single_dict({ord(c): py for c, py in pron["chars"].items()})
    load_phrases_dict({w: [[s] for s in py.split()] for w, py in pron["phrases"].items()})
    import jieba
    for w in pron.get("words", []):
        jieba.add_word(w, freq=2_000_000, tag="v")
    return pipe


def tts_text(sid, text, pron):
    for a, b in pron["sentence"].get(sid, []):
        assert a in text, f"{sid} 的读音替换「{a}」不在句中"
        text = text.replace(a, b)
    return text


def trim(a, pad0=0.04, pad1=0.08):
    """去掉首尾静音：10 ms 窗能量低于峰值 -45 dB 视为静音。"""
    w = int(SR * 0.01)
    n = len(a) // w
    e = np.sqrt(np.mean(a[: n * w].reshape(n, w) ** 2, axis=1) + 1e-12)
    db = 20 * np.log10(e)
    on = np.where(db > db.max() - 45)[0]
    i0 = max(0, on[0] * w - int(pad0 * SR))
    i1 = min(len(a), (on[-1] + 1) * w + int(pad1 * SR))
    return a[i0:i1]


def synth(pipe, text, voice, speed, cache):
    key = hashlib.sha1(f"{REPO}|{voice}|{speed}|{text}".encode()).hexdigest()[:16]
    f = cache / f"{key}.wav"
    if f.exists():
        return sf.read(f, dtype="float32")[0]
    import torch
    parts = [r.audio for r in pipe(text, voice=voice, speed=speed)]
    a = trim(torch.cat(parts).numpy().astype(np.float32))
    sf.write(f, a, SR, subtype="FLOAT")
    return a


def loudnorm(src, dst):
    common = "I=-16:TP=-1.5:LRA=11"
    err = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(src), "-af",
                          f"loudnorm={common}:print_format=json", "-f", "null", "-"],
                         capture_output=True, text=True, check=True).stderr
    m = json.loads(err[err.rindex("{"): err.rindex("}") + 1])
    af = (f"loudnorm={common}:linear=true:measured_I={m['input_i']}:measured_TP={m['input_tp']}"
          f":measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:offset={m['target_offset']},"
          "aresample=48000:resampler=soxr")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-af", af,
                    "-ar", "48000", "-ac", "1", "-c:a", "pcm_s24le", str(dst)], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voice", default=DEFAULT_VOICE)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--only", help="只合成某一段，例如 01（试听用，不写 alignment）")
    ap.add_argument("--out", help="输出目录（默认 audio/）")
    args = ap.parse_args()

    script = BT.load_script()
    pron = load_pron()
    pipe = make_pipeline(pron)
    cache = ROOT / ".cache" / "tts" / args.voice
    cache.mkdir(parents=True, exist_ok=True)
    out = pathlib.Path(args.out) if args.out else ROOT / "audio"
    out.mkdir(parents=True, exist_ok=True)

    scenes = [sc for sc in script["scenes"] if not args.only or sc["id"] == args.only]
    chunks, align, t = [], {}, 0.0

    def silence(d):
        nonlocal t
        n = int(round(d * SR))
        chunks.append(np.zeros(n, np.float32))
        t += n / SR

    for k, sc in enumerate(scenes):
        silence(sc["pre"] if k == 0 else scenes[k - 1]["tail"] + sc["pre"])
        first = True
        for pi, si, s in BT.iter_sentences(sc):
            if not first:
                silence(s.get("gap", BT.GAP_PARA if si == 0 else BT.GAP_SENT) + GAP_PAD)
            elif "gap" in s:
                silence(s["gap"])
            first = False
            a = synth(pipe, tts_text(s["id"], s["text"], pron), args.voice, args.speed, cache)
            align[s["id"]] = {"start": round(t, 3), "end": round(t + len(a) / SR, 3)}
            chunks.append(a)
            t += len(a) / SR
            print(f"  {s['id']:>6}  {align[s['id']]['start']:7.2f}  {len(a) / SR:5.2f}s  {s['text']}", flush=True)
    silence(scenes[-1]["tail"])

    raw = out / "_voice_raw.wav"
    sf.write(raw, np.concatenate(chunks), SR, subtype="FLOAT")
    name = f"sample_{args.only}_{args.voice}.wav" if args.only else "voice.wav"
    loudnorm(raw, out / name)
    raw.unlink()
    if not args.only:
        (out / "alignment.json").write_text(json.dumps(align, ensure_ascii=False, indent=1), encoding="utf-8")
        (out / "voice_meta.json").write_text(json.dumps({
            "kind": "synthetic", "model": REPO, "license": "Apache-2.0", "voice": args.voice,
            "speed": args.speed, "duration": round(t, 3), "sentences": len(align),
            "note": "AI 合成语音；逐句合成后按口播稿停顿拼接，未做变速。"}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"已写出 {out / name}（{t:.2f} s，{len(align)} 句，音色 {args.voice}，speed {args.speed}）")


if __name__ == "__main__":
    sys.exit(main())
