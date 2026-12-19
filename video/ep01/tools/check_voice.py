#!/usr/bin/env python3
"""合成配音自检：用语音识别（faster-whisper）逐句转写 audio/voice.wav，与口播稿比对字错率。

  .cache/tts-venv/bin/python tools/check_voice.py [--model small] [--max 0.15]

数字统一成中文读法、去掉标点后比较；英文字母与 hello/world 按小写比较。
识别模型本身也会出错（同音字、把英文听成汉字），所以这里的字错率只用来找明显读错的句子，
超过阈值的句子会列出来，需要人工试听后决定是否在 script/tts_pron.json 里加读音修正。
"""
import argparse
import json
import pathlib
import re
import subprocess
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent


def load16(path, t0, t1):
    b = subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", f"{t0:.3f}", "-to", f"{t1:.3f}", "-i", str(path),
                        "-ar", "16000", "-ac", "1", "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(b, np.float32)


def norm(s):
    import cn2an
    s = re.sub(r"\d+(\.\d+)?", lambda m: cn2an.an2cn(m.group(0)), s)   # 先转数字，再去标点（否则小数点会丢）
    s = re.sub(r"[\s，。？！、,.?!：:；;“”\"'﹐]", "", s)
    return s.lower()


def cer(ref, hyp):
    d = list(range(len(hyp) + 1))
    for i, x in enumerate(ref, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(hyp, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[-1] / max(1, len(ref))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="small")
    ap.add_argument("--max", type=float, default=0.15)
    args = ap.parse_args()
    from faster_whisper import WhisperModel
    asr = WhisperModel(args.model, device="cpu", compute_type="int8")
    tl = json.loads((ROOT / "docs" / "timeline.json").read_text(encoding="utf-8"))
    align = json.loads((ROOT / "audio" / "alignment.json").read_text(encoding="utf-8"))
    voice = ROOT / "audio" / "voice.wav"
    rows, tot_e, tot_n = [], 0.0, 0
    for sc in tl["scenes"]:
        for ln in sc["lines"]:
            a = align[ln["id"]]
            segs, _ = asr.transcribe(load16(voice, a["start"], a["end"]), language="zh", beam_size=5,
                                     initial_prompt="以下是普通话的句子，使用简体中文。")
            hyp = "".join(x.text for x in segs)
            ref = norm(ln["text"])
            e = cer(ref, norm(hyp))
            tot_e += e * len(ref)
            tot_n += len(ref)
            rows.append({"id": ln["id"], "cer": round(e, 3), "text": ln["text"], "heard": hyp.strip()})
            if e > args.max:
                print(f"! {ln['id']}  {e:.2f}\n    稿：{ln['text']}\n    听：{hyp.strip()}", flush=True)
    (ROOT / "audio" / "voice_check.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    bad = [r for r in rows if r["cer"] > args.max]
    print(f"{len(rows)} 句，总字错率 {tot_e / tot_n:.3f}，超过 {args.max} 的 {len(bad)} 句（明细见 audio/voice_check.json）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
