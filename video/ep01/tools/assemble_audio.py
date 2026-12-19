#!/usr/bin/env python3
"""按 docs/timeline.json 拼出整片人声轨 audio/_mix.wav（48 kHz / 24-bit / 单声道），供 render.mjs --audio 使用。

- 整轨模式（audio/alignment.json + audio/voice.wav）：原样转码，不改时长。
- 分段模式（audio/01.wav … 08.wav）：每段放在时间线给出的 offset 处，段间补静音。
任何模式都不变速、不压缩停顿；末尾补静音到片长。
"""
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent


def main():
    tl = json.loads((ROOT / "docs" / "timeline.json").read_text(encoding="utf-8"))
    audio = tl.get("audio")
    if not audio:
        print("时间线来源为估算，没有录音可拼接。先把录音放进 audio/ 再运行 tools/build_timeline.py。")
        return 1
    out = ROOT / "audio" / "_mix.wav"
    dur = f"{tl['duration']:.3f}"
    fmt = ["-ar", "48000", "-ac", "1", "-c:a", "pcm_s24le"]
    if "file" in audio:
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(ROOT / audio["file"]),
               "-af", f"apad=whole_dur={dur}", "-t", dur, *fmt, str(out)]
    else:
        ins, chains = [], []
        for k, seg in enumerate(audio["segments"]):
            ins += ["-i", str(ROOT / seg["file"])]
            ms = int(round(seg["offset"] * 1000))
            chains.append(f"[{k}:a]aformat=sample_rates=48000:channel_layouts=mono,adelay={ms}:all=1[a{k}]")
        n = len(audio["segments"])
        graph = ";".join(chains) + ";" + "".join(f"[a{k}]" for k in range(n)) + \
            f"amix=inputs={n}:normalize=0:dropout_transition=0,apad=whole_dur={dur}[out]"
        cmd = ["ffmpeg", "-y", "-loglevel", "error", *ins, "-filter_complex", graph, "-map", "[out]", "-t", dur, *fmt, str(out)]
    subprocess.run(cmd, check=True)
    print(f"已写出 {out.relative_to(ROOT)}（{dur} s）。渲染：node render/render.mjs --audio audio/_mix.wav …")
    return 0


if __name__ == "__main__":
    sys.exit(main())
