#!/usr/bin/env python3
"""原创背景音：完全由本脚本用正弦波合成（不含任何采样、音色库或第三方素材），并与人声混成成片音轨。

  python3 tools/bgm.py            # 生成 audio/bgm.wav 并混出 audio/_mix.wav（make.sh 会优先使用 _mix.wav）
  python3 tools/bgm.py --no-mix   # 只生成 audio/bgm.wav

依据 docs/timeline.json：
  - 每段从头开始一轮和弦进行（约 8 秒换一个和弦），段与段之间交叉淡化；
  - 稀疏的轻音只在和弦音里取，旁白停顿处（含「先猜一下」）稍多，说话时很少；
  - 说话时背景音整体再压低 DUCK_DB（按逐句起止自动避让，不做侧链压缩，结果可复现）。
响度：背景音（未避让时）约 BGM_LUFS；成片人声 + 背景音整体 -16 LUFS，真峰值 ≤ -1.5 dBTP。
只依赖 numpy 与 ffmpeg；随机数种子固定，同一时间线每次生成结果相同。
"""
import argparse
import json
import pathlib
import subprocess
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
SR = 48000
SEED = 20261219
CHORD = 8.0        # 每个和弦的时长（秒）
XFADE = 3.0        # 和弦之间的交叉淡化
BGM_LUFS = -31.0   # 背景音（未避让）的目标响度
DUCK_DB = 9.0      # 说话时再压低
FADE_IN, FADE_OUT = 1.2, 5.0
MUSIC_LUFS = -18.0   # 无旁白时成片音轨的整体响度

# MIDI 音高：低音 + 铺底四个音
CH = {
    "F":   (41, [53, 57, 60, 64]),   # Fmaj7
    "Am":  (45, [57, 60, 64, 67]),   # Am7
    "C":   (48, [55, 60, 64, 71]),   # Cmaj7
    "G":   (43, [55, 59, 62, 64]),   # G6
    "Em":  (40, [55, 59, 62, 64]),   # Em7
    "Dm":  (38, [53, 57, 60, 62]),   # Dm9（无根）
    "Asus": (45, [52, 57, 59, 60]),  # Am(add9)，悬着的开头
}
PROG = [["F", "Am", "C", "G"], ["Am", "F", "C", "Em"], ["Dm", "Am", "F", "G"]]


def hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def env_ar(n, a, r):
    """长度 n 的包络：a 秒淡入、r 秒淡出（正弦形），中间为 1。"""
    e = np.ones(n, np.float32)
    na, nr = min(n, int(a * SR)), min(n, int(r * SR))
    if na:
        e[:na] *= np.sin(np.linspace(0, np.pi / 2, na)) ** 2
    if nr:
        e[-nr:] *= np.cos(np.linspace(0, np.pi / 2, nr)) ** 2
    return e


def pad_chord(name, dur, rng):
    """一个和弦：每个音两层微失谐的正弦（左右各偏一点），少量泛音；低音单独一层。"""
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR
    L = np.zeros(n, np.float64)
    R = np.zeros(n, np.float64)
    bass, notes = CH[name]
    for m in notes:
        f = hz(m)
        for det, pan in ((-4, 0.25), (4, 0.75)):           # ±4 音分
            ff = f * 2 ** (det / 1200)
            ph = rng.uniform(0, 2 * np.pi)
            lfo = 1 + 0.18 * np.sin(2 * np.pi * rng.uniform(0.05, 0.11) * t + rng.uniform(0, 6.28))
            s = (np.sin(2 * np.pi * ff * t + ph) + 0.30 * np.sin(4 * np.pi * ff * t + ph)
                 + 0.08 * np.sin(6 * np.pi * ff * t + ph)) * lfo
            L += s * np.cos(pan * np.pi / 2)
            R += s * np.sin(pan * np.pi / 2)
    b = np.sin(2 * np.pi * hz(bass) * t) * 0.9 + 0.15 * np.sin(4 * np.pi * hz(bass) * t)
    L += b * 0.7
    R += b * 0.7
    e = env_ar(n, 2.5, XFADE)
    return (L * e).astype(np.float32), (R * e).astype(np.float32)


def pluck(m, rng):
    n = int(2.6 * SR)
    t = np.arange(n) / SR
    f = hz(m)
    s = (np.sin(2 * np.pi * f * t) + 0.22 * np.sin(4 * np.pi * f * t) * np.exp(-t * 3)) * np.exp(-t * 1.9)
    s *= env_ar(n, 0.006, 0.3)
    pan = rng.uniform(0.2, 0.8)
    return (s * np.cos(pan * np.pi / 2)).astype(np.float32), (s * np.sin(pan * np.pi / 2)).astype(np.float32)


def speech_mask(tl, n_ctrl, rate):
    m = np.zeros(n_ctrl, np.float32)
    for sc in tl["scenes"]:
        for ln in sc["lines"]:
            i0 = max(0, int((ln["start"] - 0.15) * rate))
            i1 = min(n_ctrl, int((ln["end"] + 0.25) * rate))
            m[i0:i1] = 1
    return m


def duck_gain(tl, n):
    """说话时压低：按 100 Hz 控制率平滑（压下 0.25 s、恢复 0.8 s），再插值到采样率。"""
    rate = 100
    nc = int(n / SR * rate) + 2
    mask = speech_mask(tl, nc, rate)
    g = np.empty(nc, np.float32)
    lo = 10 ** (-DUCK_DB / 20)
    cur = 1.0
    a_dn, a_up = 1 - np.exp(-1 / (0.25 * rate)), 1 - np.exp(-1 / (0.8 * rate))
    for i in range(nc):
        tgt = lo if mask[i] else 1.0
        cur += (tgt - cur) * (a_dn if tgt < cur else a_up)
        g[i] = cur
    return np.interp(np.arange(n) / SR * rate, np.arange(nc), g).astype(np.float32), mask, rate


def synth(tl):
    rng = np.random.default_rng(SEED)
    D = tl["duration"]
    n = int(round(D * SR))
    L = np.zeros(n + int(10 * SR), np.float32)
    R = np.zeros_like(L)

    def add(x0, l, r):
        i0 = int(x0 * SR)
        L[i0:i0 + len(l)] += l
        R[i0:i0 + len(r)] += r

    chords = []   # (start, end, name)
    for k, sc in enumerate(tl["scenes"]):
        s0, s1 = sc["start"], sc["end"]
        if sc["id"] == "00":
            chords.append((s0, s1, "Asus"))
            continue
        prog = PROG[(k - 1) % len(PROG)]
        t, i = s0, 0
        while t < s1 - 0.5:
            e = min(t + CHORD, s1)
            if s1 - e < 3.0:          # 段尾剩余太短就并入最后一个和弦
                e = s1
            chords.append((t, e, prog[i % len(prog)]))
            t, i = e, i + 1
    for t0, t1, name in chords:
        l, r = pad_chord(name, t1 - t0 + XFADE, rng)
        add(t0, l * 0.10, r * 0.10)

    # 稀疏轻音：每 1.5 秒一个格位，停顿处概率高
    _, mask, rate = duck_gain(tl, n)
    slot = 1.5
    for j in range(int(D / slot)):
        t = j * slot + rng.uniform(0, 0.4)
        if t < 2.0 or t > D - 6:
            continue
        speaking = mask[min(len(mask) - 1, int(t * rate))] > 0
        if rng.uniform() > (0.12 if speaking else 0.5):
            continue
        name = next(c[2] for c in chords if c[0] <= t < c[1] + 1e-6) if any(c[0] <= t < c[1] for c in chords) else chords[-1][2]
        m = int(rng.choice(CH[name][1])) + 12 * int(rng.choice([1, 1, 2]))
        l, r = pluck(m, rng)
        add(t, l * 0.05, r * 0.05)

    L, R = L[:n], R[:n]
    e = env_ar(n, FADE_IN, FADE_OUT)
    return np.stack([L * e, R * e], 1)


def ffmpeg_write(x, dst, af):
    p = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "-",
                        "-af", af, "-ar", str(SR), "-c:a", "pcm_s24le", str(dst)], input=x.astype("<f4").tobytes(), check=True)
    return p


def measure(src):
    err = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(src), "-af", "loudnorm=print_format=json",
                          "-f", "null", "-"], capture_output=True, text=True, check=True).stderr
    return json.loads(err[err.rindex("{"): err.rindex("}") + 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-mix", action="store_true")
    ap.add_argument("--force", action="store_true", help="music_in_mix=false 时仍然生成")
    args = ap.parse_args()
    tl = json.loads((ROOT / "docs" / "timeline.json").read_text(encoding="utf-8"))
    timing = json.loads((ROOT / "script" / "timing.json").read_text(encoding="utf-8"))
    if not timing.get("music_in_mix", True) and not args.force:
        # 配乐已关闭（后面另选）
        mix, voice = ROOT / "audio" / "_mix.wav", ROOT / "audio" / "voice.wav"
        if tl.get("narration", True) and voice.exists():
            # 只有人声：转成双声道、补齐到片长（voice.wav 已经是 -16 LUFS）
            dur = f"{tl['duration']:.3f}"
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(voice),
                            "-af", f"aformat=sample_rates={SR}:channel_layouts=mono,pan=stereo|c0=c0|c1=c0,apad=whole_dur={dur}",
                            "-t", dur, "-c:a", "pcm_s24le", str(mix)], check=True)
            print(f"已写出 {mix.relative_to(ROOT)}：只有人声（无配乐），{dur} s")
            return 0
        mix.unlink(missing_ok=True)   # 既无旁白也无配乐：不留下旧的混音
        print("script/timing.json 里 music_in_mix=false：不生成配乐（加 --force 可试听本工具合成的铺底）")
        return 0
    x = synth(tl)
    raw = ROOT / "audio" / "_bgm_raw.wav"
    ffmpeg_write(x, raw, "lowpass=f=3200:p=1,highpass=f=45")
    m = measure(raw)
    gain = BGM_LUFS - float(m["input_i"])
    bgm = ROOT / "audio" / "bgm.wav"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-af", f"volume={gain:.2f}dB",
                    "-c:a", "pcm_s24le", str(bgm)], check=True)
    raw.unlink()
    print(f"已写出 {bgm.relative_to(ROOT)}（{tl['duration']:.2f} s，未避让时约 {BGM_LUFS} LUFS）")
    if args.no_mix:
        return 0

    out = ROOT / "audio" / "_mix.wav"
    dur = f"{tl['duration']:.3f}"
    common = "I=-16:TP=-1.5:LRA=11"
    if not tl.get("narration", True):
        # 成片无旁白：背景音乐就是全部音轨，不避让；整体响度略低于常规人声节目
        mm = measure(bgm)
        af = (f"loudnorm=I={MUSIC_LUFS}:TP=-1.5:LRA=11:linear=true:measured_I={mm['input_i']}:measured_TP={mm['input_tp']}"
              f":measured_LRA={mm['input_lra']}:measured_thresh={mm['input_thresh']}:offset={mm['target_offset']},"
              f"aresample={SR}:resampler=soxr")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(bgm), "-af", af, "-ar", str(SR), "-ac", "2",
                        "-c:a", "pcm_s24le", "-t", dur, str(out)], check=True)
        print(f"已写出 {out.relative_to(ROOT)}：只有背景音乐（无旁白），整体 {MUSIC_LUFS} LUFS")
        return 0

    voice = ROOT / "audio" / "voice.wav"
    if not voice.exists():
        print("没有 audio/voice.wav，跳过混音")
        return 1
    n = int(round(tl["duration"] * SR))
    g, _, _ = duck_gain(tl, n)
    gpath = ROOT / "audio" / "_duck.wav"
    ffmpeg_write(np.stack([g, g], 1), gpath, "anull")
    pre = ROOT / "audio" / "_mix_pre.wav"
    graph = (f"[0:a]aformat=sample_rates={SR}:channel_layouts=mono,pan=stereo|c0=c0|c1=c0,apad=whole_dur={dur}[v];"
             f"[1:a][2:a]amultiply[b];[v][b]amix=inputs=2:normalize=0:duration=first[o]")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(voice), "-i", str(bgm), "-i", str(gpath),
                    "-filter_complex", graph, "-map", "[o]", "-t", dur, "-c:a", "pcm_f32le", str(pre)], check=True)
    mm = measure(pre)
    af = (f"loudnorm={common}:linear=true:measured_I={mm['input_i']}:measured_TP={mm['input_tp']}"
          f":measured_LRA={mm['input_lra']}:measured_thresh={mm['input_thresh']}:offset={mm['target_offset']},"
          f"aresample={SR}:resampler=soxr")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(pre), "-af", af, "-ar", str(SR), "-ac", "2",
                    "-c:a", "pcm_s24le", "-t", dur, str(out)], check=True)
    pre.unlink()
    gpath.unlink()
    print(f"已写出 {out.relative_to(ROOT)}：人声 + 背景音（说话时压低 {DUCK_DB} dB），整体 -16 LUFS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
