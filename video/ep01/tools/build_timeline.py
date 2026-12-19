#!/usr/bin/env python3
"""由 script/EP01-1218-voiceover.md（唯一口播稿）+ script/timing.json（节奏参数）生成：
  docs/timeline.json   分段与逐句时间（动画锚点）
  docs/draft.srt       简体中文字幕（每条最多两行，断在语义停顿处）
  docs/voiceover.md    干净提词稿（无时间码、无导演指令、无公式源码）
  docs/voiceover.txt   同上，纯文本
  web/gen/timeline.js  供动画读取（window.TIMELINE）

计时来源（自动选择，优先级从高到低）：
  1. audio/alignment.json        逐句时间（整轨 audio/voice.wav 的绝对秒数）
  2. audio/01.wav … 08.wav      分段录音：段内按字数比例分配，并吸附到检测到的静音
  3. 估算                          无录音时按 4.7 字/秒 + 标点停顿估算（暂定节奏）
script/timing.json 里 "timing": "reading" 时不看录音，按字幕阅读时间排（成片无旁白时用）：
  每条字幕停留 = 基础 + 字数 / 阅读速度，且不短于下限
"""
import json
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
FPS = 60
RATE = 4.7            # 估算语速：加权字数 / 秒（平静叙述）
GAP_SENT = 0.32       # 同段两句之间
GAP_PARA = 0.7        # 段落之间
SENT_TAIL = 0.12

CJK = re.compile(r"[\u4e00-\u9fff]")


def weight(ch):
    if CJK.match(ch):
        return 1.0
    if ch in "，、；：":
        return 0.7
    if ch in "。？！":
        return 1.0
    if ch.isascii() and ch.isalnum():
        return 0.45
    return 0.0


def units(text):
    return sum(weight(c) for c in text)


def est_duration(text):
    return units(text) / RATE + SENT_TAIL


def r3(x):
    return round(x + 1e-9, 3)


VOICEOVER = "EP01-1218-voiceover.md"
HEAD = re.compile(r"^(\d\d)[　 ]+(.+)$")


def split_sentences(par):
    out = re.findall(r"[^。？！]+[。？！]?", par)
    return [x.strip() for x in out if x.strip()]


def load_script():
    """解析口播稿：首行标题；「01　标题」为段落标题（不念）；空行分隔自然段；句子 = 动画锚点"""
    lines = (ROOT / "script" / VOICEOVER).read_text(encoding="utf-8").splitlines()
    timing = json.loads((ROOT / "script" / "timing.json").read_text(encoding="utf-8"))
    title = lines[0].strip()
    scenes, cur = [], None
    for ln in lines[1:]:
        ln = ln.strip()
        if not ln:
            continue
        m = HEAD.match(ln)
        if m:
            seg = timing["segments"].get(m.group(1), {})
            cur = {"id": m.group(1), "name": m.group(2), "pre": seg.get("pre", 1.0), "tail": seg.get("tail", 1.5), "paragraphs": []}
            scenes.append(cur)
            continue
        para = []
        for t in split_sentences(ln):
            k = sum(len(p) for p in cur["paragraphs"]) + len(para) + 1
            s = {"id": f"{cur['id']}.{k}", "text": t}
            if s["id"] in timing.get("gaps_by_id", {}):      # 按句号编号：同一句在不同段出现时用
                s["gap"] = timing["gaps_by_id"][s["id"]]
            elif t in timing["gaps"]:
                s["gap"] = timing["gaps"][t]
            para.append(s)
        cur["paragraphs"].append(para)
    used = {s["text"] for sc in scenes for p in sc["paragraphs"] for s in p}
    for g in timing["gaps"]:
        assert g in used, f"timing.json 中的句子不在口播稿里：{g}"
    ids = {s["id"] for sc in scenes for p in sc["paragraphs"] for s in p}
    for g in timing.get("gaps_by_id", {}):
        assert g in ids, f"timing.json 的 gaps_by_id 中的编号不存在：{g}"
    return {"title": title, "scenes": scenes}


def iter_sentences(sc):
    for pi, para in enumerate(sc["paragraphs"]):
        for si, s in enumerate(para):
            yield pi, si, s


# ------------------------------------------------------------------ 估算
def layout_estimated(script):
    t = 0.0
    scenes = []
    for sc in script["scenes"]:
        start = t
        t += sc.get("pre", 0.8)
        lines = []
        for pi, si, s in iter_sentences(sc):
            if lines:
                t += s.get("gap", GAP_PARA if si == 0 else GAP_SENT)
            elif "gap" in s:
                t += s["gap"]
            d = est_duration(s["text"])
            lines.append({"id": s["id"], "para": pi + 1, "text": s["text"], "start": r3(t), "end": r3(t + d)})
            t += d
        t += sc.get("tail", 1.0)
        t = round(t * FPS) / FPS
        scenes.append({"id": sc["id"], "name": sc["name"], "start": r3(start), "end": r3(t), "lines": lines})
    return scenes, "estimated"


# ------------------------------------------------------------------ 按阅读时间（无旁白）
def read_time(txt, rd):
    return max(rd["min"], rd["base"] + cjk_len(txt) / rd["cps"])


def chunk_texts(text):
    clauses = split_clauses(text)
    chunks, cur = [], ""
    for c in clauses:
        if cur and cjk_len(cur + c) > MAX_LINE:
            chunks.append(cur)
            cur = c
        else:
            cur += c
    if cur:
        chunks.append(cur)
    return chunks


def layout_reading(script, rd):
    """每句时长 = 它各条字幕的阅读时间之和；句间留白沿用 timing.json 的停顿（先猜一下等）"""
    t = 0.0
    scenes = []
    for sc in script["scenes"]:
        start = t
        t += sc.get("pre", 0.8)
        lines = []
        for pi, si, s in iter_sentences(sc):
            if lines:
                t += s.get("gap", rd["gap_para"] if si == 0 else rd["gap_sent"])
            elif "gap" in s:
                t += s["gap"]
            ws = [read_time(clean_sub(c), rd) for c in chunk_texts(s["text"])]
            d = sum(ws)
            lines.append({"id": s["id"], "para": pi + 1, "text": s["text"], "start": r3(t), "end": r3(t + d), "w": ws})
            t += d
        t += sc.get("tail", 1.0)
        t = round(t * FPS) / FPS
        scenes.append({"id": sc["id"], "name": sc["name"], "start": r3(start), "end": r3(t), "lines": lines})
    return scenes, "reading"


# ------------------------------------------------------------------ 整轨 + 逐句对齐
def layout_alignment(script, align):
    scenes = []
    prev_end = 0.0
    for k, sc in enumerate(script["scenes"]):
        lines = []
        for pi, si, s in iter_sentences(sc):
            a = align[s["id"]]
            lines.append({"id": s["id"], "para": pi + 1, "text": s["text"], "start": r3(a["start"]), "end": r3(a["end"])})
        scenes.append({"id": sc["id"], "name": sc["name"], "lines": lines,
                       "pre": sc.get("pre", 0.8), "tail": sc.get("tail", 1.0)})
    for k, sc in enumerate(scenes):
        first = sc["lines"][0]["start"]
        sc["start"] = 0.0 if k == 0 else None
        if k > 0:
            prev = scenes[k - 1]
            lo = prev["lines"][-1]["end"]
            want = first - sc["pre"]
            # 两段之间：优先保证上一段的收尾停留，其次本段的起始留白
            sc["start"] = r3(max(lo + min(prev["tail"], (first - lo) / 2), min(want, first - 0.2)))
            prev["end"] = sc["start"]
    scenes[-1]["end"] = r3(scenes[-1]["lines"][-1]["end"] + scenes[-1]["tail"])
    for sc in scenes:
        sc.pop("pre"), sc.pop("tail")
    return scenes, "alignment"


# ------------------------------------------------------------------ 分段录音
def wav_duration(p):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)],
                         capture_output=True, text=True, check=True).stdout
    return float(out.strip())


def silences(p, noise="-38dB", dmin=0.22):
    err = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(p), "-af", f"silencedetect=n={noise}:d={dmin}",
                          "-f", "null", "-"], capture_output=True, text=True).stderr
    st = [float(x) for x in re.findall(r"silence_start: ([\d.]+)", err)]
    en = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", err)]
    return list(zip(st, en + [None] * (len(st) - len(en))))


def layout_scene_wavs(script, wavdir):
    t = 0.0
    scenes = []
    for sc in script["scenes"]:
        p = wavdir / f"{sc['id']}.wav"
        dur = wav_duration(p)
        sil = silences(p)
        speech0 = sil[0][1] if sil and sil[0][0] < 0.05 and sil[0][1] else 0.0
        speech1 = sil[-1][0] if sil and (sil[-1][1] is None or sil[-1][1] >= dur - 0.05) else dur
        sents = [s for _, _, s in iter_sentences(sc)]
        est = [est_duration(s["text"]) for s in sents]
        gaps = [0.0] + [s.get("gap", GAP_SENT) for s in sents[1:]]
        total = sum(est) + sum(gaps)
        scale = (speech1 - speech0) / total
        mids = [(a + b) / 2 for a, b in sil if b is not None]
        pre = sc.get("pre", 0.8)
        lines, cur = [], speech0
        for i, (s, d, g) in enumerate(zip(sents, est, gaps)):
            cur += g * scale
            st = cur
            if i > 0 and mids:  # 吸附到最近的静音中点（±0.8 s）
                near = min(mids, key=lambda m: abs(m - st))
                if abs(near - st) < 0.8:
                    st = near
            cur = st + d * scale
            pi = next(pi for pi, _, x in iter_sentences(sc) if x["id"] == s["id"])
            lines.append({"id": s["id"], "para": pi + 1, "text": s["text"], "start": st, "end": cur})
        for i in range(len(lines) - 1):
            lines[i]["end"] = min(lines[i]["end"], lines[i + 1]["start"])
        for ln in lines:
            ln["start"], ln["end"] = r3(t + pre + ln["start"]), r3(t + pre + ln["end"])
        end = t + pre + dur + sc.get("tail", 1.0)
        end = round(end * FPS) / FPS
        scenes.append({"id": sc["id"], "name": sc["name"], "start": r3(t), "end": r3(end),
                       "lines": lines, "audio": {"file": f"audio/{sc['id']}.wav", "offset": r3(t + pre)}})
        t = end
    return scenes, "scene-wavs"


# ------------------------------------------------------------------ 字幕
def split_clauses(text):
    parts = re.findall(r"[^，、；：。？！]+[，、；：。？！]?", text)
    return [p for p in parts if p.strip()]


def clean_sub(s):
    s = s.strip()
    s = re.sub(r"[，、；：。]$", "", s)
    s = re.sub(r"[，、；：。]", " ", s)
    return s.strip()


def cjk_len(s):
    return sum(1 if CJK.match(c) else 0.55 for c in s if not c.isspace())


MAX_LINE = 17


def subtitle_chunks(line):
    chunks = chunk_texts(line["text"])
    ws = line.pop("w", None) or [units(c) for c in chunks]   # 阅读计时：按各条的阅读时间分配
    tot = sum(ws) or 1
    t0, dur = line["start"], line["end"] - line["start"]
    acc, out = 0.0, []
    for c, u in zip(chunks, ws):
        st = t0 + dur * acc / tot
        acc += u
        en = t0 + dur * acc / tot
        txt = clean_sub(c)
        if cjk_len(txt) > MAX_LINE + 4:  # 超长单句：两行，断在中点附近的空格或字间
            mid = len(txt) // 2
            sp = [m.start() for m in re.finditer(" ", txt)]
            cut = min(sp, key=lambda i: abs(i - mid)) if sp else mid
            txt = txt[:cut].strip() + "\n" + txt[cut:].strip()
        out.append({"start": r3(st), "end": r3(en), "text": txt, "line": line["id"]})
    return out


def srt_time(t):
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


# ------------------------------------------------------------------ 主流程
def main():
    script = load_script()
    align = ROOT / "audio" / "alignment.json"
    wavs = [ROOT / "audio" / f"{sc['id']}.wav" for sc in script["scenes"]]
    timing = json.loads((ROOT / "script" / "timing.json").read_text(encoding="utf-8"))
    if timing.get("timing") == "reading":
        scenes, source = layout_reading(script, timing["reading"])
        audio = None
    elif align.exists():
        scenes, source = layout_alignment(script, json.loads(align.read_text(encoding="utf-8")))
        audio = {"file": "audio/voice.wav", "offset": 0.0}
    elif all(p.exists() for p in wavs):
        scenes, source = layout_scene_wavs(script, ROOT / "audio")
        audio = {"segments": [sc["audio"] for sc in scenes]}
    else:
        scenes, source = layout_estimated(script)
        audio = None
    subs = []
    for sc in scenes:
        for ln in sc["lines"]:
            for ch in subtitle_chunks(ln):
                ch["scene"] = sc["id"]
                subs.append(ch)
    # 字幕之间至少留 1 帧，且不越过下一条
    for a, b in zip(subs, subs[1:]):
        a["end"] = r3(min(a["end"], b["start"] - 1 / FPS))
    duration = scenes[-1]["end"]
    meta = ROOT / "audio" / "voice_meta.json"
    voice = json.loads(meta.read_text(encoding="utf-8")).get("kind") if source == "alignment" and meta.exists() else None
    narrated = timing.get("narration_in_mix", True)
    music = timing.get("music_in_mix", True)
    if not narrated:   # 成片不含旁白：合成配音只用来计时，画面不再标注 AI 合成语音
        voice, audio = None, None
    tl = {
        "title": script["title"], "fps": FPS, "width": 1920, "height": 1080,
        "source": source, "provisional": source == "estimated",
        "narration": bool(narrated),
        "music": bool(music),
        "note": (("成片无旁白：字幕按阅读时间计时" if source == "reading" else
                  "成片无旁白：字幕沿用合成配音的逐句时间") + ("，音轨只有背景音乐" if music else "，暂无配乐（静音轨）") if not narrated else
                 "由合成配音逐句计时" if voice == "synthetic" else
                 "无录音：字幕与锚点为按字数估算的暂定节奏" if source == "estimated" else "由真人录音计时"),
        "voice": voice or ("human" if audio else None),
        "duration": r3(duration), "frames": int(round(duration * FPS)),
        "audio": audio, "scenes": scenes, "subs": subs,
    }
    docs = ROOT / "docs"
    docs.mkdir(exist_ok=True)
    (docs / "timeline.json").write_text(json.dumps(tl, ensure_ascii=False, indent=1), encoding="utf-8")
    (ROOT / "web" / "gen").mkdir(parents=True, exist_ok=True)
    (ROOT / "web" / "gen" / "timeline.js").write_text(
        "// 由 tools/build_timeline.py 生成，请勿手改\nwindow.TIMELINE = " + json.dumps(tl, ensure_ascii=False) + ";\n",
        encoding="utf-8")
    # SRT
    srt = []
    for i, s in enumerate(subs, 1):
        srt += [str(i), f"{srt_time(s['start'])} --> {srt_time(s['end'])}", s["text"], ""]
    (docs / "draft.srt").write_text("\n".join(srt), encoding="utf-8")
    # 提词稿
    md = [f"# {script['title']}", "", "口播提词稿。段落编号在左侧，换行处可换气。", ""]
    txt = [script["title"], ""]
    for sc in script["scenes"]:
        md += [f"## {sc['id']}　{sc['name']}", ""]
        txt += [f"{sc['id']}　{sc['name']}", ""]
        for pi, para in enumerate(sc["paragraphs"], 1):
            body = []
            for s in para:
                if s.get("gap", 0) >= 1.2 and body:
                    body.append("")
                body.append(s["text"])
            tag = f"`{sc['id']}-{pi}`"
            lines = [f"{tag}　{body[0]}"] + [("　　　　 " + b) if b else "" for b in body[1:]]
            md += ["  \n".join(lines), ""]
            txt += [f"{sc['id']}-{pi}  " + body[0]] + [("        " + b) if b else "" for b in body[1:]] + [""]
    (docs / "voiceover.md").write_text("\n".join(md), encoding="utf-8")
    (docs / "voiceover.txt").write_text("\n".join(txt), encoding="utf-8")
    print(f"timeline: source={source} duration={duration:.2f}s frames={tl['frames']} subs={len(subs)}")
    for sc in scenes:
        print(f"  {sc['id']} {sc['start']:7.2f} – {sc['end']:7.2f}  ({sc['end'] - sc['start']:5.1f}s)  {sc['name']}")


if __name__ == "__main__":
    sys.exit(main())
