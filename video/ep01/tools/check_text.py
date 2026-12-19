#!/usr/bin/env python3
"""文本与合规检查（非零退出 = 不通过）：
  1. 标题逐字一致：「如何尝试构造一个神经网络」
  2. 「机器学习思维引导」只出现在简介第一行（docs/bilibili.md），不进画面、字幕、口播
  3. 不出现人设引流 / 身份叙事用语
  4. 画面源码中没有绿色（含墨绿、青绿）
  5. 项目文本中没有本机绝对路径
  6. 口播稿 → 时间线逐句往返一致；字幕不超过两行
  7. 视频文件元数据（若已渲染）只含标题
"""
import colorsys
import json
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
TITLE = "如何尝试构造一个神经网络"
SUBTITLE = "机器学习思维引导"
fails = []


def fail(msg):
    fails.append(msg)
    print("✗", msg)


def ok(msg):
    print("✓", msg)


def text_files():
    skip = ("web/vendor/", "web/fonts/", ".cache/", "node_modules/", "out/")
    for p in ROOT.rglob("*"):
        rel = p.relative_to(ROOT).as_posix()
        if p.is_file() and not rel.startswith(skip) and p.suffix in {".md", ".txt", ".json", ".js", ".mjs", ".py", ".html", ".css", ".srt", ".sh"}:
            yield rel, p.read_text(encoding="utf-8")


files = dict(text_files())

# 1 标题
vo = files["script/EP01-1218-voiceover.md"]
tl = json.loads(files["docs/timeline.json"])
bili = files.get("docs/bilibili.md", "")
m = re.search(r"^## 投稿标题\s*\n+```\n(.+?)\n```", bili, re.M)
titles = {"口播稿首行": vo.splitlines()[0].strip(), "timeline.json": tl["title"], "bilibili.md 投稿标题": m.group(1) if m else None}
for k, v in titles.items():
    if v != TITLE:
        fail(f"标题不一致：{k} = {v!r}")
if all(v == TITLE for v in titles.values()):
    ok("标题三处逐字一致")

# 2 副标题位置
desc = re.search(r"^## 简介\s*\n+```\n(.+?)\n```", bili, re.M | re.S)
if not desc or desc.group(1).splitlines()[0] != SUBTITLE:
    fail("简介第一行必须单独是「机器学习思维引导」")
else:
    ok("简介第一行为「机器学习思维引导」")
leak = [k for k, v in files.items() if SUBTITLE in v and k not in {"docs/bilibili.md", "tools/check_text.py", "README.md", "docs/storyboard.md"}]
if leak:
    fail("副标题出现在简介以外：" + ", ".join(leak))
else:
    ok("副标题未进入画面、字幕、口播或时间线")

# 3 人设与身份叙事
BANNED = ["天才", "逆袭", "挑战大厂", "普通人也能", "初中生", "高中生", "大学生", "小学生", "年级", "我今年", "岁的", "三连", "一键三连", "点赞投币"]
hits = [(k, w) for k, v in files.items() if k != "tools/check_text.py" for w in BANNED if w in v]
if hits:
    fail("出现禁用词：" + ", ".join(f"{k}:{w}" for k, w in hits))
else:
    ok("无人设引流或身份叙事用语")

# 4 绿色
greens = []
for k, v in files.items():
    if not k.startswith("web/") or not k.endswith((".js", ".css", ".html")):
        continue
    for hx in re.findall(r"#([0-9a-fA-F]{6})\b", v):
        r, g, b = (int(hx[i:i + 2], 16) / 255 for i in (0, 2, 4))
        h, l, s = colorsys.rgb_to_hls(r, g, b)
        if s > 0.15 and 0.17 <= h <= 0.5 and l > 0.05:
            greens.append(f"{k}:#{hx}")
    for name in re.findall(r"\b(green|lime|teal|olive|darkgreen|seagreen)\b", v, re.I):
        greens.append(f"{k}:{name}")
if greens:
    fail("画面中出现绿色：" + ", ".join(sorted(set(greens))))
else:
    ok("画面源码无绿色")

# 5 绝对路径
abs_hits = [k for k, v in files.items() if k != "tools/check_text.py" and re.search(r"(/home/\w|/Users/\w|/root/|/tmp/claude|[A-Z]:\\\\)", v)]
if abs_hits:
    fail("出现本机绝对路径：" + ", ".join(abs_hits))
else:
    ok("无本机绝对路径")

# 6 口播往返
paras = {}
cur = None
for ln in vo.splitlines()[1:]:
    ln = ln.strip()
    mm = re.match(r"^(\d\d)[　 ]+(.+)$", ln)
    if mm:
        cur = mm.group(1)
        paras[cur] = []
    elif ln:
        paras[cur].append(ln)
for sc in tl["scenes"]:
    joined = "".join(l["text"] for l in sc["lines"])
    if joined != "".join(paras[sc["id"]]):
        fail(f"段 {sc['id']} 时间线文本与口播稿不一致")
if not any("时间线文本" in f for f in fails):
    ok(f"口播稿 {len(tl['scenes'])} 段、{sum(len(s['lines']) for s in tl['scenes'])} 句与时间线逐字一致")
long_subs = [s["text"] for s in tl["subs"] if s["text"].count("\n") > 1]
if long_subs:
    fail("字幕超过两行：" + "; ".join(long_subs))
else:
    ok(f"{len(tl['subs'])} 条字幕均不超过两行")

# 9. 字幕与画面用字全部在子集字体里（否则浏览器会换用系统字体，字形不统一）
sys.path.insert(0, str(ROOT / "tools"))
import fonts as _fonts  # noqa: E402
gaps = _fonts.coverage_gaps()
if gaps:
    fail("子集字体缺字（运行 python3 tools/fonts.py）：" + "; ".join(f"{k} 缺 {v[:30]}" for k, v in gaps.items()))
else:
    sub_chars = {c for s in tl["subs"] for c in s["text"] if not c.isspace()}
    ok(f"字幕 {len(sub_chars)} 个字与全部画面文字都在子集字体中，字形统一")

# 7 视频元数据
for mp4 in sorted((ROOT / "out").rglob("*.mp4")):
    meta = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format_tags", "-of", "json", str(mp4)], capture_output=True, text=True).stdout
    tags = json.loads(meta or "{}").get("format", {}).get("tags", {})
    extra = {k: v for k, v in tags.items() if k not in {"title", "encoder", "major_brand", "minor_version", "compatible_brands"}}
    if tags.get("title") != TITLE or extra:
        fail(f"{mp4.name} 元数据异常：{tags}")
    else:
        ok(f"{mp4.name} 元数据只含标题与编码器信息")

print()
print("文本检查：" + ("通过" if not fails else f"{len(fails)} 项不通过"))
sys.exit(1 if fails else 0)
