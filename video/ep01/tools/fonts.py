#!/usr/bin/env python3
"""字体：下载（若无缓存）→ 按项目实际用字子集化 → web/fonts/*.subset.woff2，并做缺字检查。

字体（均为 SIL Open Font License 1.1）：
  Noto Sans SC（= 思源黑体 Source Han Sans SC 的同源字形）  Regular / Medium / Bold
  Inter                                                    Regular / Medium / SemiBold
  JetBrains Mono                                           Regular / Medium
修改画面文字后重新运行本脚本即可（render.sh 会自动运行）。
依赖：pip install fonttools brotli
"""
import pathlib
import re
import sys
import urllib.request

from fontTools import subset
from fontTools.ttLib import TTFont

ROOT = pathlib.Path(__file__).resolve().parent.parent
CACHE = ROOT / ".cache" / "fonts"
OUT = ROOT / "web" / "fonts"

NOTO = "https://raw.githubusercontent.com/notofonts/noto-cjk/main/Sans/SubsetOTF/SC/NotoSansSC-{w}.otf"
INTER = "https://raw.githubusercontent.com/rsms/inter/v3.19/docs/font-files/Inter-{w}.woff2"
JB = "https://raw.githubusercontent.com/JetBrains/JetBrainsMono/master/fonts/ttf/JetBrainsMono-{w}.ttf"
SYSTEM = {
    "Inter-Regular": ["/usr/share/fonts/opentype/inter/Inter-Regular.otf"],
    "Inter-Medium": ["/usr/share/fonts/opentype/inter/Inter-Medium.otf"],
    "Inter-SemiBold": ["/usr/share/fonts/opentype/inter/Inter-SemiBold.otf"],
    "JetBrainsMono-Regular": ["/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Regular.ttf"],
    "JetBrainsMono-Medium": ["/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Medium.ttf"],
}
FONTS = (
    [(f"NotoSansSC-{w}", NOTO.format(w=w), ".otf") for w in ("Regular", "Medium", "Bold")]
    + [(f"Inter-{w}", INTER.format(w=w), ".woff2") for w in ("Regular", "Medium", "SemiBold")]
    + [(f"JetBrainsMono-{w}", JB.format(w=w), ".ttf") for w in ("Regular", "Medium")]
)
TEXT_SOURCES = ["web/**/*.js", "web/*.html", "script/*.json", "docs/bilibili.md", "docs/timeline.json"]
SKIP = ["web/vendor", "web/gen/data.js"]


def source_file(name, url, ext):
    for p in SYSTEM.get(name, []):
        if pathlib.Path(p).exists():
            return pathlib.Path(p)
    CACHE.mkdir(parents=True, exist_ok=True)
    dst = CACHE / (name + ext)
    if not dst.exists():
        print("  下载", url)
        urllib.request.urlretrieve(url, dst)
    return dst


def used_chars():
    chars = set()
    for pat in TEXT_SOURCES:
        for p in ROOT.glob(pat):
            rel = p.relative_to(ROOT).as_posix()
            if any(rel.startswith(s) for s in SKIP):
                continue
            chars |= set(p.read_text(encoding="utf-8"))
    chars |= set(chr(c) for c in range(0x20, 0x7F))
    chars |= set("−–—·…“”‘’（）：，。、？！；《》→←↦⇒≠≤≥×÷±°　")
    return {c for c in chars if c.isprintable() or c == "　"}


CJK_RE = re.compile(r"[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]")


def coverage_gaps():
    """已生成的子集字体是否覆盖当前用字：Noto 查中文、全角与 ASCII，Inter / JetBrains Mono 查 ASCII。"""
    chars = {c for c in used_chars() if not c.isspace()}
    gaps = {}
    for name, _, _ in FONTS:
        f = OUT / f"{name}.subset.woff2"
        if not f.exists():
            gaps[name] = "（子集文件不存在）"
            continue
        cmap = TTFont(str(f)).getBestCmap()
        want = {c for c in chars if c.isascii() or (name.startswith("Noto") and CJK_RE.match(c))}
        miss = "".join(sorted(c for c in want if ord(c) not in cmap))
        if miss:
            gaps[name] = miss
    return gaps


def main():
    if "--check" in sys.argv:
        gaps = coverage_gaps()
        for k, v in gaps.items():
            print(f"  ✗ {k} 缺 {len(v)} 字：{v[:60]}")
        sys.exit(1 if gaps else 0)
    OUT.mkdir(parents=True, exist_ok=True)
    chars = used_chars()
    cjk = {c for c in chars if re.match(r"[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]", c)}
    print(f"fonts: {len(chars)} 个字符（其中中文与全角 {len(cjk)} 个）")
    missing_any = False
    for name, url, ext in FONTS:
        src = source_file(name, url, ext)
        font = TTFont(str(src))
        cmap = font.getBestCmap()
        want = chars if name.startswith("Noto") else {c for c in chars if ord(c) < 0x3000}
        missing = sorted(c for c in want if ord(c) not in cmap and not c.isspace() and re.match(r"[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]", c))
        if name.startswith("Noto") and missing:
            print(f"  ✗ {name} 缺字: {''.join(missing)}")
            missing_any = True
        opts = subset.Options()
        opts.flavor = "woff2"
        opts.layout_features = ["*"]
        opts.name_IDs = ["*"]
        opts.notdef_outline = True
        opts.drop_tables += ["DSIG"]
        sub = subset.Subsetter(opts)
        sub.populate(unicodes=[ord(c) for c in want if ord(c) in cmap])
        sub.subset(font)
        dst = OUT / f"{name}.subset.woff2"
        font.flavor = "woff2"
        font.save(str(dst))
        print(f"  {dst.relative_to(ROOT)}  {dst.stat().st_size // 1024} KB")
    if missing_any:
        sys.exit("存在缺字，停止。")


if __name__ == "__main__":
    main()
