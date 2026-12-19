# 如何尝试构造一个神经网络 · 制作工程

口播稿以 `script/EP01-1218-voiceover.md` 为准（唯一来源）。画面是确定性的数学动画：每一帧只由帧号决定，同一份源码在任何机器上都渲染出同样的画面。

## 一键命令

```bash
./make.sh check      # 数学断言 → 生成时间线/字幕/提词稿 → 字体子集 → 文本合规检查 → 整片画面自检
./make.sh stills     # 3 张关键帧 + 3 张封面（3840×2160 PNG）
./make.sh preview    # 前 60 秒样片（1920×1080 60 fps，带暂定字幕）
./make.sh precut     # 全片无旁白预剪（1920×1080 60 fps，带暂定字幕）
./make.sh clean      # 全片纯画面版（无字幕）
AUDIO=audio/_mix.wav ./make.sh final4k   # 3840×2160 60 fps 成片（替换音轨后）
```

交互预览：用浏览器直接打开 `web/index.html`。空格播放，←/→ 跳 1 秒，`,` `.` 逐帧，数字 1–8 跳到对应段落，右下角可开关字幕。地址参数：`?t=120` 从 120 秒开始，`&subs=0` 关字幕，`&audio=audio/_mix.wav` 同步试听录音。

单独渲染一段：`node render/render.mjs --out out/clip.mp4 --from seg06 --to seg07`，即第 06 段开头到第 07 段结尾（`--from`/`--to` 也接受秒数）。

单帧：`node render/stills.mjs out/look "07~往哪里走~1.5"`，意思是第 07 段里「往哪里走」那句开始后 1.5 秒。也可以写成 `07@12.5`（段内秒数）或直接写全片秒数。

## 依赖

| 依赖 | 已验证版本 | 说明 |
|---|---|---|
| Node.js | 22 | 运行渲染脚本 |
| Playwright + Chromium | 1.63 | 截帧。新机器上：`npm install` 后执行 `npx playwright install chromium` |
| FFmpeg | 6.1 | 编码 H.264、拼接、静音检测、音轨拼接 |
| Python | 3.10+ | 时间线、实验、检查脚本 |
| fontTools + brotli | 4.69 | 仅在改动画面文字、需要重新子集化字体时用到 |

KaTeX 0.16.22 已随工程放在 `web/vendor/katex`，渲染时不联网。

## 字体

- 中文：Noto Sans SC（与思源黑体同源字形）
- 英文：Inter
- 数字与代码：JetBrains Mono
- 公式：KaTeX 自带字体

`tools/fonts.py` 会把字体子集化到画面实际用到的字（输出到 `web/fonts/*.subset.woff2`）。如果有中文字形缺失，构建会直接报错。原始字体缓存在 `.cache/fonts`，不进版本库。

改动画面中的中文后要重新运行 `./make.sh check`，否则新字会用回退字体显示。

## 目录

```
script/   EP01-1218-voiceover.md（口播稿原文）、timing.json（停顿参数）
tools/    experiment.py（精确分数实验与断言）、build_timeline.py、assemble_audio.py、fonts.py、check_text.py
web/      engine.js（帧渲染引擎）、scenes/（八段动画）、cover.*（封面）、gen/（生成的时间线与实验数据）
render/   render.mjs（并行渲染 MP4）、stills.mjs（单帧 PNG）、check_frames.mjs（画面自检）
docs/     voiceover.md/.txt（提词稿）、storyboard.md（导演分镜）、draft.srt、timeline.json、bilibili.md、assets_license.md
data/     experiment.json（实验输出，可复现）
out/      渲染结果（MP4 不进版本库）
audio/    放真人录音的地方
```

## 动画如何跟随口播

每段动画都挂在口播稿的句子上，而不是写死的秒数。例如 `K.f('还差零点六')` 表示「这句话里这几个字开始的时刻」。时间线换成真人录音以后，所有动画会自动移动到新的锚点。

没有录音时，时间线按估算生成：每秒 4.7 个字，再加上标点停顿和 `script/timing.json` 里设定的额外停顿。`docs/timeline.json` 里的 `provisional: true` 表示这是暂定节奏。

## 换成真人录音

建议录成 WAV，48 kHz、24-bit、单声道。以下两种方式任选其一。

**方式 A：分段录音（最简单）**

1. 把八段分别存成 `audio/01.wav … audio/08.wav`，编号与口播稿的段落编号一致。
2. 运行：

   ```bash
   python3 tools/build_timeline.py
   python3 tools/assemble_audio.py
   ./make.sh check
   node render/render.mjs --out out/ep01_1080p60.mp4 --audio audio/_mix.wav
   ```

段内的句子时间先按字数比例分配，再吸附到录音中检测到的停顿。

**方式 B：整轨录音 + 逐句对齐（最精确）**

1. 整轨存成 `audio/voice.wav`。
2. 用转写或对齐工具（例如 WhisperX、Montreal Forced Aligner、aeneas）得到每句的起止秒数，写成 `audio/alignment.json`：

   ```json
   { "01.1": {"start": 1.20, "end": 3.05}, "01.2": {"start": 3.40, "end": 6.10} }
   ```

   句子编号与 `docs/timeline.json` 里各句的 `id` 一一对应。
3. 运行与方式 A 相同的命令。

**两种方式共同的约定**

- 录音不变速、不删停顿。
- 片长跟着录音走，字幕和动画锚点会一起移动。
- `tools/assemble_audio.py` 只做定位和补静音，不改变任何音频片段的时长。

## 检查

- `tools/experiment.py`：用 `fractions.Fraction` 精确验证片中出现的每一个数。其中包含修订说明给出的校验代码原文，并且附加验证：
  - η = 1/5 只对 (1, 2) 恰好一步到位，(1, 1) 不能一步到位；
  - 交换输入后的预测为 2.4，误差为 0.6；
  - 联立解 (1, 1) 唯一；
  - 两组权重之间的距离平方为 1/5。
- `tools/check_text.py`：
  - 标题与简介首行的位置规则；
  - 禁用的人设词；
  - 画面代码中不出现绿色；
  - 没有机器绝对路径；
  - 提词稿与口播稿逐字一致；
  - 字幕不超过两行；
  - MP4 元数据中不含个人信息。
- `render/check_frames.mjs`：按 0.25 秒采样整片，检查：
  - KaTeX 报错；
  - 文字越出安全区；
  - 可见文字互相重叠；
  - 字幕越界；
  - 首尾帧和段落交界处出现黑帧。

  它不检查文字与线条的遮挡，这一项靠关键帧和逐段缩略图人工复核。

## 当前状态

**已完成并经过检查**

- 三张关键帧：`out/keyframes/`，3840×2160。
- 三种封面：`out/covers/`，3840×2160，另附 320×180 小图核对。
- 全片无旁白预剪：1080p60，带暂定字幕。
- 前 60 秒样片。
- 参数平面（联立求解）片段。
- 完整源码与上面列出的检查脚本。

**代码已就绪、尚未渲染**

- 4K 成片：`./make.sh final4k`。在当前机器上约需全片 1080p 渲染时间的 4 倍。
- 纯画面版：`./make.sh clean`。

**缺失或待定**

- 真人录音：节奏与片长目前都是暂定的。
- 音乐与音效：没有授权明确的素材，目前保持无声。
- 手稿照片：按修订说明不出现在画面中。
- 简介正文：`docs/bilibili.md`，首行固定，正文是草稿，待确认。
