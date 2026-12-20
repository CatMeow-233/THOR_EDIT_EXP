# 如何尝试构造一个神经网络 · 制作工程

口播稿以 `script/EP01-1218-voiceover.md` 为准（唯一来源）。画面是确定性的数学动画：每一帧只由帧号决定，同一份源码在任何机器上都渲染出同样的画面。

## 一键命令

```bash
./make.sh tts        # 合成语音计时（备用，当前未使用，见下文）
./make.sh bgm        # 本工程自带的合成铺底（当前关闭：timing.json 的 music_in_mix=false）
./make.sh check      # 数学断言 → 生成时间线/字幕/提词稿 → 字体子集 → 文本合规检查 → 整片画面自检
./make.sh stills     # 3 张关键帧 + 4 张封面（3840×2160 PNG）
./make.sh preview    # 前 60 秒样片（1920×1080 60 fps）
./make.sh precut     # 全片，带字幕；当前无旁白、无配乐，音轨为静音
./make.sh clean      # 全片纯画面版（无字幕）
./make.sh final4k    # 3840×2160 60 fps 成片（无字幕）
```

交互预览：用浏览器直接打开 `web/index.html`。空格播放，←/→ 跳 1 秒，`,` `.` 逐帧，数字 1–8 跳到对应段落，右下角可开关字幕。地址参数：`?t=120` 从 120 秒开始，`&subs=0` 关字幕，`&audio=路径` 同步试听一条音轨（例如选好的配乐）。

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

**新字会自动处理。** 改动口播稿或画面里的中文以后，`render.mjs`、`stills.mjs`、`check_frames.mjs` 在开始前都会先运行 `tools/fonts.py --check`。如果子集字体没覆盖新用到的字，会自动重新子集化。

这样做是因为：缺的字会被浏览器换成系统字体（本机是文泉驿正黑），同一行字幕里就会出现两种字形。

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

时间线的来源按优先级自动选择：`audio/alignment.json`（逐句时间）> `audio/01.wav…08.wav`（分段录音）> 估算。估算时每秒 4.7 个字，再加上标点停顿和 `script/timing.json` 里设定的额外停顿，`docs/timeline.json` 里会标 `provisional: true`。

## 配乐（当前：没有，后面另选）

成片目前是静音轨：`script/timing.json` 里 `narration_in_mix`（旁白）和 `music_in_mix`（配乐）都是 false。

- 选好配乐以后：`AUDIO=你的音乐文件 ./make.sh precut`，并把曲名、作者、来源、授权写进 `docs/assets_license.md`。
- `tools/bgm.py` 是本工程自带的正弦波合成铺底（原创，无第三方素材），试听后没有采用；把 `music_in_mix` 改为 true 可以重新启用，`python3 tools/bgm.py --force` 可以单独试听。

## 字幕计时（成片无旁白）

成片不含人声，字幕按阅读时间排（`script/timing.json` 里 `"timing": "reading"`）：

- 每条字幕停留 = 0.45 秒 + 字数 ÷ 6（数字和字母按 0.55 字算），不短于 1.5 秒；
- 一句话的时长是它各条字幕之和，动画仍挂在句子上，跟着一起移动；
- 句间留白：同段 0.25 秒，段落之间 0.6 秒；「先猜一下」等停顿沿用 `gaps` 里的设定。

参数都在 `timing.json` 的 `reading` 里，改完运行 `python3 tools/build_timeline.py` 再渲染。

## 合成语音计时（备用，当前未使用）

把 `timing` 去掉后，时间线改用本地合成语音（Kokoro-82M-v1.1-zh，Apache-2.0，音色 `zm_011`）的实际句长，声音本身仍不进入成片（除非把 `narration_in_mix` 改为 true）。`tools/tts.py` 逐句合成：每句去掉首尾静音后，按口播稿同一套停顿规则拼成整轨 `audio/voice.wav`（48 kHz / 24-bit / 单声道，-16 LUFS），同时写出逐句时间 `audio/alignment.json`。所以动画与字幕直接对齐到每一句话，不需要再做语音对齐，也没有任何变速。

环境（一次性）：

```bash
uv venv .cache/tts-venv -p 3.12
VIRTUAL_ENV=.cache/tts-venv uv pip install --extra-index-url https://download.pytorch.org/whl/cpu -r tools/requirements-tts.txt
```

之后：

```bash
./make.sh tts                  # 默认音色
VOICE=zf_006 ./make.sh tts     # 换音色（男声 zm_*，女声 zf_*）
./make.sh check && ./make.sh precut
```

**读音修正：** `script/tts_pron.json`。只改送进模型的文字，字幕不变：
- 多音字：调→tiáo、一行→háng、得→děi、拧→nǐng；
- 06 段两处「差」→chā（用同音字替换）；
- 英文字母与单词的读法；
- 一处加停顿，避免「刚好是三」被听成「刚好十三」。

**读音自检：** `tools/check_voice.py` 用 Whisper 逐句转写，与口播稿比对字错率，超过阈值的句子会列出来。识别模型本身会把同音字写错（乘法→惩罚，权重→全众），所以列出的句子要人工判断。当前版本的情况：
- 全片字错率约 5%；
- small 模型列出的可疑句子都用 medium 模型复核过，余下都是同音字。

**无旁白：** `script/timing.json` 里 `narration_in_mix: false` 时，时间线标为无旁白（`narration: false`），画面不显示 AI 合成语音标注。

`audio/voice.wav` 体积大，不进版本库；用 `./make.sh tts` 重新生成即可（已合成的句子缓存在 `.cache/tts/`）。

## 换成真人录音

**推荐：`./make.sh rec`（手机录音就行，念错可以重念）**

1. 照 `docs/voiceover.md` 念，一段存一个文件，放进 `audio/rec/`，文件名是段号：`01.m4a … 08.m4a`（格式随意，ffmpeg 能读就行）。可以只放一部分段落，没录的段落按阅读时长留白。
2. 念错了不用停：停一下，把那一句从头重念，接着往下。
3. 运行：

   ```bash
   ./make.sh rec        # 转写 → 与口播稿对齐 → 剪掉重念和多余的话 → audio/voice.wav + audio/alignment.json
   ```

   然后把 `script/timing.json` 里的 `narration_in_mix` 改成 `true`，删掉 `"timing": "reading"` 这一行，再 `./make.sh check && ./make.sh precut`。

工具做的事：每句保留原速和句间的自然停顿（限制在 0.18–1.4 秒之间），`timing.json` 里设定的长停顿照常插入；一句话念了多遍时保留最后一遍；整轨降噪并归一到 −16 LUFS。没对上的句子、疑似卡壳的句子列在 `audio/rec_report.json` 里，运行结束时也会打印。句子中间卡住又接着念的情况只提示、不剪，需要重录那一句。

原始录音（`audio/rec/`）不进版本库。

下面两种是不经过转写的手动方式。建议录成 WAV，48 kHz、24-bit、单声道。先删除 `audio/alignment.json`、`audio/voice.wav` 和 `audio/voice_meta.json`（合成配音的产物），再任选其一。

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
  - MP4 元数据中不含个人信息；
  - 字幕与画面用字全部在子集字体中。
- `render/check_frames.mjs`：按 0.25 秒采样整片，检查：
  - KaTeX 报错；
  - 文字越出安全区；
  - 可见文字互相重叠；
  - 字幕越界；
  - 首尾帧和段落交界处出现黑帧；
  - 字形回退：通过 Chrome DevTools 读出每条字幕、每句话中点处每个文字节点实际使用的字体，出现任何系统字体就报错。

  它不检查文字与线条的遮挡，这一项靠关键帧和逐段缩略图人工复核。

## 当前状态

**已完成并经过检查**

- 无旁白、无配乐全片：1080p60，`out/ep01_1080p60_subs.mp4`（字幕 + 画面，静音轨）。
- 字幕：`docs/draft.srt`，按阅读时间计时（全片 506.72 秒）。
- 三张关键帧：`out/keyframes/`，3840×2160。
- 四种封面（A–D，推荐 D）：`out/covers/`，3840×2160，另附 320×180 小图核对。
- 前 47.10 秒样片（第 01 段）：无旁白、无配乐。
- 完整源码与上面列出的检查脚本。

**代码已就绪、尚未渲染**

- 参数平面片段（06 段末到 07 段结束，365.59–443.10 秒）：新节奏下还没重新渲染。
- 4K 成片：`./make.sh final4k`。在当前机器上约需全片 1080p 渲染时间的 4 倍。

**缺失或待定**

- 配乐：还没有，由作者后面自己选；音效未使用。
- 配音：仍在试更自然的合成方案，定下来之前成片不带人声。
- 节奏：字幕已按阅读时间重排，阅读速度是否合适要你看过确认（参数在 `script/timing.json` 的 `reading`）。
- 手稿照片：按修订说明不出现在画面中。
- 简介正文：`docs/bilibili.md`，首行固定，正文是草稿，待确认。
