# 素材与授权清单

| 素材 | 用途 | 来源 | 授权 | 文件 |
|---|---|---|---|---|
| Noto Sans SC Regular / Medium / Bold | 中文（与思源黑体 Source Han Sans 同源字形） | notofonts/noto-cjk | SIL Open Font License 1.1 | `web/fonts/NotoSansSC-*.subset.woff2`（按用字子集化） |
| Inter Regular / Medium / SemiBold | 英文 | rsms/inter | SIL Open Font License 1.1 | `web/fonts/Inter-*.subset.woff2` |
| JetBrains Mono Regular / Medium | 等宽数字 | JetBrains/JetBrainsMono | SIL Open Font License 1.1 | `web/fonts/JetBrainsMono-*.subset.woff2` |
| KaTeX 0.16.22（含 KaTeX 字体） | 公式排版 | katex npm 包 | MIT（字体 SIL OFL 1.1） | `web/vendor/katex/`（附 LICENSE） |
| 全部图形、动画、数据 | 画面 | 本工程代码生成 | 本工程 | `web/`、`tools/experiment.py` |
| 背景音乐（原创合成） | 全片铺底 | 本工程 `tools/bgm.py` 用正弦波逐音合成：慢速和弦铺底 + 稀疏轻音，固定随机种子；不含任何采样、音色库、循环素材或第三方旋律 | 本工程原创 | `audio/bgm.wav` 由 `tools/bgm.py` 生成（不进版本库，可重复生成），成片音轨只有它：响度归一到 -18 LUFS 写成 `audio/_mix.wav` |
| 音效 | — | 未使用 | — | — |
| 合成语音（仅用于字幕计时） | 给每句字幕定时长 | Kokoro-82M-v1.1-zh（hexgrad），音色 zm_011 | 模型 Apache-2.0 | 不进入成片：只用 `audio/alignment.json` 的逐句时间 |
| 语音识别（仅用于自检） | 检查读音 | faster-whisper（Whisper small / medium 权重） | MIT | 不进入成片 |

子集化字体由 `tools/fonts.py` 从上述官方仓库下载后生成，修改画面文字后重新运行即可。OFL 允许子集化与随作品分发，保留字体原名。
如后续加入第三方音乐或音效，请在此表追加：曲名、作者、来源链接、授权类型、使用片段时间码。

成片无旁白（`script/timing.json` 的 `narration_in_mix: false`），画面和简介都不再有 AI 合成语音标注。
