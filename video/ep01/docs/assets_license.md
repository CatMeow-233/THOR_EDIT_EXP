# 素材与授权清单

| 素材 | 用途 | 来源 | 授权 | 文件 |
|---|---|---|---|---|
| Noto Sans SC Regular / Medium / Bold | 中文（与思源黑体 Source Han Sans 同源字形） | notofonts/noto-cjk | SIL Open Font License 1.1 | `web/fonts/NotoSansSC-*.subset.woff2`（按用字子集化） |
| Inter Regular / Medium / SemiBold | 英文 | rsms/inter | SIL Open Font License 1.1 | `web/fonts/Inter-*.subset.woff2` |
| JetBrains Mono Regular / Medium | 等宽数字 | JetBrains/JetBrainsMono | SIL Open Font License 1.1 | `web/fonts/JetBrainsMono-*.subset.woff2` |
| KaTeX 0.16.22（含 KaTeX 字体） | 公式排版 | katex npm 包 | MIT（字体 SIL OFL 1.1） | `web/vendor/katex/`（附 LICENSE） |
| 全部图形、动画、数据 | 画面 | 本工程代码生成 | 本工程 | `web/`、`tools/experiment.py` |
| 音乐、音效 | — | 未使用 | — | 当前无授权明确的素材，按委托保持安静 |
| 旁白（合成语音） | 配音 | Kokoro-82M-v1.1-zh（hexgrad），音色 zm_011；中文语料由龙猫数据授权给模型作者 | 模型 Apache-2.0 | `audio/voice.wav` 由 `tools/tts.py` 生成（不进版本库，可重复生成）；`audio/voice_meta.json` 记录模型、音色、语速 |
| 语音识别（仅用于自检） | 检查读音 | faster-whisper（Whisper small / medium 权重） | MIT | 不进入成片 |

子集化字体由 `tools/fonts.py` 从上述官方仓库下载后生成，修改画面文字后重新运行即可。OFL 允许子集化与随作品分发，保留字体原名。
如后续加入音乐或音效，请在此表追加：曲名、作者、来源链接、授权类型、使用片段时间码。

合成语音按《人工智能生成合成内容标识办法》显式标识：画面片头/片尾标注、简介说明、投稿页创作声明（见 `docs/bilibili.md`）。
