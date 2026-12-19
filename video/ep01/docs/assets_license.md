# 素材与授权清单

| 素材 | 用途 | 来源 | 授权 | 文件 |
|---|---|---|---|---|
| Noto Sans SC Regular / Medium / Bold | 中文（与思源黑体 Source Han Sans 同源字形） | notofonts/noto-cjk | SIL Open Font License 1.1 | `web/fonts/NotoSansSC-*.subset.woff2`（按用字子集化） |
| Inter Regular / Medium / SemiBold | 英文 | rsms/inter | SIL Open Font License 1.1 | `web/fonts/Inter-*.subset.woff2` |
| JetBrains Mono Regular / Medium | 等宽数字 | JetBrains/JetBrainsMono | SIL Open Font License 1.1 | `web/fonts/JetBrainsMono-*.subset.woff2` |
| KaTeX 0.16.22（含 KaTeX 字体） | 公式排版 | katex npm 包 | MIT（字体 SIL OFL 1.1） | `web/vendor/katex/`（附 LICENSE） |
| 全部图形、动画、数据 | 画面 | 本工程代码生成 | 本工程 | `web/`、`tools/experiment.py` |
| 音乐、音效 | — | 未使用 | — | 当前无授权明确的素材，按委托保持安静 |
| 人声 | — | 待真人录音 | — | `audio/`（尚无文件） |

子集化字体由 `tools/fonts.py` 从上述官方仓库下载后生成，修改画面文字后重新运行即可。OFL 允许子集化与随作品分发，保留字体原名。
如后续加入音乐或音效，请在此表追加：曲名、作者、来源链接、授权类型、使用片段时间码。
