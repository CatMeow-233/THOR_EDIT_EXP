# 評審紀錄（設計過程）

本文件記錄 README.md 的設計在對抗式評審中被指出的問題，以及最終版本如何處置。README.md 本身已是處置後的版本，閱讀它不需要本文件；這裡只供追溯。

標籤說明：「致命」= 評審認為不修正則設計不成立；F1–F4、M1–M8 是評審意見的編號，與 README.md 中的符號無關。本紀錄中的 R0–R5 指遞迴判準（README.md 中改稱 Rec0–Rec5），B1–B3 已改為 Est-H／Est-P／Est-D。

## Part A（PLANT-INVERT）

| 批評 | 處置 | 位置 |
|---|---|---|
| placebo 被第二次 reward 賦值覆寫（致命） | 改插在約 1355 行之後；存真值；加單元測試；做完整 run | §2.5 I3 |
| E4 用了不同的題目與樣本（致命） | 改為同題、同樣本，用後驗預測檢查；HIDDEN 需功效 ≥ 80% | §2.2 |
| 訓練路徑下 c2/c3 恆為 0（致命） | probe mode；c3 改用反事實觀察 | §1.2、§2.3 |
| 7B 縮減協定不足以支撐 IDENTIFIED（致命） | 7B 上限改為 CORRELATIONAL CANDIDATE；7B 不報 k* | §2.5 |
| Est-H 只在植入正例上驗證；oracle 是套套邏輯（致命） | 加入未植入 run；分開報告；去套套邏輯的 oracle | §2.4 |
| breakpoint 不只 3 個 | 共 5 個，用 `PYTHONBREAKPOINT=0` | §2.6、§7 |
| `rollout.seed` 會破壞訓練 | 改名 `engine_seed` 並加 assert | §2.6 |
| pass-optim 的 metadata 錯誤 | 記錄來源 index；舊 dump 用啟發式分離 | §2.3、§2.6 |
| 選擇模型設定錯誤 | 兩階段 likelihood；group summary 放在 1199 行之前 | §2.3 |
| replay/resume 保真度 | 單元測試；epoch 迴圈修正；串行佈局 | §2.6、§2.7 |
| l_r 有混淆 | 對比式 Δl_r；entropy 預測試 | §2.3 |
| E2 的比較判準任意 | 寬度參數化，加模擬校準功效 | §2.2 |
| E5 無法滿足 | 共變數化；sampler 偏移平移測試 | §2.2 |
| I2 的漏洞 | lattice 起點；≥5 A/A；部分 deficit；反事實 D1；叢集特徵 | §2.5、§2.3 |
| I1 可能是決定性的 | 先做決定性檢定，必要時放棄 k* | §2.5 |
| 對齊 update 是空操作 | 改為對齊 prompts consumed／tokens | §1.2 |
| ToolMod 違反自身假設 | 答案空間擴大到 9973；軌跡一致性；未植入 run | §2.8 |
| zoo/oracle 不可行；verl 沒有 LoRA | 精確 P(correct)；log 間隔；全參數 | §2.4、§2.7 |
| probe set 只部分無偏 | split-sample 擴及 P_mid/P_pref；13-gram 去污染；10× 上界 | §2.2、§2.3 |
| 算力缺項；功效算錯 | 補上 C_round、instrumented run、V5；修正功效數字 | §2.7 |
| entropy 漏掉被丟的組 | `logprobs=20` | §2.3 |
| 「ref worker 一定會建立」 | **不採用**：此 config 下 ref worker 不會建立（repo 已核對） | §2.6 |
| 引用錯用（2611.02747、2506.15872、2503.20783） | 已改為「候選預測因子」、「反證」、「條件化」 | 全文 |


## Part B（RLWSC-H / RLWSC-S）

| 批評 | 處置 | 位置 |
|---|---|---|
| H：D_W 與 S1 可被操弄（致命） | edit-dropout；S1 改合取；note advantage 錨定 Q_B；D_note 停止條件 | §3.3 |
| H：operator 答案洩漏（致命） | OP/RL/EVAL 題目層級切分；不用參考解 fallback；洩漏探針 | §3.3 |
| H：前綴 credit 漏洞；SE stop 打斷迴圈；Q 算不出來；actor 資料路徑；off-policy 的 L_dec；group filter | 未 fork 的前綴給 0；`is_edit` 分支；在 driver 算 Q；z 作為 tensor key、advantage 設 0；clip 過的 IS；逐區塊 pass | §3.3、§3.10 |
| H：H1 的 null 太弱；「自我」「遞迴」說過頭；R1–R3 功效不足 | 三個新 null；重新定位；遞迴變體與功效要求 | §3.3、§3.7 |
| H：sandbagging 防護受跨 run 變異混淆；安全偏弱；repo 事實錯誤 | 加入 run 內對照；最壞情況搜尋、網路隔離、稽核 1%、預期觸發集合；更正 postproc 與 breakpoint 事實 | §3.3、§3.9、§7 |
| H：commit 路徑沒有寫明；leave-group-out 的 commit credit 幾乎全是噪音；R1–R3 的大小與 MDE 沒有定義 | 補上從 θ_k 重建的 consolidation 候選；改用隨機子集 credit 設計；預先登錄 F_rec、m、MDE 以及每條 stream 的 confirm 配額 | §3.3 階段 4–5 |
| S：Fix 8 中 THOR 修補清單不完整 | 只保留一種機制；edit_opt 有自己的 repeat factor 與 filter；依 prompt_hash 接上標籤；保留 trigger 所需 token；filter 前的 batch 以 token ids dump | §3.10 |
| H：新穎性 delta 說太寬 | WHEN 降為接受 bit；若主張時機，升級非失敗決策點 | §3.3 |
| S：被閘控的東西不是被 commit 的東西（致命） | 閘控上線的 hash | §3.4 |
| S：幾乎從不 commit（致命） | 統一的功效規格、固定代數、harm test 用於重新驗證 | §3.4、§3.7 |
| S：Q 與 FIX-SFT 混淆（致命） | Q_fixFIX/Q_noFIX；R0；依 FIX 驗證率匹配 | §3.4 |
| S：trigger 從未被測試（致命） | Stage II 必備基線；trigger 學習資料化 | §3.4 |
| S：anchor 混淆；record credit；editor gate 錯配；seeds；污染；KL；pilot | 三臂 confirm；bundle-design；與 θ_g 一致的 editor gate；3 seeds 或放棄 R5；MinHash；絕對 κ；TOST pilot（約 700 GPU-h） | §3.4、§3.6 |
| S：新穎性說過頭 | DEFERRED 改稱「排入候選 record」；引用 rebuild-and-gate 的前作；用 STOP 限縮 editor 主張 | §3.1 |
| 引用錯用（2611.27920「只動 MLP」、2502.14565、2601.14532、2503.01307、2611.21885 dt_bias、2509.04259、2611.09382 的 9B、Self-WSP 的範圍、2202.05780、2611.23138） | 已全部依 CLAIM 改寫或不再援引 | 全文 |
| H 原稿引用了只出現在 gap-fill 檢查者附註、沒有 CLAIM 行的論文（TTT-Consolidate、PonderTTT 等） | 不引用；只列名稱，不採數字 | §3.1 |

