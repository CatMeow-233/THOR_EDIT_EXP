# 從訓練後反推「智能湧現時刻」，以及 RLWSC（特殊 token 觸發的黑箱權重自我編輯）：THOR 上的文獻調查與設計提案

> **狀態**：純提案。本環境沒有 GPU、checkpoint、訓練資料或 sandbox，文中沒有任何數字是我們量測的。
>
> **標記**：
> - **【已有證據】**：被引論文的已核對 CLAIM 支持；引用時不會說得比 CLAIM 更強。
> - **【提案/未驗證】**：本文的設計。
> - **【repo 已核對】**：在 `/home/user/THOR_EDIT_EXP`（commit `eeabad0`）讀過程式碼；行號均為約略值。
> - **【估計】**：未量測的數字。
>
> **術語**：「RLWSC」是使用者自創的術語，在所有來源中都找不到。本文採用使用者的定義：以 RL 訓練、由特殊 token 觸發、「全程黑箱」的權重自我編輯。所謂全程黑箱，是指模型不讀也不寫張量，只發出 token，由系統把 token 轉成權重改變。
>
> **引用範圍**：只引用經獨立核對的 95 篇論文（第一輪 76 篇，補充 19 篇）。每項結果都不會說得比核對後的 CLAIM 更強；文獻綜述與核對者的 overclaim 清單衝突時，以後者為準。成稿後全文又經一輪逐句的對抗式引用核查（約 250 項引用，修正 53 處範圍、歸屬或強度問題），並以腳本確認文中每個 arXiv ID 都在核實集合內。完整的已核實文獻表（含每篇的核查狀態與已核實結論原句）見 [references.md](references.md)；設計過程中對抗式評審指出的問題與處置見 [review_log.md](review_log.md)（閱讀本文不需要它）。


### 符號與標籤速查

**共通**

| 符號 | 意義 |
|---|---|
| round（global step） | 一次 rollout（5120 prompts × 16）加 40 次 minibatch update，並存一個 checkpoint；本文的時間軸以 round 計 |
| N_R | 一次 run 的 round 數 |
| τ、F(t) | 湧現 onset（round）；F(t) = P(τ ≤ t) |
| (c, C, R) | 能力、題目叢集、參考支撐 |
| R0／R1／R2 | 參考支撐：SFT cold start／實際初始權重（`global_step_36`）／base Qwen2.5-Math-7B |
| c1–c4 | 能力：新支撐／前綴恢復／依賴回饋的工具使用／自我編輯能力 |
| 里程碑 | M0–M4 屬 Part A，B-M0–B-M4 屬 Part B（§5） |

**Part A**

| 符號 | 意義 |
|---|---|
| P0／P_mid／P_pref／P_ret | 凍結 probe set：零支撐題／R1 通過率在 [0.02, 0.5] 的題（看 sharpening）／從 R1 rollout 擷取一次後凍結的失敗前綴／不用工具的一般保留題 |
| E1–E6 | 「湧現發生在 τ」的預先登錄條件（§2.2） |
| P1–P4 | 否證「存在一個時刻且已被定位」的條件（§2.2） |
| Tier (i-a)／(i-b)／(ii)／(iii) | 量測層級：現有 dump／需 logging patch／checkpoint + probe set／內部訊號 |
| Est-H／Est-P／Est-D | 三個「先訓練網路、再反推」的估計器：zoo 訓練的 hazard 網路／jump-time 先驗的 PFN／Snell 式劑量律（§2.4） |
| V1–V6 | Est-H 的驗證閘 |
| I1–I3、D1–D5 | 介入式辨識協定（replay／滑動 deficit／reward 歸因），以及 deficit 類型 |
| k*、P_k | commitment round；從 checkpoint k 重啟後湧現的機率 |
| F1–F8 | ToolMod toy 實驗的預先登錄否證條件（§2.8） |
| IDENTIFIED／CORRELATIONAL CANDIDATE／VALIDATED ESTIMATE／UNVALIDATED ESTIMATE | 判定標籤（§2.5） |

**Part B**

| 符號 | 意義 |
|---|---|
| SE | 特殊 token `<|self_edit|>` |
| θ_R（H）、θ_0（S） | RLWSC 的起點：THOR 訓練後的 checkpoint。S 路線稱為 founder，每次 commit 都從它重建 |
| θ_k、θ_g | 已事後認證的 checkpoint；S 路線第 g 代的 incumbent |
| O_φ（H）、O（S） | 把 token 轉成權重改變的固定 operator（模型無法觸及） |
| 臂 E／N／B | 在同一決策點 fork：強制觸發並套用 ΔW／同一 note 但 ΔW=0／禁止觸發；Q_E、Q_N、Q_B 為各臂續寫的成功率 |
| D_W、D_note | D_W = Q_E − Q_N − c_e（權重可歸因效果）；D_note = Q_N − Q_B（note 文字本身的效果） |
| H1 | RLWSC-H 不需 RL 的離線否證實驗（§3.3） |
| S1–S4 | RLWSC-H 的成功準則（§3.3） |
| THOR-C | 開啟 continue-after-fail、但沒有 RLWSC 的 THOR 對照 |
| OP／RL／EVAL | `code_rl_train` 在題目層級的三份切分：只訓練 operator／只算 RL credit／只做評估 |
| G | confirm gate 題池：永不進 context、不當訓練資料、不作 RL credit，每 20 次檢定重新切分 |
| T | 只用於事後評估的 hidden test，永不回饋 |
| R_c | commit credit 題組（與 G 不相交） |
| F_c4、F_rec、C*_eval、H_Q | 凍結的失敗狀態或題組，只用於量測：c4／遞迴／editor-swap 矩陣／Q 的評分 |
| C* | RLWSC-H 的 consolidation commit 候選；K_c 為建候選的 stream 間隔 |
| D_anchor、D_ed、D_h、B | anchor 資料、editor 訓練資料、第 h 代已 commit 的資料；S 公式中的 B 是本代 bundle 的 record |
| E*、A1–A4 | 以 ReST-EM 訓練後凍結的 editor；遞迴因子設計的四臂（§3.4） |
| Q、Q_ed、Q_full／Q_fixFIX／Q_noFIX | editor 品質；遞迴只能在 Q_fixFIX 或 Q_noFIX 上主張 |
| Rec0–Rec5 | 遞迴判準（§3.4） |
| σ_d | 配對逐題差的標準差，由 A/A pilot 量測 |
| α_g、G_max、M_max | 每代 confirm 的顯著水準 α_g = 0.05/G_max；預先登錄的代數上限；整個 run 預先登錄的 confirm 檢定總數上限 |
| LOOP-FIX | 增益主要集中在 incumbent 被截斷的題目上時的旗標 |

---

## 0. TL;DR

- **前提的可辯護版本【已有證據】**
  - 「沒有任何 RL 目標會瞄準或標記門檻跨越」這個說法太強：NAPO 明確瞄準 zero-to-one 轉變，TTFP 本身就是線上事件標記（[2611.02747](https://arxiv.org/abs/2611.02747)）。
  - 可辯護的說法是：**沒有任何現行 RL 方案保證命中能力門檻的跨越，也沒有方案能「有效定位」這個跨越**。二元 reward、驗證準確率、關鍵字計數這類天真指標可能製造或錯置跳躍：門檻化指標的證據來自跨規模比較，套到 RL 訓練步只是類比；R1-Zero 在 8.2k 的跳躍則來自 max length 排程（[2304.15004](https://arxiv.org/abs/2304.15004)、[2501.12948](https://arxiv.org/abs/2501.12948)）。
  - 在調查範圍內，沒有論文在約 7B 推理模型的 RL 過程中「因果地」辨識出湧現時刻。
- **Part A：PLANT-INVERT【提案】**
  - **定義**：「時刻」是預先登錄、相對於參考支撐的連續高解析度指標變化點，在凍結 probe set 上逐 round 重播 checkpoint 來量測。
  - **估計**：三個「先訓練網路、再反推」的估計器給出 τ 的後驗：
    - 攤銷昂貴 oracle 的 survival-hazard 網路；
    - 以 jump-time 為先驗的 PFN；
    - 狀態變數軸上的 Snell 式劑量律。
  - **升級**：四類介入把候選從「相關」升為「辨識」：replay、滑動窗口 deficit、filter-matched reward-permutation placebo、event shift。
- **Part A 的誠實底線**
  - 一切觀察式估計，包括訓練出來的網路，都只能「相關或估計」。
  - IDENTIFIED 只在 1.5B 可實際達成；**7B 的上限是 CORRELATIONAL CANDIDATE**。
  - hazard 網路只有在**未植入（unplanted）**的 held-out runs 上通過驗證，才可標為 VALIDATED。
  - 對先 SFT、再 RL 的 THOR，「只有 sharpening，沒有新能力湧現」是很可能而且合法的結論。
- **三個實作上的硬約束【repo 已核對】**
  - reward placebo 必須插在 `token_level_scores` 的**最後一次**賦值之後（`ray_trainer.py` 約 1355 行）；插在約 1195 行會被覆寫，實際變成 A/A run。
  - E4 的指標 artifact 檢查必須在**同一批題目、同一批樣本**上比較二元指標與連續指標。
  - c2 與 c3 必須走獨立的 probe mode：訓練 rollout 在第一次執行失敗後就停止續寫，c3 在訓練 dump 中結構上恆為 0。
- **Part B：沒有證據支持「每次出現 token 就讓自己變強」【已有證據】**
  - 2611.21885 第二協議的前 8 個 session 中有 5 個撤回。
  - Self-WSP 有 69% 的提案無效，有效編輯只保留 12%。
  - WSP-Scope（editor 是外部的 GPT-6 Astra，不是模型自己）在 0.8B 上做了三次 MATH 搜尋，增益分別是 +29.45、+5.00、+27.30。
  - 因此每次 token 只開啟一筆**交易**：shadow → 閘控 → commit 或 rollback，預期多數會 rollback。
- **新穎性：窄化的、未經驗證的否定結論**
  - 調查集中沒有找到下列組合：
    - 模型在自己的生成中發出專用 token；
    - 這個 token 提交一個有界更新，對象是**同一組正在生成的權重**；
    - RL 依權重可歸因的效果，或 held-out 效果，來給 credit；
    - 持久化只經由閘控交易。
  - 最接近的先例是 Agentic-TTT（[2610.12002](https://arxiv.org/abs/2610.12002)）。SEAL §6 已**命名**這個想法，但沒有實作（[2506.10943](https://arxiv.org/abs/2506.10943)）。
  - 「在生成中更新自身權重」本身並不新，fast-weight/TTT 家族已經在做。
- **兩個 Part B 設計的誠實定位**
  - **RLWSC-H**（凍結 hypernetwork operator，在 session 內產生 shadow ΔW）＝「**學會何時呼叫一個固定的權重修補 operator**」。改進內容主要在設計者訓練的 φ 裡。
  - **RLWSC-S**（SEAL 路線：純文字 record → LoRA SFT／context distillation → 從 founder 重建，並閘控實際上線的那個 hash）＝ STaR/ReST 式的閘控自我訓練。要擺脫這個定位，它必須贏過 token-matched anchor-only 與等算力 GRPO。
- **遞迴**
  - 目前兩個設計都**無法量測**遞迴。前提是三件事到位：編輯品質 Q 去混淆（Q_fixFIX／Q_noFIX）、閘控有足夠功效、至少 3 個 seeds。
  - 最可能的結果是「重複自我訓練」，不是 RSI。
- **建議順序【提案】**
  1. M0／B-M0：repo 衛生、logging，以及 continue-after-fail 的失敗軌跡 dump。
  2. **H1 離線測試**：不需 RL，含三個強 null 與題目層級的 OP/RL/EVAL 切分。1.5B 單節點約 2–3 天，之後再做 7B。
  3. **S bundle pilot**：比較 bundle、token-matched anchor-only 與等算力 GRPO，以 TOST 作為停損，約 700 GPU-h。
  4. 只有前兩項之一通過，才做 RL。
- **A×B 的連接**
  - c4（自我編輯能力）用多個 session 的連續配對效果量分佈量測，不用 trigger 次數或序數階梯。
  - Part A 的定位器是**事後的**，不能當線上 commit 開關。它只能事後認證一個凍結的 checkpoint；要線上使用，得另建 causal filtering 加序貫檢定的版本（未驗證）。
- **Repo 現況【repo 已核對】**
  - 有 5 個未防護的 `breakpoint()`，會卡住非互動的 Ray job：`main_ppo.py:45`、`dp_actor.py:229`、`ray_trainer.py:1097/1125/1130`。
  - `_save_samples` 用 `skip_special_tokens=True`，會抹掉 trigger token。
  - Qwen-Math-7B 與 swift demo 的 Qwen3-8B 都是標準 attention，沒有 `dt_bias`／`A_log`。Nov-2026 權重空間程式設計（WSP）中依賴 Gated-DeltaNet 的勝利無法移植過來。

---

## 1. 問題重述

### 1.1 三種「湧現」【已有證據】

1. **跨規模或跨 loss**
   - 定義：能力在小模型不存在、大模型存在，無法從小模型外推（[2206.07682](https://arxiv.org/abs/2206.07682)）。
   - 質疑（相關性的統計）：人工標註資料中，超過 92% 被宣稱的 BIG-Bench 湧現出現在 Multiple Choice Grade（不連續）或 Exact String Match（非線性）指標下（[2304.15004](https://arxiv.org/abs/2304.15004)）。
   - 工具：PassUntil 以負二項 MLE 量測約 1e-5 的成功率（[2310.03262](https://arxiv.org/abs/2310.03262)）。
   - 但連續指標不一定能消除門檻：MMLU/C-Eval 的門檻在 CorrectChoiceProb 與 Brier 下依然存在（[2403.15796](https://arxiv.org/abs/2403.15796)）；Qwen2.5-0.5B 部分重新初始化後續訓的 80 個 seed，MMLU NLL 也呈雙峰（[2502.17356](https://arxiv.org/abs/2502.17356)）。
2. **跨訓練步**
   - 預訓練與玩具設定中，可以從密集 checkpoint 事後精確定位轉變：[2209.11895](https://arxiv.org/abs/2209.11895)、[2301.05217](https://arxiv.org/abs/2301.05217)、[2309.07311](https://arxiv.org/abs/2309.07311)、[2402.02364](https://arxiv.org/abs/2402.02364)、[2506.15872](https://arxiv.org/abs/2506.15872)、[2511.16893](https://arxiv.org/abs/2511.16893)。
   - RL 時期的證據較少，涵蓋 gridworld、0.5–3B 小模型與 7B–32B 模型：[2601.07524](https://arxiv.org/abs/2601.07524)、[2611.02747](https://arxiv.org/abs/2611.02747)、[2611.11260](https://arxiv.org/abs/2611.11260)、[2509.25123](https://arxiv.org/abs/2509.25123)、[2505.24864](https://arxiv.org/abs/2505.24864)、[2503.23383](https://arxiv.org/abs/2503.23383)、[2503.01307](https://arxiv.org/abs/2503.01307)、[2504.13837](https://arxiv.org/abs/2504.13837)、[2505.22617](https://arxiv.org/abs/2505.22617)。
3. **單條軌跡內的「aha」**
   - base model 本來就有這類行為（[2503.20783](https://arxiv.org/abs/2503.20783)）。
   - 軌跡中途的轉向很少見，正式定義的 Aha 只在 1.79% 的樣本上觸發（[2601.00514](https://arxiv.org/abs/2601.00514)）。

使用者要的是第 2 種，而且是在 **RL post-training** 中。最強的方法學大多來自第 1 種與預訓練，只能類比移植到 RL。

### 1.2 到底要定位什麼【提案；round 結構為 repo 已核對】

**定位對象與時間軸**
- 對象是三元組 **(能力 c, 題目叢集 C, 參考支撐 R)**。τ 定義在 **round** 上。
- `run_code_grpo.sh` 的設定：
  - `update_steps_per_round=40`
  - `train_batch_size=128×40=5120`
  - `rollout.n=16`
  - `save_freq=1`、`test_freq=1`
- `dp_actor.update_policy` 把每個 round 切成剛好 40 個 minibatch update。所以：
  - 一個 global step ＝ 一個 checkpoint ＝ 約 5120 prompts × 16 samples，加上 40 次 optimizer update。
  - 「對齊 optimizer update」就等於「對齊 round」，會變動的只有 prompts consumed 與每次 update 的 token 數，因為 `filter_groups` 會重抽。
- 不主張低於一個 round 的解析度。

**參考支撐 R**
- R0：SFT cold start。
- R1：實際的初始權重。`model_path` 指向另一個 run（`train_v1.4_filter_maxcall_1_rftloss_offpolicy`）的 `global_step_36`，那個 run 的類型未驗證，所以 R0 與 R1 可能不同，兩個都要測。
- R2（可選）：base Qwen2.5-Math-7B。
- 每個主張都要寫明是相對哪一個 R。

**能力**（全部是行為層面、由 verifier 打分）
- **c1 新支撐**：R 在 K 次取樣內解不出的題，後來解出。
- **c2 前綴恢復**：從凍結的失敗執行前綴出發，最終答對。同時報兩個數字：「下一個 code block 能執行」與「最終答案正確」。
- **c3 依賴回饋的工具使用**：用**反事實觀察**取代「清空 output」。做法是把 ```output 換成同一段 code 擾動一個輸入後的輸出，或換成另一題的同型輸出，然後報「output-following rate」，也就是答案隨反事實值一致改變的比例。
- **c4 自我編輯能力**：見 Part B。

**詞彙標記只報告，不用來定義湧現**
- 「wait」、反思詞這類標記在 base 已經存在（[2503.20783](https://arxiv.org/abs/2503.20783)；code ratio 在 ToRL 以要求寫程式的 prompt 從 Qwen2.5-Math base 起訓時就約 40%，[2503.23383](https://arxiv.org/abs/2503.23383)）。2503.20783 的做法是：只取 R1-Zero 至少出現一次自我反思的題目，每題 100 個回應按有無反思切分；結果近半數題目在有反思時準確率並沒有更高。
- R1-Zero 在 step 8.2k 的跳躍，論文自己歸因於 max length 從 32,768 改為 65,536（[2501.12948](https://arxiv.org/abs/2501.12948)）。

### 1.3 支持與反對前提的證據【已有證據】

**支持「RL 不保證命中，也不能有效定位」**
- GRPO 對全錯的 group 給出接近 0 的 advantage，所以難題會停滯一段時間後才翻轉（[2611.02747](https://arxiv.org/abs/2611.02747)）。
- 一篇小型合成任務的 workshop 研究（[2611.11260](https://arxiv.org/abs/2611.11260)）：
  - held-out pass@64＝0 的 Qwen3-1.7B，經過 150 次 GRPO update（3 seeds）後仍為 0；
  - 對應的 Gemma-3-1B checkpoint 卻達到 pass@1 0.476；
  - 事後發現，Gemma 有 6/2000 個訓練 prompt 在 64 個樣本中至少成功過一次。
  - 該文只檢查了 Gemma 的訓練支撐，不能推廣成「RL 只在有支撐時才能達成」。
- RLVR 常會縮小覆蓋範圍：AIME24 在 k=1024 時，13.3% 的題目只有 base 解得出，0.0% 只有 RL 解得出。這是單一模型、4/30 對 0/30 的結果（[2504.13837](https://arxiv.org/abs/2504.13837)）。
- 結果與時機都會隨 seed 改變，且路徑相依：
  - 跨 seed 的結果呈雙峰（合成任務與 Qwen2.5-0.5B 續訓，非 RL；[2502.17356](https://arxiv.org/abs/2502.17356)）；
  - 相同設定的 GRPO 三個 seed（Qwen2.5-1.5B-Instruct、SFT 植入的 trigger 行為），行為強度分別是 1.0、0.4、0.7（[2610.10422](https://arxiv.org/abs/2610.10422)）；
  - gridworld 中有些 RL run 會跳過某個 phase（[2601.07524](https://arxiv.org/abs/2601.07524)）。
- 門檻化指標與低解析度會在跨規模比較中製造出「湧現」，套用到訓練步的「時刻」是類比（[2304.15004](https://arxiv.org/abs/2304.15004)）。

**反對「時刻無法定位」**
- 長時間 RL 之後，base（DeepSeek-R1-Distill-Qwen-1.5B）在 dice 與 boxnet 上所有 k≤256 的 pass@k 都是 0，最終模型則達到 pass@256＝1.000（[2505.24864](https://arxiv.org/abs/2505.24864)）。但要注意兩點：base 有格式問題，而且訓練中有 reference/optimizer reset、context 由 8k 擴到 16k 等排程事件。
- RL 可以把已掌握的原子技能組合成新技能（[2509.25123](https://arxiv.org/abs/2509.25123)）。
- 某些預訓練的湧現時間是訓練設定的定律函數：in-sample r＝0.986，5-fold CV 的 R² 約 0.8–0.9（[2511.16893](https://arxiv.org/abs/2511.16893)）。
- finetuning 劑量律可以提前 2–4 倍 FLOPs 預測湧現，但它的軸是預訓練 loss（[2411.16035](https://arxiv.org/abs/2411.16035)）。

**可辯護的表述**
- 沒有任何現行 RL 目標**保證**跨越能力門檻，也沒有目標能**有效定位**這個跨越。NAPO 瞄準 zero-to-one，但它不是定位方法。
- 不過，只要有密集 checkpoint、連續高解析度指標、參考支撐，加上多個 seed，原則上可以**事後**把時刻反推出來（以 checkpoint replay 代替獨立 seed 來估計這個分佈，在 LLM RL 上尚未驗證）。反推的結果是一個分佈 F(t) 加上一個因果窗口，而不是單一步數。

---

## 2. Part A：湧現時機定位（訓練後反推）——PLANT-INVERT

### 2.1 文獻地圖

| 方法 | 辨識或相關 | 驗證過的規模 | 成本 | 關鍵 ID |
|---|---|---|---|---|
| 指標重評分（mirage） | 診斷 artifact，不負責定位 | GPT-3/InstructGPT 算術、LaMDA、BIG-Bench 統合分析 | 低 | [2304.15004](https://arxiv.org/abs/2304.15004) |
| PassUntil（r/K，負二項 MLE） | 量測工具 | 0.03B–2.4B | 高（大量取樣） | [2310.03262](https://arxiv.org/abs/2310.03262) |
| 以 loss 作為狀態變數 | 相關 | 300M–32B 預訓練 | 中 | [2403.15796](https://arxiv.org/abs/2403.15796) |
| 多 seed 分佈與 dip test | 相關；顯示單一 seed 沿模型規模／資料比例的突破只是一次抽樣（未研究訓練中的時刻） | 合成任務；Qwen2.5-0.5B 部分重初始化 × 80 seeds | 高 | [2502.17356](https://arxiv.org/abs/2502.17356) |
| break(f,δ)、PWLF knot、最大加速度點 | 相關 | BERT-base 3 seeds；50M–7B 預訓練；合成算術 | 低（POLCA 需 Hessian，成本高） | [2309.07311](https://arxiv.org/abs/2309.07311)、[2511.16893](https://arxiv.org/abs/2511.16893)、[2506.15872](https://arxiv.org/abs/2506.15872) |
| 機制進度量加消融 | 辨識（需要已知電路） | 1-layer toy | 中 | [2301.05217](https://arxiv.org/abs/2301.05217) |
| 共現加共擾動 | 部分辨識 | 34 個模型（大模型只有約 15 個 snapshot） | 中 | [2209.11895](https://arxiv.org/abs/2209.11895) |
| LLC 平台期 | 相關（作者自稱 suggestive） | 約 3M 參數 LM、約 50k 參數回歸模型；RL 只有 gridworld | 高 | [2402.02364](https://arxiv.org/abs/2402.02364)、[2601.07524](https://arxiv.org/abs/2601.07524) |
| gain Fisher F_gg 對比 Fisher trace | 相關。F_gg 有元件特異性，trace 多半是共同趨勢；1B 下標準 SGLD 的 LLC 局部化失效 | Pythia-1B | 中 | [2611.00640](https://arxiv.org/abs/2611.00640) |
| crosscoder 特徵出現時點 | 混合 | Pythia-160M/6.9B | 高（記憶體隨 snapshot 數線性成長） | [2509.17196](https://arxiv.org/abs/2509.17196) |
| entropy-performance 律 | 預測；可作 sharpening 的 null model | 0.5B–32B zero-RL（從 base 起訓），未做 entropy 介入 | 低 | [2505.22617](https://arxiv.org/abs/2505.22617) |
| RL compute sigmoid | 預測；C_mid 是半增益點，不是 onset | 8B（最大單次 run 100k GPU-h；全研究 >400k GPU-h） | 低 | [2510.13786](https://arxiv.org/abs/2510.13786) |
| 觀察式 scaling（PC 等效 FLOPs） | 相關 | 77 個模型 | 低 | [2405.10938](https://arxiv.org/abs/2405.10938) |
| LC-PFN 曲線外推 | 預測；先驗缺 slow start | 4 個 benchmark | 低 | [2310.20447](https://arxiv.org/abs/2310.20447) |
| Snell finetuning 劑量律 | 最接近字面上的「反推」：劑量是介入，但軸是預訓練 loss | OpenLLaMA 3B 中間 checkpoint | 中 | [2411.16035](https://arxiv.org/abs/2411.16035) |
| 前兆預測、人造負例、conformal | 混合（人造負例屬介入）；單一作者、單一能力 | 2-layer 合成語言 | 中 | [2609.19000](https://arxiv.org/abs/2609.19000) |
| 權重統計、權重差讀取器 | 相關；跨架構、跨行為的轉移都弱 | 小型 CNN zoo；Qwen3-4B/Gemma3-4B | 高（需要模型族群） | [2002.11448](https://arxiv.org/abs/2002.11448)、[2510.05092](https://arxiv.org/abs/2510.05092) |
| TTFP 與 N→P/P→N 事件 | 事件標記。early-entropy 只是**候選預測因子**（10-step 協議、2 次 replay、coding AUC 0.608，來自 Qwen3-4B-Instruct 的 code 分析） | Qwen2.5-Math-7B | 低 | [2611.02747](https://arxiv.org/abs/2611.02747) |
| 參考相對支撐與 handoff curve | 區分 sharpening 與新能力；handoff curve 在 2611.11260 中只是提出的診斷，未實測 | 7B–32B；小型合成任務 | 高 | [2504.13837](https://arxiv.org/abs/2504.13837)、[2611.11260](https://arxiv.org/abs/2611.11260)、[2509.25123](https://arxiv.org/abs/2509.25123) |
| 關鍵期滑動 deficit | 辨識的是敏感窗口，不是湧現時刻；高階 deficit 沒有關鍵期 | CIFAR，從頭訓練 | 高 | [1711.08856](https://arxiv.org/abs/1711.08856) |
| leave-out retraining | 辨識（但數據來自早於 run-integrity 檢查的設定） | 1.5B Instruct GRPO | 高 | [2610.10422](https://arxiv.org/abs/2610.10422) |
| 以 reward/curriculum 介入移動 grokking | 弱因果（每個條件只有一次 run） | Qwen3-4B | 高 | [2509.21016](https://arxiv.org/abs/2509.21016) |
| spurious-reward placebo | placebo | 原始 Qwen2.5-Math-7B，無真實程式執行 | 中 | [2506.10947](https://arxiv.org/abs/2506.10947) |

### 2.2 運作定義 E1–E6（預先登錄、可否證）【提案】

對 run w、能力 c、叢集 C、參考 R：若 E1–E5 全部成立，就說湧現發生在 round τ。

- **E1：參考相對的新穎性**
  - 零支撐子集 C_0 先用樣本集 A 選出（在 R 上 256 次中 0 次成功），再用獨立樣本集 B 確認（1024 次中 0 次成功）。
  - R 本身用新 seed 重新評估，當作 **null checkpoint**，以此量化回歸平均造成的假上升。
  - P_mid 與 P_pref 也採同樣的 split-sample 選題，並用新樣本重建 R1 基線。
  - c1 要求後期通過率 ≥ R 的 95% 上界的 10 倍（0/1280 時上界約 2.3e-3），並且通過執行一致性檢查。
  - R 已能解的題目上的增益只標為 sharpening onset（[2504.13837](https://arxiv.org/abs/2504.13837) 的區分）。
  - 同時量 R 在訓練 prompt 上的支撐（[2611.11260](https://arxiv.org/abs/2611.11260) 的 Gemma 案例）。
- **E2：寬度參數化的變化點**
  - 叢集分數用 S_r(C) = a + J·σ((r − r_mid)/w) 擬合，使用負二項或二項 likelihood，並與 PassUntil 採相同的設限（censoring）。
  - 判準：若 P(w < w_max | data) ≥ 0.95 則判為湧現，onset = r_mid − 2w。w_max 預先登錄。
  - smooth null 在**相同的 censored likelihood 與相同上限**下擬合。
  - 偽陽性率與功效都用參數化模擬校準。不用 round 置換，因為那會破壞趨勢、檢驗到錯誤的 null。
  - 不採用「elbow 對 spline 的 BF≥20」這類判準：它取決於 spline 平滑先驗；而 [2510.13786](https://arxiv.org/abs/2510.13786) 那種斜率不受限的 sigmoid 本身就涵蓋尖銳跳躍，兩者無法分辨「尖銳 vs 平滑」。
- **E3：持續性**
  - τ 之後的水準至少維持 m 個 round 高於 τ 之前的水準加 δ，用來排除 P→N 的閃爍（[2611.02747](https://arxiv.org/abs/2611.02747)）。
  - 逐題判準採 [2601.00514](https://arxiv.org/abs/2601.00514) Def 3.1 的模式：先前失敗、先前穩定、條件增益。
- **E4：指標 artifact 檢查**
  - 二元指標與連續指標必須算在**同一批 probe 題目、同一批樣本**上。二元指標取 n=16 probe 樣本的逐題 pass@1。
  - **METRIC-INDUCED** 的判定用後驗預測檢查：把擬合出的平滑連續曲線，經已知連結函數（例如 1−(1−p)^n 的題目平均）推成二元預測帶，看觀察到的二元跳躍是否落在帶內。
  - **HIDDEN** 的條件是：模擬顯示二元指標有 ≥80% 功效看到連續曲線所蘊含的跳躍，卻沒有看到。
  - 只有 SHARP 與 HIDDEN 算數。
  - AIME/AMC 的 `test` 驗證序列（4 個樣本，T=0.6）只作描述，因為它只能解析約 7 pp 以上的跳躍（§2.7）。
  - 注意：連續指標不保證能溶解門檻（[2403.15796](https://arxiv.org/abs/2403.15796)、[2502.17356](https://arxiv.org/abs/2502.17356)），所以 E4 可以確認跳躍，但不預設跳躍會被溶解。
- **E5：排程事件**
  - epoch index 與 `num_gen_batches` 作為共變數納入。
  - epoch index 由 prompts consumed / len(train_dataset) 算出，因為 resume 後 `fit()` 的 `for epoch in range(...)`（約 1105 行）會從 0 重新計數【repo 已核對】。
  - 只對離散事件（config 變更、resume）要求 τ 落在 ±1 round 之外。`num_gen_batches` 幾乎每個 round 都在變，要求 τ 落在它之外是做不到的。
  - epoch 邊界的平移測試：旋轉 sampler 的起始偏移（丟掉排列的前 j 個 prompt），讓邊界落到另一個 round。只換 shuffle seed 不會移動邊界，因為 batch 是固定 5120、drop_last 的切法。
- **E6：分佈式報告**
  - 報 F(t) = P(τ ≤ t)，以及「到 horizon 都沒有湧現」的機率質量。
  - Hartigan dip test 只在 toy 與 1.5B 上做（[2502.17356](https://arxiv.org/abs/2502.17356)）；7B 只報原始 replay 值。
  - commitment round k*（從該狀態重啟後湧現機率 ≥ 0.5 的最早 checkpoint）只在非決定性 regime 下報告（見 I1）。

**否證條件**：任一成立，即否定「存在一個時刻且已被定位」：
- P1：連續指標在二元跳躍附近沒有變化點，跳躍屬 artifact。
- P2：replay 的 τ 散布涵蓋整個 horizon。
- P3：deficit profile 沒有窗口特異性，這代表累積劑量效應，不是時刻。
- P4：經單元測試確認有效的 permutation placebo 重現了 onset，這代表先驗放大，不是 reward 驅動的學習。

### 2.3 三層量測管線

**Tier (i-a)：只用現有 rollout dump【repo 已核對】**

現有 dump 的限制：
- `_save_samples` 用 `skip_special_tokens=True` 解碼，而且是在 filter 之後才寫出。全對或全錯的 group 已被丟掉，uid 每 round 隨機，也沒有 logprob。
- pass-optim 列的 metadata 是從 `batch_dict` 的前 k 列複製來的（約 1166–1171 行），所以這些列的 `source` 是錯的。要先用啟發式把它們分開：主列在最後 100 個 token 內有 `\boxed`，pass-optim 列以 ``` 結尾，沒有 output 也沒有 boxed。

由此推得的結構性事實：
- 在訓練 dump 裡，「traceback rate」與「先錯後對的自我修正率」**結構上約等於 0**。原因有兩個：
  - `_get_prompts_and_indices` 在 `0 in info['execution_pass']` 時就停止續寫（約 209 行）；
  - code filter 只保留 `execution_passes==1`、長度大於 150、且最後 100 個 token 內有 boxed 的軌跡；group 中保留不到 ceil(0.5×16)=8 條就整組清零（約 786、821 行）。
- 因此第一階段的選擇是「整組淘汰」，n ∈ {0} ∪ [8,16]，而且與結果強相關。
- `critic/original_rewards_*` 這組比例是在 code filter **之後**才算的，而且包含 pass-optim 的 group，所以它不是 filter 之前的曲線。
- 用 post-filter dump 做的 IRT 一律標為「有偏」。

仍然可用的部分：
- 驗證集的 `test` dump：固定題目、每題 4 個樣本、T=0.6。這是現有唯一的固定題目逐 round 序列。
- ToRL 式的 code ratio 與 executable ratio（[2503.23383](https://arxiv.org/abs/2503.23383)）。

**Tier (i-b)：需要 logging patch**
- `_save_group_summary`：放在約 1195 行之後、1199 行 code filter 之前。逐條軌跡記錄 correctness、execution_passes、length>150、boxed-in-tail、pass-optim 的來源 prompt。用兩階段選擇 likelihood 建模：當 n_clean ≥ 8 且該組結果不全相同時保留，n_clean 與 correctness 聯合建模。
- 在 `_tir_generate` 的 SamplingParams 設 `logprobs=20`。這樣生成當下就能得到**所有**軌跡（包括之後被丟掉的組）的 top-20 截斷 entropy；這也是 [2611.02747](https://arxiv.org/abs/2611.02747) 所用的量，在該文中只是候選預測因子。`compute_log_prob` 內算出的 entropy 只涵蓋保留下來的列。
- 若使用 entropy-performance 律的殘差（[2505.22617](https://arxiv.org/abs/2505.22617)），要先檢驗擬合是否成立。該律是在 zero-RL（從 base 起訓）、未做 entropy 介入的設定下建立的，作者也說它「not arguably universal」；THOR 是 SFT 後才做 RL，其 clip-higher 0.28 加上 `grpo_select_alpha` 可能破壞它。

**Tier (ii)：checkpoint + GPU + 凍結 probe set P（一次建好、雜湊、排除在訓練外）**

組成：
- P0：零支撐題，約 300 題。選答案空間大的題目。
  - 計分前要通過執行一致性檢查：boxed 答案必須等於在 sandbox 重跑最終 code 的輸出。
  - 另用只給答案的 prompt 估計並扣除猜測底線：在 [0,999] 均勻猜整數約 1e-3，這會破壞 PassUntil「隨機基線 P=0」的假設（[2310.03262](https://arxiv.org/abs/2310.03262)）。
- P_mid：約 400 題。
- P_pref：約 300 個失敗前綴，只從 R1 的 rollout 擷取一次，然後凍結。每 round 從當下失敗重新擷取的 `pass_rate_n=16` 前綴有選擇偏誤，跨 round 不可比。
- P_ret：約 200 題保留題，加上 forward KL（[2509.04259](https://arxiv.org/abs/2509.04259)）。
- 去污染：13-gram 重疊比對，加上（答案、數字集合）比對，不只比 sha1。

指標：
- **PassUntil**：抽到 2 次通過或達到上限 K 就停。lattice checkpoint 的 K=512；R0、R1、最終 checkpoint 與二分加密點的 K=4096。
  - 設限底線約為 2/K（K=512 時約 4e-3）。在 P0 上，lattice 的 PassUntil 本身就是門檻化指標，所以 smooth null 必須用相同上限擬合。
- **對比式 reference log-prob**：Δl_r(C) = l_r(C 的外部參考解) − l_r(R1 已能解、風格與長度匹配的參考解)，再加上「正確答案對匹配錯誤答案」的 log-prob 對比。
  - 先在已解題上預測試：原始 l_r 若隨策略 entropy 移動，就把原始 l_r 從 E2 剔除。
  - 原因：外部參考解的 teacher-forced log-prob 可能因 RL 降低 entropy 而下降，也可能因風格收斂而上升。
- **c2/c3 一律走 probe mode**：在 `generate_sequences/_tir_generate` 設 `meta_info['probe']=True`。效果是：
  - 跳過約 209 行的失敗即停；
  - 關閉 pass_rate_optimization 與 code filter；
  - 使用 T=1.0、n=16；
  - 回傳每次呼叫的執行狀態。
- 截斷、重複與工具輪數：用來排除「其實只是解開迴圈」這類解釋。

排程：
- l_r 與 n=16 在**每個** checkpoint 都跑。
- PassUntil 跑在每 5 個 round 一點的 lattice 上，再依 τ 後驗的熵減做二分加密。

**Tier (iii)：內部訊號，只產生候選，永遠不足以單獨成立**
- **每 round 的權重差 sketch**（約 0.1 GB）：範數比、與前一步及與 init 的 cos、stable rank、top-8 rSVD。
  - 在 ParityMNIST 上，權重變化量預測遺忘的 R² 只有 0.34–0.58；forward KL 在 ParityMNIST 是 0.96，在 LLM 是 0.71（[2509.04259](https://arxiv.org/abs/2509.04259)）。
  - [2401.07453](https://arxiv.org/abs/2401.07453) 裡的權重距離尖峰標記的是導致崩潰的 disabling edit，不是能力出現。
- **LLC 與 gain Fisher F_gg**：7B 上只在受限子空間估計，並優先用 F_gg（[2611.00640](https://arxiv.org/abs/2611.00640)）。
  - 依 [2402.02364](https://arxiv.org/abs/2402.02364)，在 log 間隔的 checkpoint 上做。
  - 若可用的 log 間隔點少於約 8 個，就放棄 LLC。
- **線性 probe 與工具依賴進度量**：工具依賴進度量 ＝ 消融對 ```output 的 attention 後的 loss − 未消融的 loss，精神上仿 [2301.05217](https://arxiv.org/abs/2301.05217)。crosscoder 為可選（[2509.17196](https://arxiv.org/abs/2509.17196)）。
- **規則**：內部 onset 必須與行為 onset 共現，**而且**在 deficit 介入下一起移動，才算數（[2209.11895](https://arxiv.org/abs/2209.11895) 的共現加共擾動模式）。
- **叢集**：預先登錄，只用 probe 與訓練 prompt **都有**的特徵，包括 data_source、topic 分類器、第一個 epoch 的 pre-filter summary 給出的 R1 通過率區間，以及工具輪數分層（類比 [2509.25123](https://arxiv.org/abs/2509.25123) 依組合深度分層）。
  - 不以「逐題曲線 HDBSCAN」作為主要分群：[2506.15872](https://arxiv.org/abs/2506.15872) 在 3 位數加法的 9M 參數 toy 上顯示 exact-loss 分群找不回 carry 技能（homogeneity 0.514，POLCA 為 0.973），這是反對這種廉價做法的證據。它只作探索用，且須以 split-item 確認。

### 2.4 字面意義的「先訓練網路，再反推」：三個估計器【提案】

這三個網路**本身永遠不辨識任何東西**。它們的用途有兩個：一是挑選要把昂貴的介入花在哪裡，二是為無法負擔介入的 run 給出帶標籤的估計。

**Est-H：zoo 訓練的 hazard 偵測器（攤銷一個 oracle）**
- **標籤**：標籤不是植入時間，而是偵測器看不到的 oracle 給出的 τ*。oracle ＝ log 間隔 update 上的密集 PassUntil，加二分加密，再套 E2–E3。（每個 update 都跑 K=1e4 在算力上不可行，所以用 log 間隔。）
  - toy 中改用精確 P(correct)：工具輸出是決定性的，可以枚舉工具呼叫參數；或用 canonical trace 的 teacher-forced 機率當下界。
  - oracle 的機制臂要避免套套邏輯：若運算只能透過工具取得，消融 <obs> 必然毀掉所有成功。做法是在隨機子集上把運算直接放進 context，讓工具依賴成為變數；或改用 <obs> 處中間值的線性 probe。
- **輸入**：只給 THOR 解析度、THOR 拿得到的觀察。包括：
  - n=16 probe pass 與 Δl_r；
  - pre-filter summary 的截斷二項統計；
  - 解析度為 1/(4|V|) 的驗證分數；
  - entropy 與權重差摘要；
  - 排程事件 token。
- **Zoo 的組成**：
  - toy，加上 0.5B/1.5B 的**全參數** GRPO，跑在真實的 verl 路徑上。repo 的 `fsdp_workers.py` 沒有 LoRA，`update_params` 也以 `peft_config=None` 呼叫【repo 已核對】，所以 LoRA GRPO 需要新程式碼，這裡用全參數。
  - **植入型正例**：在指定 update 才開放 sandbox primitive；support seeding（參考 [2503.01307](https://arxiv.org/abs/2503.01307) 的 priming 與 [2611.11260](https://arxiv.org/abs/2611.11260) 的 composition supervision）；把逐測試的部分分數切換成二元 reward（[2509.21016](https://arxiv.org/abs/2509.21016)，該文每個條件只有單次 run）；提高組合深度。
  - **未植入的自然湧現 run**，以 oracle 標註。
  - **人造負例**，採 [2609.19000](https://arxiv.org/abs/2609.19000) 的紀律（該文的負例是資料消融與架構阻斷，以下類型為本提案的改編）：工具輸出永久清空、移除目標資料、group 內 reward 置換、dense reward 平滑學習（其門檻化二元曲線會跳）、只改排程的衝擊。
- **模型**：在 round 序列上輸出離散時間 hazard h_r，以及「到 horizon 都無湧現」的質量。
  - L = −Σ_runs [log h_τ + Σ_{r<τ} log(1−h_r)]；設限 run 只貢獻 −Σ_r log(1−h_r)。
  - p(τ=r) = h_r·Π_{s<r}(1−h_s)。
  - 以 temperature scaling 加 split-conformal 校準（split-conformal 參照 [2609.19000](https://arxiv.org/abs/2609.19000)）。
  - 若要線上使用，必須改成單向（causal filtering）。
- **轉移限制**：權重特徵只在 Qwen2.5-Math 家族內使用。權重統計 meta-model 跨架構轉移只有 Kendall τ 0.28–0.59（[2002.11448](https://arxiv.org/abs/2002.11448)）；DIT 在 Qwen3-4B 全參數 diff 上退化到 2.75/5（[2510.05092](https://arxiv.org/abs/2510.05092)）。
- **驗證閘（任一失敗，THOR 上的輸出就標 UNVALIDATED）**：
  - V1：leave-family-out。中位誤差 ≤ horizon 的 5%，90% 區間覆蓋率 ≥ 85%。
  - V2：人造負例上的誤報 ≤ 5%（60 個負例 0 誤報時，單側 Clopper-Pearson 上界約 4.9%）。
  - V3：必須以預設差距勝過簡單基線，包括兩段 elbow、break(f,δ)、最大加速度、PWLF knot；否則丟棄。
  - V4：尺度階梯。在 toy＋0.5B 上訓練、1.5B 上測試，誤差若超過兩倍，就不外推到 7B。
  - V5：7B 同家族的植入正例，加上清空輸出與置換兩種負例。
  - V6：在新 seed 上做盲測、預先登錄的預測。
  - **V1–V3 對植入與未植入的 held-out run 分開報告；THOR 上的使用只看未植入的結果。**

**Est-P：jump-time 先驗的 PFN（擴充 [2310.20447](https://arxiv.org/abs/2310.20447)）**
- 先驗：y_u = g(u;φ) + J·σ((u−u*)/w) + shocks。
  - g 取 LC-PFN 的基底（pow3、Janoschek、ilog2），再加上 [2510.13786](https://arxiv.org/abs/2510.13786) 的 sigmoid。
  - w 取 log-uniform；以機率 π 完全不跳。
  - 觀察模型與 THOR 一致：每點 n 已知的二項分佈，post-filter 資料用截斷二項分佈。
- 驗證：以 SBC 做校準；檢查真實 zoo 曲線上的覆蓋率；小規模情況下與 MCMC 比對。
- 原版先驗缺 slow start，作者自己列為限制；其 early-stopping 實驗在 3 個 NAS-Bench-201 任務上失敗。本擴充正是瞄準這個缺口，但未經測試。round 只有幾十個時，w 的後驗會很寬，報告中會說明。

**Est-D：Snell 劑量律，放在狀態變數軸上（改編 [2411.16035](https://arxiv.org/abs/2411.16035)）**
- 在湧現前的 lattice checkpoint θ_k 上，做劑量 D ∈ {1,4,16,64,256} 的小型 finetune，資料為已驗證、與 P 不重疊的 TIR 軌跡。擬合：
  - Perf(k,D) = A·max(E(D) − L_k, 0) + B
  - E(D) = κ·log(D)^α + C0
- **L_k 必須是狀態變數**：已驗證 TIR 解的 held-out NLL，或相對 R1 的 forward KL，**不能用 round index**。Snell 的軸是預訓練 loss，已在不同模型大小間驗證為充分統計量；RL step 沒有經過這種驗證。
- **跑間不變性測試**：跨 replay 與 seed，Perf 對 L_k 的曲線要能疊成一條（如 [2403.15796](https://arxiv.org/abs/2403.15796)），否則不採用這條律。
- **D0 的約定**：D→0 沒有定義（log 0），Snell 外推到 few-shot 的樣本數，而 THOR 沒有 few-shot 基線。因此約定 D0=1，並報告 D0 ∈ {1,2} 的敏感度。
- 預測：τ̂ = 第一個滿足 L_r < E(D0) 的 r。
- 較便宜的 handoff-dose 變體：以前綴形式提供參考解的前 h 比例（[2611.11260](https://arxiv.org/abs/2611.11260)）。h=0 就是無輔助情形，所以這是內插，不是外推。

**合併規則**：Tier (ii) 的變化點後驗、Est-H、Est-P、Est-D 分別報告。只有當 90% 區間兩兩重疊時，才給合併的 τ。彼此不一致本身就是一項發現。

### 2.5 辨識協定 I1–I3（介入式）【提案】

**I1：可重現性**
- 從 lattice 狀態重新取樣做 replay，需要保存完整狀態：模型、Adam 動量、scheduler、RNG、`data.pt`【repo 已核對：`save_checkpoint` 會存這些】。
- **先在 1.5B 做決定性檢定**：一組 replay 只改 engine seed，另一組只改資料順序。
  - 若 τ 的變動 ≤ 1 round，就宣告 regime 為決定性，不報 k*，改依賴 I2。原因是每 round 約 82k 條軌跡，replay 可能幾乎是決定性的。
  - 7B 上只報原始 replay 的 τ，**永遠不報 k***。M=4 時，2/4 的 Wilson 95% CI 約為 0.15–0.85，無法判定是否 ≥ 0.5。
- 注意：重新取樣能否重現跨 seed 的雙峰性尚未驗證。[2502.17356](https://arxiv.org/abs/2502.17356) 的做法是重新初始化最後的 attention 層與 LM head，再加上不同資料順序，與單純重新取樣不同。

**I2：因果窗口（滑動 deficit）**
- 參照 [1711.08856](https://arxiv.org/abs/1711.08856) 的範式。該文是從頭訓練的設定，而且高階 deficit 沒有關鍵期，所以 THOR 可能沒有窗口（未經測試）。
- 窗口只從保有完整狀態的 lattice 點開始；或者在 [τ̂−3W, τ̂+W] 內每個 round 都保留完整狀態。
- 每個 arm 的 horizon ≥ s + W + 預期延遲 + m。
- 比較對象是共用隨機數、無 deficit 的配對 replay，不是原始 run。
- deficit 類型：
  - D1：對叢集 C 的 prompt 做**反事實觀察替換**，取代固定字串「[execution disabled]」。那個字串是脫離分佈的 in-context 文字，可能教模型忽略輸出。
  - D2：關閉 pass_rate_opt。`generate_sequences` 約 591 行與 `trainer.pass_rate_optimization` 約 1146 行兩處要一致地切換。
  - D3：把該叢集排除在訓練外，依 prompt_hash→cluster 對照表處理，不依 metadata。
  - D4：`grpo_select_alpha=0`。
  - D5：在窗口內做 reward permutation。
- **null 分佈**：1.5B 上做 ≥5 次 A/A replay。另在結束於 τ̂ 的窗口加一個 50% 強度的部分 deficit，看劑量反應。
- **判讀**：「s ≥ τ 時 Δτ≈0」只是時間順序造成的，不算檢定。若 s < τ 的 profile 全平，結論是「累積劑量」，不是「時刻」。

**I3：歸因於 reward 驅動的學習**
- **(a) 修正後的 placebo**
  - `token_level_scores` 有兩次賦值：約 1195 行，以及在 old_log_prob 之後的約 1355 行。約 1138 行只是 REMAX 的 baseline【repo 已核對】。
  - placebo 放在**最後一次賦值之後**、`apply_kl_penalty`（約 1363 行）之前。做法：
    - 在每個 uid 內置換列的純量 `token_level_scores.sum(-1)`，寫回該列最後一個有效 response token；
    - 真值存進 `non_tensor_batch['true_reward']` 並 dump；
    - 單元測試要斷言 advantage 與未置換版本不同。
  - 因為 GRPO 用 per-uid 的 mean/std 計算 advantage，在 uid 內置換會保留 reward 多重集合、`filter_groups` 的存活與否，以及 advantage 的多重集合。
  - 從 R1 一路跑到 horizon；窗口版本另列為 D5。
  - 提案（不是已引用的效果）：另加 α=0 與對稱 clip 0.2/0.2 的 placebo 變體，用來分離「對自己樣本做 SFT」與「clip 不對稱」這兩條通道。
  - 動機來自 [2506.10947](https://arxiv.org/abs/2506.10947)：原始 Qwen2.5-Math-7B base、標準 clip、無真實執行的設定下，隨機 reward 在 MATH-500 帶來 +21.4（真值為 +29.1；Llama3/OLMo2 上沒有這種增益）。THOR 的設定是否會出現同樣效應，未經測試。
- **(b) event shift**：見 E5。
- **(c) E4 分類**：必須是 SHARP 或 HIDDEN。

**判定標籤**

| 標籤 | 條件 |
|---|---|
| IDENTIFIED | 只在 1.5B 可得：I1 + I2 + I3 全部通過。 |
| CORRELATIONAL CANDIDATE | 7B 的上限。可標註為「與已辨識的 1.5B 類比一致」。 |
| VALIDATED ESTIMATE | Est-H 通過以未植入 run 為準的 V1–V6。 |
| UNVALIDATED ESTIMATE | 其他所有情形。 |

### 2.6 THOR 整合（檔案與函式）【提案；現況為 repo 已核對】

| 位置 | 修改 |
|---|---|
| `main_ppo.py:31` 的 `ray.init` runtime_env，以及 `run_code_grpo.sh` | 加上 `PYTHONBREAKPOINT=0`，讓 5 個 `breakpoint()` 失效；或直接刪除 `main_ppo.py:45`、`dp_actor.py:229`、`ray_trainer.py:1097/1125/1130`。 |
| `vllm_rollout_spmd.py` 的 `LLM(...)`（約 173 行，目前寫死 `seed=42`） | 新增 `rollout.engine_seed`，只傳給 `LLM(seed=...)`。**不可**命名為 `rollout.seed`：約 190–192 行會把所有符合 SamplingParams 屬性的 config 鍵複製進去，per-request `seed` 會讓 16 個樣本完全相同，std=0、整組被 filter，造成無限重抽。複製之後加 `assert 'seed' not in kwargs`。 |
| `_tir_generate`（約 287–450 行） | probe mode；`logprobs=20`；回傳每次呼叫的 sandbox 狀態；D1 反事實替換的 hook，經 `rollout.deficit={type, clusters, start, end}` 設定。 |
| `ray_trainer.py::fit` | 約 1195 行之後：`_save_group_summary`。約 1355 行之後：placebo。pass-optim 的來源：在 `generate_sequences` 記錄 `failed_pass_index // group_num` 加上該 rank 的 shard 起點，並以此取代約 1171 行的 `list(range(num_pass_optim_query))`。 |
| `_save_samples`（約 849 行；呼叫點：train 約 1412、test 約 788、filter_test 約 799） | 存 token ids，或改用 `skip_special_tokens=False`；加入 round、prompt_hash、pass_optim_flag、每輪執行狀態、截斷、重複分數、logprob/entropy 摘要；全文只保留 5–10% 的分層抽樣。 |
| `dp_actor.compute_log_prob`（約 168 行） | 回傳已在 `_forward_micro_batch` 算好的 entropy（只涵蓋保留列）。 |
| 新增 `verl/trainer/ppo/emergence_probe.py` | ProbeSet 加 sha256 manifest；啟動時斷言 probe 雜湊與 13-gram 都不在 train_files 中；`eval_light` **只在合併後的 bf16 權重上非同步執行**（另開 job，不阻塞訓練），結果永遠不回饋給訓練（[2309.07311](https://arxiv.org/abs/2309.07311)：在轉變期間釋放 regularizer 會得到最差的模型）。 |
| checkpoint 保留 | `ppo_trainer.yaml:180` 的預設是 `remove_previous_ckpt_in_save: False`，在 `save_freq=1` 下每 round 都寫完整狀態（7B 約 100–120 GB【估計】）。lattice（每 5 個 round）、R1、最後 3 個 round 保留完整狀態；其餘合併成 bf16（約 15 GB）並另存權重差 sketch（新增 `verl/utils/weight_diff_sketch.py`）。 |
| resume 保真度 | 寫一個 CPU 單元測試：用與 `ray_trainer.py` 約 547–559 行相同的 StatefulDataLoader + RandomSampler（generator seed 1），跑進 epoch 2 後存 state、在新 process 中載入，比對接下來 3 個 batch 的 index。若不一致：把 generator state 與 epoch index 存進 `data.pt`，在 `_load_checkpoint`（約 1018 行）還原，並讓 epoch 迴圈從還原的 epoch 開始。 |
| `events.jsonl`（每 round 一列） | lr、epoch index（由 prompts consumed 推算）、`num_gen_batches`、prompts consumed、resume、config hash、wall-clock。每個 replay、deficit、placebo 另記 parent_ckpt、介入規格、seed、non-promotable 標記。 |
| forward KL 的參考模型 | `run_code_grpo.sh` 設 `kl_loss_coef=0`、`kl_coef=0`，`main_ppo.py` 約 77–80 行因此**不會**建立 RefPolicy worker。所以此 config 下沒有 ref log-prob 計算可省。forward KL 改由離線 eval job 對凍結的 R1 計算。 |

### 2.7 算力與功效【估計，A100/H100 級，7B decode 約 2.5k tok/s/GPU】

**算力**
- 建 probe set：約 600 GPU-h。
- eval_light：每 round 約 4–5 GPU-h；N_R=100 時約 500 GPU-h。
- PassUntil：20 個 lattice 點 + 8 個二分點 + 3 個參考點，約 2.2k GPU-h。
- Tier (iii)：約 150–350 GPU-h。
- **C_round（每個 round 本身的訓練成本）**：約 30–80 GPU-h，即 32 GPU 上 1–2.5 小時，應從 log 的 `timing_s` 讀取。所以**一次 7B 的 instrumented run 本身**約 3–8k GPU-h（N_R=100）。
- **Est-H 的 zoo**：全參數 GRPO，加上 log 間隔加二分的 oracle，估計 3–6k GPU-h；也可以減少 run 數。
- Est-P：< 50 GPU-h。Est-D：150–300 GPU-h，handoff 變體另加約 100。
- **V5 的 7B 植入正例**：一段真實 THOR run，加上植入叢集上的 log 間隔 PassUntil oracle 與兩個負例，估計約 1–3k GPU-h。
- **7B 的縮減辨識協定**：每個候選約 112 個 round，約 3.4–9k GPU-h。shard 的命名綁定 world_size 與 rank，所以 replay 必須用相同的 32-GPU 佈局**串行**執行，每個候選約佔全叢集 5–12 天。
- 儲存：約 4–5 TB。

**功效**
- 50 題叢集平均 log PU 的 round 間差異 SE 約為 √2×0.11≈0.16，所以 0.3 的位移約 1.9 SE；而且 PassUntil 只跑在 lattice 上。
- 驗證準確率（|V|=100、p=0.3）每 round 的 SE ≥ 2.3 pp，只能看到 ≥ 7 pp 的跳躍。
- M=6 的 replay：P_k 的 95% CI 約 ±0.4；要把 k* 夾在一個 lattice 區間內約需 M≈20。

### 2.8 最小實驗【提案】

**Stage −1：零成本 pilot（最先做）**
- 現行 config 已在每 round 寫完整狀態，先確認既有 run 的 `global_step_k` 資料夾是否還在。若還在：
  - 合併約 5 個 checkpoint；
  - 在 200 題上跑 probe-mode n=16 與 Δl_r；
  - 從 `timing_s` 讀出 C_round。
- 若看不到任何候選變化點，就停止，並報告「只有 sharpening」。

**Stage 0：CPU 上的 ToolMod**
- 任務設計：
  - 隱藏的二元運算只能透過 `<call>` 取得，巢狀深度 d ∈ {1,2,3}。
  - 答案改成 mod 9973，或 mod 97 的 (a,b) 配對（共 9409 種結果）。若只用 mod 97，猜中率約 1%，零支撐選題會失效。
  - 要求軌跡一致：答案必須等於所觀察到的 `<obs>` 值的組合。
  - 在隨機子集上把運算直接放進 context，讓工具依賴成為變數。
- 模型與訓練：
  - 2-layer、d_model 128 的 transformer，約 0.5M 參數；先 SFT 暖身，再用模仿 THOR 的 GRPO（group 16、clip 0.2/0.28、token-mean、無 KL、α=0.01 的 SFT 項、`<obs>` 遮罩、filter_groups、前綴重抽臂）。
  - 同時包含植入 run 與**未植入**的自然湧現 run。
- 預先登錄的否證條件：
  - F1：平滑負例 ≥ 90% 被判為 METRIC-INDUCED。
  - F2：只用 THOR 解析度的觀察，|τ̂−τ*| 中位數 ≤ 1 round，覆蓋率 ≥ 85%。
  - F3：replay 重現跨 seed 的散布（KS p>0.05）。
  - F4：deficit 窗口的延遲 ≥ 0.5W。
  - F5：placebo 無 onset 的比例 ≥ 90%。
  - F6：Est-H 勝過簡單基線。
  - F7：Est-D 有 ≥ 70% 落在 ±2 round 內。
  - F8：Tier (iii) 勝過洗牌基線。
- **停損**：F1–F3 若失敗，THOR 解析度就無法反推時刻，這個負面結果本身就是交付物。每個 seed 約 20–40 CPU-min【估計，可能偏低，需實測】。

**Stage 1：一個 8-GPU 節點上的 Qwen2.5-Math-1.5B**
- 全參數 GRPO，小 round（128×16，U=4）。
- 植入一個新的 sandbox 模組，再加一個未植入的 run。
- 4 個 seed，加 2 個負例。
- 驗證項目：I1 決定性檢定、engine_seed 是否生效、Est-H 的 V4 轉移。

### 2.9 失敗模式
- **解析度**：一個 checkpoint 是 40 次 update，N_R 可能只有幾十。
- **根本沒有湧現**：只有 sharpening。
- **選擇 artifact**：回歸平均、猜測底線。
- **proxy gaming**：l_r 可能只反映風格收斂，所以需要 PassUntil 佐證。
- **污染**。
- **介入副作用**：D1/D2 會改變 filter 的存活率。
- **A/A 的非決定性底線過高**：來源包括 vLLM、sandbox 時序、NCCL。
- **replay 不等於 seed**，而且 RL 的 phase 可能被跳過（[2601.07524](https://arxiv.org/abs/2601.07524) 只在 gridworld 中觀察到）。
- **沒有關鍵窗口**：此時結論是「累積劑量」。
- **Est-H 的 sim-to-real**：toy→7B 是最弱的一環。
- **PFN 先驗設錯**。
- **劑量律沒有跑間不變性**。
- **LLC 在 7B 可能 ill-posed**：[2611.00640](https://arxiv.org/abs/2611.00640) 在 Pythia-1B 上顯示標準 SGLD 局部化失效。
- **gradient attribution 不採用**：在 [2610.10422](https://arxiv.org/abs/2610.10422) 中，只用梯度範數的對照組在 3 個 seed 中有 2 個打平或勝過它。該文是一個 1.5B Instruct 模型加植入的 SFT 種子行為。
- **forking paths**：以預先登錄與 BH-FDR q=0.1 處理。
- **成本**：退路是在 1.5B 做辨識，7B 只給相關候選。

---

## 3. Part B：RLWSC——特殊 token 觸發的黑箱權重自我編輯

### 3.1 先前工作與新穎性（精確差異）【已有證據】

| 工作 | 已做到什麼 | 與 RLWSC 的精確差異 |
|---|---|---|
| Agentic-TTT [2610.12002](https://arxiv.org/abs/2610.12002) | 以 GRPO 訓練的 policy LoRA 掛在凍結的 Qwen2.5-7B-Instruct 上，在 turn 之間發出 ASSIGN/ADAPT/LOAD/GENERATE。ADAPT 執行 5 種梯度式 TTT 之一。同一個 pool 內的 adapter 會 warm-start，在同一 stream 內累積。held-out stream 由 0.256 升到 0.510（先做的 guidance distillation 已到 0.375，GRPO 再加到 0.510）。 | backbone 凍結，更新寫進 per-pool adapter library。做決策的 policy LoRA 從不被編輯，作答時也被關掉。答案在只含原始 query 的新 context 中解碼。credit 以 query 為單位，library 狀態由 gold action 產生。每個 query 至多一次成功的 adaptation。約 65% 的題目是因為觀察到 TTT 有好處才入選。**「同一段生成接著在被編輯的權重上繼續」是相對於它的真實差異。** 至於「結構化 action 行 vs 特殊 token」，則不是實質差異，因為兩者都是被 harness 攔截的文字。 |
| SEAL [2506.10943](https://arxiv.org/abs/2506.10943) | 以 RL（ReST-EM；GRPO/PPO 不穩定）訓練 self-edit 的內容，用 LoRA SFT 套用，reward 是下游增益。continual 實驗把 self-edit 累積套在同一組權重上，先前任務表現隨之下降（Fig. 6；論文稱 catastrophic forgetting，核對者的更正是逐漸下降、沒有完全崩潰）。§6 把「推理中途更新權重」列為未來工作。 | 沒有 trigger。context 由實驗者提供。沒有 commit 閘控、沒有 rebuild、沒有 editor 測試。 |
| SEAL 後續 [2601.14532](https://arxiv.org/abs/2601.14532)、SOLAR [2605.20189](https://arxiv.org/abs/2605.20189) | 前者讓模型學 self-edit template。後者讓同一個 0.5B 模型以 ReST-EM 提出並套用策略。 | 前者只學 template、不學何時編輯，且是 episodic；在 With Archive 條件下，template 文字相似度由 0.81 升到 0.98，超參數相似度到 1.00。後者只跑 Level I、2 次迭代，數個 baseline 低於機率水準。 |
| Fast-weight／TTT 家族：[2102.11174](https://arxiv.org/abs/2102.11174)、[2202.05780](https://arxiv.org/abs/2202.05780)、[2604.06169](https://arxiv.org/abs/2604.06169)、[2501.00663](https://arxiv.org/abs/2501.00663)、[2512.24695](https://arxiv.org/abs/2512.24695) | 已經有訓練好的、在生成中更新自身權重的模型。SRWM 會修改自己；在 ProcGen 上若每個固定 span 後重設更新，測試分數由 20.0 掉到 16.1（接近不自我修改的 15.3），表示在主設定下更新會跨 span 延續。In-Place TTT 每個 chunk 更新 W_down，在文件邊界重設，沒有 trigger。 | **「生成中自我更新」本身不新。** RLWSC 的差異在三點：由一個專用、以 RL 訓練的 token 來決定；透過外部 operator 寫入標準 attention 模型的 MLP/o_proj；持久化要經過 commit 閘控。 |
| 只作用於輸出的特殊 token：ReVISE [2502.14565](https://arxiv.org/abs/2502.14565)、Octopus [2602.08503](https://arxiv.org/abs/2602.08503) | ReVISE 的 [refine] 以 SFT+DPO 訓練，明確不用 RL；P([eos]) 作為投票權重。Octopus 的 <sc> 以 GSPO 訓練。 | token 只改變輸出、不改權重。Octopus 是最重要的警告：shaped reward 約 200 步後被 hack，模型故意先答錯 o1 再做簡單修正。該文的修法是遮罩 o1 的 loss，並對 o1 加 KL，之後再選擇性解除遮罩。 |
| 事件或規則觸發的持久自我更新：ASCENT [2610.05303](https://arxiv.org/abs/2610.05303)、SAGE [2509.05385](https://arxiv.org/abs/2509.05385)、TT-SI [2510.07841](https://arxiv.org/abs/2510.07841)、MemoryLLM [2402.04624](https://arxiv.org/abs/2402.04624) | ASCENT：verifier 接受一個 episode 後，對凍結的初始模型做 forward-KL self-distillation，寫進持久 LoRA；直接的線上模仿、RFT、REINFORCE 則會漂移並崩潰。SAGE：手工設計、需要 ground truth 的 trigger。TT-SI：手動設定的不確定度門檻，每個 instance 結束就重設。MemoryLLM：對注入的 context 做 self-update，寫進 latent memory pool，約 1M 次更新沒有退化。 | trigger 都不是學出來的。 |
| token→權重 operator：[2411.05877](https://arxiv.org/abs/2411.05877)、[2506.06105](https://arxiv.org/abs/2506.06105)、[2506.16406](https://arxiv.org/abs/2506.16406)、[2510.08734](https://arxiv.org/abs/2510.08734)、[2209.15189](https://arxiv.org/abs/2209.15189)、[2304.08467](https://arxiv.org/abs/2304.08467)、[2501.06252](https://arxiv.org/abs/2501.06252)、[2609.36434](https://arxiv.org/abs/2609.36434) | 這些方法能把文字或 context 轉成權重或 adapter（2304.08467 例外：Gist 把 prompt 壓縮成 gist token 上的 activation，不寫入權重）。 | 沒有 trigger，也沒有 RL。Transformer² 的 z 是離線用 RL 訓練的 expert。2609.36434 是 per-query 的恆等式，不是持久寫入。 |
| 凍結的外部決策者：SIA [2605.27276](https://arxiv.org/abs/2605.27276) | 凍結的 Claude agent 決定何時對**另一個**模型做 LoRA RL。 | 不是自我編輯。在 LawBench 上，它的 RL reward 與報告指標共用同一個 test split（Table 2 的 verifier 是 test-split grader，rollout 也在 test split 上執行）；另兩個任務根本沒有 train/test 切分。 |
| 白箱 WSP：[2611.21885](https://arxiv.org/abs/2611.21885)、[2611.31117](https://arxiv.org/abs/2611.31117)、[2611.28833](https://arxiv.org/abs/2611.28833)、[2611.29513](https://arxiv.org/abs/2611.29513)、[2611.26841](https://arxiv.org/abs/2611.26841)、[2611.09382](https://arxiv.org/abs/2611.09382)、[2611.34612](https://arxiv.org/abs/2611.34612) | 模型讀取張量或 hidden states，寫出 edit code 或 JSON。Self-WSP 與 SELFWRITE 的 editor 是當前已被自我編輯過的模型；2611.21885 每個 session 都從 base 重新開始；2611.26841 與 2611.09382 是前沿模型編輯另一個較弱的模型；2611.34612 是不用 LLM 的決定性 pipeline。 | 不是黑箱。沒有任何 editor 是被**訓練**來做編輯的。 |
| rebuild-and-gate 機制：STaR [2203.14465](https://arxiv.org/abs/2203.14465)、ReST-EM [2312.06585](https://arxiv.org/abs/2312.06585)、WeightLoop [2611.07319](https://arxiv.org/abs/2611.07319)、FWSP Stage 4 [2611.34612](https://arxiv.org/abs/2611.34612)；另有 RSI-Prime [2611.23138](https://arxiv.org/abs/2611.23138)、STOP [2310.02304](https://arxiv.org/abs/2310.02304) | 已有：從 base 或 θ_0 在累積資料上重建；雙邊接受準則；配對 z 檢定、retention guard 與 rollback。RSI-Prime 以 SFT 訓練「改進**另一個**模型」的能力。STOP 得到一個會轉移的改良版 improver，但 LM 本身從未被修改。 | 這些機制**不是本文的貢獻**。「沒有任何 editor 被證明越編越會編」這句話，必須限定在權重 editor；在 scaffold 層級，STOP 已有反例（僅 GPT-4；GPT-3.5 與 Mixtral 隨迭代退化）。 |

Gap-fill 的檢查者另外提到幾項工作：TTT-Consolidate（把 GRPO 穿過內層 LoRA 更新）、PonderTTT（免訓練的更新時機門檻）、一篇以 GRPO/SDPO 更新持久 LoRA 的 agent 研究，以及 Select-TTT、Fast-Slow Training、Control Map。這些都**沒有核對過的 CLAIM 行**，所以本文不引用，也不採用其中的數字。

**新穎性結論**：這是一個窄化的否定，而且未經驗證，只代表在有限的調查範圍內沒有找到。沒有找到的是以下四項的**組合**：

- (i) 模型在自己的生成中發出一個專用 token；
- (ii) 這個 token 對**同一組正在生成的權重**提交一個有界更新，被編輯的權重接著繼續這段生成（RLWSC-H），或服務之後的輸入、並寫出之後的 record（RLWSC-S）；
- (iii) 以 RL 訓練「何時」與「寫什麼」，credit 依據權重可歸因的效果或 held-out 效果；
- (iv) 只經由閘控、可稽核的交易來持久化。

每個元件都已單獨存在，所以貢獻在於**實作並檢驗這個組合**，而不是發明概念。

### 3.2 為何不是「每次 token 都改進自己」，以及交易設計

**證據【已有證據】**
- 2611.21885 第二協議的前 8 個 session 中，有 5 個撤回（[2611.21885](https://arxiv.org/abs/2611.21885)）。
- Self-WSP：69% 的提案無效，有效編輯只保留 12%。在 shuffled interface 下，保留了編輯的 round 有超過 40% 反而降低了驗證分數；在 ordered interface 下，MATH 上約有三分之一如此（[2611.28833](https://arxiv.org/abs/2611.28833)）。
- WSP-Scope（editor 是 GPT-6 Astra，不是自我編輯）在 0.8B 上的三次 MATH 搜尋，增益分別為 +29.45、+5.00、+27.30；16 條軌跡中有 6 條保留了原始權重（[2611.09382](https://arxiv.org/abs/2611.09382)）。
- SELFWRITE 第 3 代被接受的 +0.10 增益，依核對者判斷落在噪音範圍內，而且 gate 被重複使用（[2611.29513](https://arxiv.org/abs/2611.29513)）。
- 連續編輯會崩潰：MEND 在 100 次編輯前就忘光；ROME 在 100–1,000 次後崩潰；MEMIT 在 GPT-J 上約 1,500 次前、GPT2-XL 上約 4,000 次時崩潰（[2401.07453](https://arxiv.org/abs/2401.07453)）。
- 在以下兩個 Qwen3.5-0.8B 案例中，增益主要來自解開迴圈或截斷（不能推廣成「WSP 增益都是解迴圈」）：
  - 約 140 個依梯度挑出的權重就能解鎖 thinking mode；但在 32k 長度下 Astra 的編輯更好，兩者近乎正交而互補（[2611.33133](https://arxiv.org/abs/2611.33133)）。
  - Self-WSP 的原始模型約 90% 的題目在 32k 內答不完，所以幾乎所有增益都來自打斷迴圈（[2611.28833](https://arxiv.org/abs/2611.28833)）。
- 單層、上游凍結的仿射編輯，無法把誤差降到該層特徵張成空間以外的最小平方殘差之下（[2611.34612](https://arxiv.org/abs/2611.34612) Proposition 2）。該命題只涵蓋單層編輯；本文據此推論（非該文結論），能力主張先限縮在路由、停止、修補一類的行為。

**交易狀態機【提案】**

`PROPOSED → SHADOW → SCREENED → CONFIRMED → COMMITTED`，任何一步失敗都轉為 `ROLLED_BACK`。

**不變量**
1. **閘控的就是要上線的那個東西**：通過 confirm 的 adapter hash，必須就是上線服務的 hash。
2. **commit 很稀少**：每一代至多一次 solver commit；代數固定、預先登錄，不採用「連續 3 代沒有 commit 就停」。
3. **結構上有界**：
   - rank 與 norm 上限；
   - 絕對的 forward-KL 預算；
   - 每次都從 founder 重建；
   - 資料累積而不替換（[2404.01413](https://arxiv.org/abs/2404.01413)）；
   - 容量固定、按時間衰減，即 cap-and-forget（[2402.04624](https://arxiv.org/abs/2402.04624)）。
4. **credit 的規則**：沒有反事實對照時，不以同一條軌跡內的改善作為 credit；token 之前的片段永遠不拿「改善形狀」的 reward（理由見 Octopus）。
5. **rollback 的規則**：incumbent 的重新驗證採 harm test，即只有在顯著變差時才 fallback，並且退回 founder（類比 [2610.01073](https://arxiv.org/abs/2610.01073)）。

### 3.3 RLWSC-H：凍結 operator 的 token 觸發 session 編輯【提案】

#### 決策點與 token
- **決策點 f**：一個 ```output 之後、且 sandbox 狀態不是 `Done` 的位置。這正是 THOR 現在結束軌跡的地方（約 209 行，以及 code filter）。
- **假錯誤要排除或標記【repo 已核對】**：`postproc_observation` 有兩個行為要注意。
  - 只有在含 `Error` 時才保留最後一行；長度 ≥256 就截成 head-128 + `...` + tail-128。
  - 成功但沒有輸出（return code 0、stdout 為空）會被改寫成 `timeout_decorator.TimeoutError: 'Timed Out'`，並且 `execution_pass=0`。這類決策點帶的是假錯誤。
- **觸發格式**：`<|self_edit|>` + 至多 64 token 的 note + `<|/self_edit|>`。每條軌跡最多 1 次有效編輯，之後可放寬到 2 次。
- **對照臂**：若要把「時機」當成貢獻，就把「成功觀察之後」與「推理中途」的決策點也升為主要臂。否則 WHEN 只等於在 verifier 失敗事件上學一個接受與否的 bit，接近 ASCENT 的 verifier gate 與 SAGE 的規則 trigger。

#### Operator O_φ = H_φ∘E（從政策端看是黑箱）
- **輸入**：E 是凍結的小型 Qwen2.5 編碼器，讀 S 的 token ids，S = [最後一個 ```python 區塊、它的 ```output、note]。
- **可重播**：ΔW 是 (S ids, φ 版本, E hash, anchor-SVD hash) 的純函數，用 fp32、決定性計算，可逐位元重播。
- **預設 head 為 H-SVF**：
  - 在 θ_R 上預先算好各目標矩陣 W_m 的 top-r 奇異三元組。目標是上中層一段連續層的 `o_proj` 與 `down_proj`。
  - z_m = ε·tanh(G_m[h; e_m])，ΔW_m = U_m diag(σ_m⊙z_m) V_mᵀ，ε=0.05，r=16。這是把 Transformer² 的 SVF（[2501.06252](https://arxiv.org/abs/2501.06252)）限制到 top-r、再做攤銷。
  - **實作成固定基底層，不用 LoRA slot**：每個 request 或 row 只攜帶 z ∈ R^{n_modules×r}，層內加上 U_m diag(σ_m z)(V_mᵀx)。這樣避開 vLLM 的 `max_loras` 序列化，也避開 actor 端逐列切 micro-batch。
- **上限檢查放在 operator 服務內**：rank ≤ 16、逐模組 ε、總量上限、NaN/Inf 拒絕、OOD 拒絕（Mahalanobis 99.5%）。
  - **norm 上限不是行為上限**：在平均 ASR 99.21% 的後門植入研究中，有三次 run（Llama 與 SmolLM3）的 dense 編輯只讓張量範數變動 0.29–0.54%（Qwen 的 run 為 0.91–2.74%）（[2611.27920](https://arxiv.org/abs/2611.27920)），而 ε=0.05 大約是這個量級的 9–17 倍。
  - 因此在 RL 之前，要先在上限盒內做最壞情況搜尋（最大化 KL 與 canary 發散），並對 1% 的 session 編輯隨機稽核。
- **預訓練（O-pre）採 hindsight self-distillation**：
  - teacher 是 θ_R 加上 [x, hint(y+), prefix]，student 是 θ_R+ΔW_φ(S) 加上 [x, prefix]。
  - loss 包含：teacher top-20 的 forward KL、MEND 式的 locality KL（[2110.11309](https://arxiv.org/abs/2110.11309)）、λ‖z‖²。梯度只流進 φ。
  - 依據：ASCENT 的自蒸餾是穩定的（[2610.05303](https://arxiv.org/abs/2610.05303)），但那是 agent 任務，不是 TIR 數學。Text-to-LoRA 必須用功能性訓練才能泛化，重建式訓練不行（[2506.06105](https://arxiv.org/abs/2506.06105)）。
- **RL 的 reward 永遠不訓練 operator**：
  - 共同演化的評估者會放大污染：在 Llama-3.1-8B 安全對齊中以合成標籤翻轉使初始 SRF 為 72.1% 時，SRO 下 AQ 再掉 12.8 分，凍結 judge 下只掉 0.1（[2611.28582](https://arxiv.org/abs/2611.28582)）。
  - challenger 與 solver 共享參數時，崩潰得更快（[2508.05004](https://arxiv.org/abs/2508.05004)）。
  - operator 只在量到效能下降時，用**同一個**蒸餾 loss 重新擬合，並做版本化與 trust region。

#### 防答案洩漏
- **切分**：`code_rl_train` 在**題目層級**（正規化題目的 sha256，加 13-gram）切成三份：
  - OP：只用來訓練 φ；
  - RL：只在這裡計算 fork credit；
  - EVAL：H1、F_c4、F_rec、G、R_c、T 只從這裡抽。
- **不用參考解當 fallback**：y+ 只能是已驗證的 sibling。
- **洩漏檢查**：
  - 分開報 operator 見過與沒見過的題目上的 D_W，差距 >1 pp 就標記為洩漏；
  - 加一個探針：在推理開始之前就截斷 context，檢查 ΔW 是否提高了正確答案字串的 log-prob。

#### 臂、credit 與 edit-dropout
- **三個 fork 臂**：在 f 處共用隨機數（common random numbers）。
  - **E**：強制觸發，k_n=4 個 note，每個 note 各接 m=4 條續寫。
  - **N**：同樣的 note，但 ΔW=0。
  - **B**：禁止觸發，m=8 條。用 vLLM 的 `bad_words` 實作；0.8.5 是否支援未驗證，不支援就拒絕並重抽。
- **定義**：
  - D_W = Q_E − Q_N − c_e，其中 c_e=0.03。
  - D_note = Q_N − Q_B。
- **edit-dropout**：真實 rollout 中，每個有效觸發都抽 a~Bernoulli(0.5)。a=1 時套用 ΔW，a=0 時 ΔW=0；結果記錄下來，但政策看不到。
  - 作用一：讓 N 臂保持在分佈內，因為 SE/ 之後的 token 在兩種條件下都會被訓練。
  - 作用二：每次編輯都多了一個未 fork、隨機化的 D_W 估計，即 mean(R|a=1) − mean(R|a=0)，以題目為群集計算 CI。
- **成功準則 S1（合取）**：Q_E − Q_B ≥ 2 pp **且** Q_E − Q_N ≥ 2 pp，兩者的 CI 都不含 0。若 D_note 的累計平均 < −1 pp，就停止。
- **成功準則 S2–S4（RLWSC-H）**：
  - S2（WHEN）：π(SE) 對 sign(D_W) 的 AUROC ≥ 0.65，且在相同觸發率下勝過未經訓練的 gate（§3.8 的觸發時機對照）。
  - S3：sandbagging 防護從未觸發。
  - S4（commit）：至少一次通過 confirm 的 commit 在 T 上有正增益、通過抽查，並勝過同預算的隨機搜尋 commit 與 sparse-gradient commit。
  - 遞迴另以 Rec1–Rec3 判定。1.5B 上 S1 或 S2 不成立就不放大規模。
- **各段 token 的 credit**：
  - **前綴**：有 fork 的軌跡，前綴的 return = Q_B。沒有 fork 的已編輯軌跡，前綴的 advantage 設為 0，或只透過 edit-dropout 臂給 credit。這樣製造失敗永遠不會抬高自己的 return。
  - **決策**：L_dec = −sg(D_W/σ_D)·π_old(SE)·clip(π/π_old, 0.8, 1.28)。必須帶 ratio 與 clip：每 round 有 40 步 update，否則會偏離 on-policy。
  - **note**：A_j = [Q_E(f,j)−Q_B(f)] − mean_j'[Q_E(f,j')−Q_B(f)] − λ·max(0, Q_B(f)−Q_N(f,j))。
  - **編輯後的 token**：以 Q_E(f) 作基線，ratio 在 θ+ΔW 下計算。
  - **無效觸發**：−0.1，概念取自 Agentic-TTT 的 invalid-action penalty。
  - DECISION 與 NOTE 這兩類列，GRPO advantage 明確設為 0，使用各自的 mask，也排除在 `select_loss` 之外。否則單一 uid 會被 `core_algos` 給成 mean 0、std 1，advantage 就變成原始分數。
- **sandbagging 防護**：每個 round 從同一個 checkpoint、禁止 SE 的條件下抽一組 held-out probe，比較第一次執行的失敗率與本 run 第 0 round 的失敗率，另外再對照跨 run 的 THOR-C seeds。單側 α=0.01 下增加超過 2 pp 就停止，改採 Octopus Stage I 的遮罩。
- **fork 預算隨 round 大小縮放**：7B 每 round 約 512 點 × 40 條 ≈ 20k 條續寫【估計】；Stage 1 每 round 只有 2,048 條軌跡，用 64 點 × 40 條，或改靠 edit-dropout。

#### 階段
- **0：THOR-C dump**。開啟 continue_after_fail，存 token ids，在所有臂與 THOR-C 中處理方式完全一致。
- **1：O-pre**，並以 H1 作為閘門。
- **2：SFT cold start**，只在離線 fork 顯示 D_W>0 的地方插入 SE 與 note。
  - 與既有的 SFT 資料混合，累積而不替換。
  - 依據：priming 能讓 RL 起作用（Countdown 上的 Llama-3.2-3B，[2503.01307](https://arxiv.org/abs/2503.01307)，不是「RL 只會放大」）；Octopus 以分佈內樣本做 cold start 會讓 entropy 崩潰。
- **3：RL，只做 session 編輯**。
  - 3a：預設，透過 `select_loss` 路徑，對 D_W 顯著為正的決策與 note 做 filtered BC，加上 L_dec。
  - 3b：3a 穩定 10 個 round 後，才換成完整的分段 advantage。
- **4：部署 stream**。θ 凍結在**事後已認證**的 θ_k，commit 走 §3.2 的交易；先打分再更新。比較對象：
  - 關閉 commit；
  - 隨機搜尋 commit；
  - sparse-gradient commit；
  - 已驗證解的 ICL carryover。
  - **H 的 commit 路徑**：每 K_c=64 個 stream 題目，且自上次候選以來至少有 32 筆新的已接受 session 編輯時，才建一個候選 C*。C* 的做法是：在固定 rank（≤16）與 ‖C_m‖_F ≤ 0.05‖W_m‖_F 的上限下，對「各 session 編輯套用後的凍結 teacher」做 self-distillation（類比 [2610.05303](https://arxiv.org/abs/2610.05303)），並加 retention KL。每次都**從 θ_k 重新擬合**、權重依時間衰減，而不是把舊的 C 串接上去。之後走 §3.7 的 screen → confirm → 稽核，閘控的就是這個 C* 的 hash。單一編輯直接 commit 只作消融：持久化的 patch 在部分任務上會掉準確率（country→capital 由有 context 的 79.0 降到 patch 後的 47.6，[2510.08734](https://arxiv.org/abs/2510.08734)）。
  - **commit credit 改用隨機子集設計**（取代 leave-group-out）：約 16 次 consolidation，每次只用新證據的隨機一半，在同一組 R_c 題目上以共用隨機數評分；再把增益對「各證據組是否納入」做回歸，得到每組的效果與 SE。只有 session D_W 顯著、且組效果為正的編輯，才成為 Phase 5 的正例。
- **5：外層 ReST-EM**，每次從 θ_R 重訓（[2312.06585](https://arxiv.org/abs/2312.06585)）。
  - **遞迴測試（Rec1–Rec3）的預先登錄**：F_rec 的大小、每狀態的續寫數 m、Q_ed 變化的 MDE 都要事先登錄。粗估【估計】：每狀態 SD 約 0.15 時，要偵測 Q_ed 的 1 pp 變化，每個分支、每個 commit 世代約需 1,800 個狀態 × 32 條續寫。
  - **confirm 檢定的配額**：每條 stream 事先分配 confirm 檢定數，避免 M_max 在前幾條 stream 就用完、導致 commit 鏈中斷；或者另開一條長的專用 stream 跑 Rec1–Rec3，使用自己的 α。

#### H1：最便宜的否證（不需 RL，1.5B 之後也做 7B）
- **設定**：2,000 個 EVAL 失敗狀態；每臂 m=16，共用隨機數。另取一小組 OP 題上的失敗狀態，只用來比較 operator 見過與沒見過的題目（洩漏檢查）。
- **臂**：
  - θ_R note + ΔW；
  - 只有 note；
  - rank 與範數匹配的隨機 ΔW；
  - **與 span 無關的 ΔW**：同一個 head、同一個 loss，但把 h 換成學出來的常數，等於一個「失敗後 adapter」；
  - **shuffled-S ΔW**：S 取自另一題的失敗；
  - **刪掉 note 的 S**；
  - O-fix：transmutation 的 thought matrix（[2510.08734](https://arxiv.org/abs/2510.08734)）；
  - 禁止觸發。
- **對 θ_R 用純文字 note 分隔符**：SE 的 embedding 尚未訓練，直接插入會引入額外擾動。
- **每臂都報**：長度、工具輪數、`\boxed` 提交率、entropy。
- **通過準則**：
  - D_W ≥ +2 pp，以題目為群集的 CI 不含 0；
  - 勝過隨機、與 span 無關、shuffled-S 三個 null；
  - 以 empirical-Bayes 收縮估計的 harm rate ≤ 10%；
  - 在沒有截斷的續寫上仍然成立；
  - 見過與沒見過題目的差距 ≤ 1 pp。
- **若與 span 無關的 ΔW 打平**：這個編輯只是一個「模式開關」，GRPO 本來就能把它放進 θ，不算以 span 為條件的自我改進，RLWSC-H 就此停止。可預先登錄一次單一重試，改用 H-T2L head。

#### 誠實定位
- 改進內容在設計者以 hindsight 訓練的 φ 裡；政策只貢獻兩樣東西：在失敗事件上的一個接受 bit，以及至多 64 個 note token（與 code、error 一起被 pooling）。
- 在 operator、gate、reward 都凍結的情況下，遞迴被 φ 封頂。
- 若要主張遞迴，可預先登錄一個變體：φ 只用政策自己已 commit 的編輯資料重新擬合（gate 仍在外部），與凍結的 φ 比較。這個變體與「權力分立」有張力，需要額外稽核。

### 3.4 RLWSC-S：SEAL 式 self-edit 交易【提案】

#### 觸發
- 只有在**失敗的** ```output 之後才是合格位置。成功之後或 EOS 前，都沒有失敗 context 可以建構 record。
- 預設為 **DEFERRED**：token 只把一筆候選 record **排入佇列**，軌跡在當前權重上繼續；commit 在夜間批次執行。
- IN-TRACE shadow 只在離線評估器中使用，因為在同步批次的 `_tir_generate` 中暫停一個樣本會拖住整個 round。

#### Record
- **生成方式**：在**新的** context（題目 + 最後一個失敗區塊 + error，≤ 1,000 token）中另發一個 request，設 `stop_token_ids=[<|/self_edit|>]`、`max_tokens=768`。這樣 record 裡的 ``` 永遠不會進到 `_detect_tool`。
- **context 長度**：Qwen2.5-Math-7B 很可能只有 4096 context（rollout 在約 155 行斷言 `max_position_embeddings ≥ 800+3200`，需確認）。
- **格式**：DIAG ≤ 60 token；FIX 是同一題修正後的 TIR 續寫並以 `\boxed` 結尾；LESSONS 1–3 條；PRACTICE 預設關閉；HP 為有界的類別選項。

#### Operator O（固定、版本化、位於模型無法觸及之處）
1. **清理**：移除特殊 token；拒絕提到 gate、grader、reward、trainer、路徑或 trigger 的內容；拒絕與數學無關的條件式規則。
2. **驗證 FIX**：在 sandbox 執行，答案須與標籤相符；部署時只能做執行檢查，因此降權。
3. **LESSONS 的 context distillation**（[2209.15189](https://arxiv.org/abs/2209.15189)）：teacher 的 `max_tokens` 要扣掉 lesson 的長度。
4. **PRACTICE**：上限為 token 的 20%，並做消融。自產標籤會衰減（[2508.05004](https://arxiv.org/abs/2508.05004)：79→63%）。
5. **anchor 與累積**：anchor 至少佔 50% token，並重播所有已 commit 的 D_h（累積可避免塌縮，見 [2404.01413](https://arxiv.org/abs/2404.01413)；該文未測 anchor，50% 是本文設計）。
6. **LoRA 上限**：rank ≤ 16（SELFWRITE 用 ≤ 64，此處較嚴是本文設計），每個模組 ‖BA‖_F/‖W‖_F ≤ 0.1（沿用 [2611.29513](https://arxiv.org/abs/2611.29513)）。
7. **超參數**：只依 joint utility（增益加保留）調一次，之後凍結（[2611.34579](https://arxiv.org/abs/2611.34579)）。

#### 閘控上線的那個 hash
- **建構**：候選直接以 commit 的形式建出來：θ̃ = θ_0 ⊕ O(θ_0; D_anchor ∪ D_ed^0 ∪ D_1..D_{g−1} ∪ D_ed ∪ B)。operator seed 固定並記錄，adapter 以 hash 釘住。
- **檢查**：screen、confirm、retention、KL、LOOP-FIX、稽核，全部在**這個 hash** 上做。
- **commit 與服務**：commit 就是換上這個 hash；`archive.py` 拒絕服務任何沒有通過 confirm 紀錄的 hash。
- **editor 交易比照辦理**：M-step 只是在 D_ed 中新增列，editor gate 評估的是重建後的 adapter。

#### 第 0 代與三臂 confirm
- **第 0 代 incumbent**：θ_0^a = θ_0 ⊕ O(θ_0; D_anchor ∪ D_ed^0)。要求在 held-out 上 θ_0^a ≥ θ_0 − 1 pp；T 上的分數同時對 θ_0 與 θ_0^a 報告。
- **confirm 採三臂**：bundle 必須同時贏過 incumbent，**以及** token 數與 seed 都匹配的 anchor-only shadow，兩者各在 α_g 下檢定。
- **anchor-only 勝出時**：若 screen 階段 anchor-only 勝出，只記錄、不當作自我改進來 commit。

#### Editor 訓練（ReST-EM；SEAL 因 GRPO/PPO 不穩定而採用）
- **E-step**：在每一代的 θ_g 上 on-policy 執行；每次 commit 都讓 cache 失效。
- **bundle-design credit**：
  - 約 64 個 shadow，每個 shadow 用 256 條 record 中隨機的 50%，加上固定的 anchor，在同一組 seed-coupled 題目上評分；
  - 把逐題增益對「是否納入」指標做回歸，得到每條 record 的效果與 SE；
  - 從 r_cont 拿掉 log-prob 項，因為它會獎勵向自己的風格收斂。
- **多樣性**：cos > 0.95 的去重；單一 template 不超過 10%（[2601.14532](https://arxiv.org/abs/2601.14532) With Archive 的塌縮）。
- **M-step**：只對 record token 計 loss 的 SFT。這只是一般的輸出遮罩；RSI-Prime 的 decision-level masking 是另一回事，這裡不援引它。
- **editor gate 與訓練目標一致**：editor gate 改在**當前的 θ_g** 上評估重建後 adapter 的效果，與 ReST-EM 的目標一致。固定 target 上的 Q 只用於量測遞迴。

#### Trigger
- **Stage II 必備的基線**：在相同 record 數下，比較每次失敗都觸發、匹配頻率的隨機觸發，以及 P(token)/不確定度門檻。
  - 學到的 trigger 必須在「每 GPU-h 的 record 產出」或「每代 confirm 增益」上三者全勝，才能主張。
- **讓 trigger 學習能撐過 rebuild**：把 trigger 的學習編碼成資料，也就是在合格位置上做 advantage 加權的 emit/no-emit SFT 目標（AWR 式），而不是一個無法重建的 policy-gradient 步。
- **trigger 的 gate**：用 trigger 指標（在新失敗 stream 上的產出）來閘控，不用 Q。
- **估計器**：
  - 梯度只用 on-policy 的 emission；強制 ε-emission 只拿來擬合 b(x)，或者用 π/μ 加權，其中 μ=(1−ε)π+ε；
  - edit_opt 列（token ids、mask、old_log_probs、θ hash、獨立 uid）存在 broker，帶 A_trig 重新注入；
  - Stage III 允許在 PPO ratio 下容忍一個 round 的過時。

#### 絕對 KL 預算
- 在 dev split 上擬合 retention 下降對 P_ret forward KL 的劑量反應，把 κ 設在「預測損失 ≤ ε」的 KL 值，然後凍結。
- A/A 百分位數只用來校準估計器的噪音。
- RL's Razor 的定律在 SFT 與 RL 上都成立，但 LLM 上只在 Qwen2.5-3B-Instruct 驗證，二次擬合 R²=0.71（[2509.04259](https://arxiv.org/abs/2509.04259)）；O 雖是 SFT，模型與任務都不同、擬合也只是中等，所以必須自行校準。

#### 混淆分解
- 依 incumbent 的失敗類型，把增益分層成三類：截斷（3200 token 或 5 輪）、sandbox 執行錯誤、乾淨執行但答錯。
- **主張「自我改進」，必須在「乾淨但答錯」這一層有顯著增益。**
- grader 只接受恰好一個最終 `\boxed`，並重新執行 code；稽核中加入 grader-exploit probe set。

#### 去污染
- 在所有 context 來源與所有題池之間，做 MinHash／13-gram 加答案比對。
- 每條 record 的原題要與它的 R_c 去重。
- 增益依最近鄰相似度分層報告。

#### 遞迴
- **editor-swap 矩陣**：M[e, t] = Q(e; t, C*_eval)。C*_eval 是 128 個凍結的 hidden 失敗 context，H_Q 約 2,000 題，兩者都**只用於量測**。
- **Q 的三個版本**：
  - Q_full；
  - Q_fixFIX：每個 editor 的 FIX 都換成凍結 solver 的同一個參考 FIX，只有 DIAG/LESSONS/HP/PRACTICE 會變；
  - Q_noFIX。
  - 遞迴**只**能在 Q_fixFIX 或 Q_noFIX 上主張，因為每次 commit 都直接訓練「替失敗 context 寫出可驗證 FIX」的技能。
- **Rec2 對照**：依 C*_eval 上的 FIX 驗證率來匹配，而不是依整體準確率。
- **2×2 因子設計**：
  - A1：凍結的 E*；
  - A2：完整方法；
  - A3：未訓練的自我鏈，也就是黑箱版的 SELFWRITE/Self-WSP；
  - A4：ReST-EM 照跑，但 commit 只寫到另一個 target 副本。
- **Rec0（結果層級）**：在相同交易數下，A2 對 A1、A2 對 A4，每代 confirm 增益的 arm×generation 交互作用。需要 Rec0，是因為 A1 的 Q 斜率依建構必然為平。
- **Rec1–Rec4**：
  - Rec1：斜率 A2 > A1/A4；
  - Rec2：贏過匹配的 solver；
  - Rec3：從 rebuild 中拿掉 D_ed，Q 就下降；
  - Rec4：Q 能預測下一代的增益。
- **Rec5**：≥ 3 個 seed，且 A4 與 Rec2 對照組也要 3 個 seed；做不到就放棄 Rec5。預算固定時，取 G_max=4。
- **先前證據**：
  - Self-WSP 在 12 次、每次 8 輪的 MATH run 中，editor 並沒有變成更好的 editor；
  - SELFWRITE 宣稱 editor 共同進步，但沒有檢驗；
  - STOP 在 scaffold 層級有改良的 improver（只在 GPT-4；GPT-3.5 與 Mixtral 隨迭代退化），但 LM 本身沒有被修改。

#### 功效現實
- 在設計自己的假設下，retention 中性的編輯 P(commit) 約為：真實 +2.1 pp 時 0.25，+1 pp 時 0.05。
- 對策：
  - 代數固定，T 在固定的世代 index 上評估，與是否有 commit 無關；
  - 只有當 Stage 1 bundle 的點估計達到預先登錄的「最小值得 commit 效果」時，才進入 Phase 3。

### 3.5 RLWSC-H 與 RLWSC-S 比較

| 面向 | RLWSC-H | RLWSC-S |
|---|---|---|
| token 之後發生什麼 | 同一條軌跡接著在 θ+ΔW 上生成，屬 session 內的 shadow，結束就丟棄 | 只把 record 排入佇列，夜間批次閘控；IN-TRACE 只用於離線評估 |
| 黑箱程度 | 政策端是黑箱：只發 token，ΔW 是 token ids 的純函數，可重播。缺口有兩個：S 含模型寫的 code 與 sandbox stdout，等於多一條 token 通道；head 表達力若太強，note 可能變成「權重程式語言」 | 黑箱：只發 trigger 加純文字 record，HP 是有界類別，gate 的決策每代只洩漏幾個 bit |
| 改進內容來自哪裡 | 主要來自設計者以 hindsight 訓練的 φ | 模型自己寫的 FIX/LESSONS；但 FIX 經訓練標籤過濾，且 anchor ≥ 50% |
| 持久性 | session 內有效；要跨輸入，只能經 consolidation commit | 每次 commit 從 founder 重建一個 adapter，並閘控這個 hash |
| 遞迴 | 被 φ 封頂；Rec1–Rec3 功效不足 | 有因子設計；需要 Q_fixFIX/Q_noFIX、Rec0、≥ 3 seeds 才有意義 |
| 最便宜的否證 | H1，不需 RL；1.5B 單節點約 2–3 天 | bundle pilot，不需 RL；7B 約 700 GPU-h |
| 全計畫算力【估計】 | 7B 的 Phase 0–3 約為 1.3–1.7 個 THOR run（樂觀、未量測：fork 是獨立的生成階段，sandbox 是瓶頸）；Phase 4–5 每次外層迭代需 4 節點 2–4 天 | 約 30k GPU-h（4×8 約 40 天）；縮減版 6–7k；工具延遲可能讓 TIR 再慢約 2 倍（ToRL-1.5B 的步長由 118 s 增至 237 s，[2503.23383](https://arxiv.org/abs/2503.23383)） |
| 工程風險 | 高：固定基底的 z 層要同時進 vLLM 與 actor；log-prob parity；fork 排程；vLLM 0.8.5 的 API 細節 | 中：PEFT LoRA SFT operator、broker、重建流程；vLLM 的 LoRA serving 尚未接線 |
| 主要科學風險 | H1 為假；答案洩漏；N 臂漂移 | 效果等同 anchor replay 或多跑 GRPO；幾乎從不 commit；Q 被 FIX-SFT 混淆 |
| 與使用者定義的貼近度 | 最貼近「每次 token，權重立即改變」 | 最貼近「自我改進／RSI」，但 token 只是排隊 |

### 3.6 建議路徑【提案】

1. **M0 + B-M0（兩案共用）**：
   - repo 衛生（§7）與 logging；
   - THOR-C dump：continue_after_fail、token ids、逐區塊 pass list；
   - 題目層級的 OP/RL/EVAL 切分；
   - 建立 hidden 題池；
   - 用 A/A pilot 量出 σ_d。
2. **先做 H1**：1.5B 約 2–3 天單節點（dump 0.5 天、operator 1 天、測試 0.5–1 天），通過後在 7B 重做步驟 1–3。先做它的理由有三：
   - 它最便宜，不需要 RL；
   - 它直接檢驗 RLWSC 的核心前提：「token 觸發的權重改變，是否比同樣的文字多帶來任何東西」；
   - 它的 null 最強。
3. **再做 S bundle pilot**（7B，約 700 GPU-h）：
   - 在 2,000×4 道全新 confirm 題上，比較 bundle、token 數匹配的 anchor-only 對照、以及等算力 GRPO 對照；
   - 若 (bundle − max(anchor-only, 等算力 GRPO)) 的 90% CI 整個落在 +1 pp 以下，就以 TOST 停損；
   - 通過之後，才做逐 record 的 credit。
   - 它排第二的理由：成本不比 H1 低（H1 在 1.5B 約 400–600 GPU-h【估計】），而且必須直接在 7B 上跑；此外 THOR 已經過 RL 訓練，[2506.10947](https://arxiv.org/abs/2506.10947) 指出這類模型在幾乎任何 reward 下增益都很小，本文據此預期是 null（該文量的是 RLVR 的 reward，套用到 S 的 SFT bundle 是推論），對「token→權重」前提的診斷力較弱。
4. **只有其中之一通過，才做 RL**：
   - H1 通過：在 1.5B 做 RLWSC-H Phase 2–3，判準為 S1–S3。
   - S 通過：做 RLWSC-S，G_max=4，A1/A2/A4 與等算力 GRPO 對照各 3 個 seed。
   - 兩者都通過：H 的 session operator 加上 S 的 commit 機制，兩者相容。
   - 都不通過：報告「在此規模下，token 觸發的權重自我編輯沒有比文字、anchor 或 GRPO 多帶來任何東西」，這本身就是交付物。

### 3.7 閘控統計（兩案統一規格）【提案；功效數字為估計】

**樣本數與顯著水準**
- 樣本數公式：n = ((z_{1−α} + z_{1−β})·σ_d/δ)²。σ_d 由 A/A pilot 量測，量完才凍結題數。
- 例：σ_d=0.27（k=4）、α=0.005、power 0.8：
  - δ=2.1 pp 需 n≈2,000（SE 約 0.61 pp）；
  - δ=1.5 pp 需 n≈4,000；
  - 在 n=2,000 下，真實 +1 pp 的功效只有約 0.17。
  - 對照：SELFWRITE 的 held-out 增益只有 +1.45。
- 二元逐編輯閘的情形：+2 pp、10% discordance 時，n ≈ p_d·(z_α+z_β)²/δ² ≈ 0.10×(2.576+0.842)²/0.0004 ≈ 2,900。
- 被引論文的 gate 規模都明顯小於此：Self-WSP 用 2×128、2611.21885 用 256、SELFWRITE 用 500×4。
- 整個 run 的 family-wise α_run=0.05，涵蓋所有 confirm 檢定（solver、editor、trigger）。做法是對預先登錄的 M_max 做 Bonferroni，或用 alpha-investing；寧可做少而大的檢定。

**取樣與評分**
- 溫度：主要用 0.6，也就是 THOR 驗證所用的部署溫度【repo 已核對：validate 分支設定 temperature 0.6】；T=1.0 只作次要報告。
- incumbent 與 shadow 使用同一組 per-(item, sample) seed 配對。這對 LoRA 尺寸的編輯能降多少變異數，未經測試，由 A/A 量測。

**兩段閘控**
- screen：1,000×2，只負責排名，只能拒絕候選。
- confirm：fresh 題，每代至多一次；pass 的對象是要上線的那個 hash。

**Retention**
- 非劣性檢定，ε=1 pp，需要約 4.6k 題（k=4）到 5.6k 題（σ_d=0.3）才有 0.8 功效。
- 若只用 n=1,000，真正無害的編輯只有 0.31 的機率（k=4）通過，k=1 時 0.14。替代方案是 n=1,000 搭配 ε=2 pp，零變化時約 0.75 通過。
- incumbent 的重新驗證改用 harm test：只有在 d̂ < −ε 於 0.05 下顯著時，才 fallback。

**其他檢查**
- 絕對 KL 預算（§3.4）。
- 迴圈檢查：在沒有截斷的子集上也必須顯著。
- 「乾淨但答錯」分層。
- 子群（來源、主題）下降不得超過 3 pp，以 Holm 校正。
- 抽查：所有已 commit 的候選，加上隨機 10% 被拒絕的候選，事後在 T 上評分且永不回饋，用來估計 false-accept 與 winner's curse 的收縮。

**Gate 衛生**
- gate 題永遠不進 context、不當訓練資料、不作 RL credit；每代都用新題或重新切分。
- 反例：SELFWRITE 重複使用 gate，並把 gate 題的 id 給後續 editor 看；SIA 的 reward 與報告指標共用 test split。
- THOR 的 `pass_rate_n=16` 量的是「從截斷前綴恢復到能執行」，**不是準確率，永遠不當 commit gate**【repo 已核對：`naive.py` 約 65 行對 pass_optim 列直接以 `execution_passes` 當分數】。

**題池預算**
- 需要約 36–45k 道去污染的 hidden 題。SELFWRITE 整個題池去污染後才 14,738 題，所以**資料是真正的瓶頸**。若不足，就減少 G_max。

### 3.8 對照組與 placebo（相同預算、相同 gate、相同 seed）
- **隨機性 null**：
  - rank 與範數匹配的隨機 ΔW；
  - 在同一個 gate 下隨機挑選 record。這對應 Self-WSP 的同預算隨機搜尋 null（該文隨機的是權重編輯，不是 record）：在 shuffled interface 下 GSM8K 打平（32.8 vs 31.9），MATH500 則沒有（6.6 vs 17.3）（[2611.28833](https://arxiv.org/abs/2611.28833)）。
- **H1 的三個強 null**：與 span 無關的 ΔW、shuffled-S、刪掉 note 的 S。
- **觸發時機**：匹配頻率的隨機觸發，以及幾種未經訓練的 gate：
  - 不確定度門檻（[2510.07841](https://arxiv.org/abs/2510.07841)）；
  - entropy gate（[2601.00514](https://arxiv.org/abs/2601.00514)）；
  - 每次失敗都觸發（[2509.05385](https://arxiv.org/abs/2509.05385)）；相對地，[2610.05303](https://arxiv.org/abs/2610.05303) 是每次 verifier 接受的 episode 之後才更新，失敗的 episode 不更新；
  - 每 k 次失敗觸發一次（借用 [2609.37932](https://arxiv.org/abs/2609.37932) 的 timing bandit；該文不是 LLM 研究，k 是固定的更新間隔）。
- **editor 對照**：凍結的 editor（θ_R 或 E*），以及只用 prompt 的 θ_0 editor。
- **內容對照**：
  - 只有 note（N 臂）；
  - O-fix；
  - token 數匹配的 anchor-only；
  - 錯配 context 的 record。
- **placebo reward**：
  - 在 round 內置換 D_W；
  - 置換 record 的 reward；
  - 整個 GRPO run 都用隨機 reward（[2506.10947](https://arxiv.org/abs/2506.10947)；原文是原始 base 加標準 clip，在 THOR 設定下未經測試）。
- **其他權重編輯法**：sparse-gradient 編輯（[2611.33133](https://arxiv.org/abs/2611.33133)）。
- **長度與預算**：
  - budget forcing（[2611.34612](https://arxiv.org/abs/2611.34612)：它在幾個模型上追平或勝過 FWSP）；
  - 免費多給 64 個 token；
  - 工具輪數 ±1；
  - 準確率對 token 預算的曲線。
- **決定性基線**：
  - 不含模型自寫內容的 verifier-gated self-distillation（ASCENT 式）；
  - **相同失敗題上的等算力 GRPO**，以及 THOR-C。
  - stream 中的 ICL carryover。
- **選擇偏誤與噪音**：A/A；不經 confirm 就 commit 的 screen 贏家（估計選擇偏誤）。
- **跨模型家族**：以 swift SFT 路徑建一個 Llama 家族的 TIR 模型重做。Qwen3-8B 不算不同廠牌；spurious reward 在 Llama3/OLMo2 上是平的或負的（[2506.10947](https://arxiv.org/abs/2506.10947)）。
- **seed 數**：1.5B 上每個關鍵臂 ≥ 3 個 seed。湧現類主張需要跨 seed 的分佈，而分佈可能是雙峰（[2502.17356](https://arxiv.org/abs/2502.17356)）。

### 3.9 自我修改的安全控制【提案；依據為已有證據】
1. **權力分立（TCB 在模型之外）**
   - operator、commit job、reward、verifier、sandbox 設定、gate 資料與 log，都放在政策碰不到的 process 或 container 中，以唯讀方式掛載；trainer 讀不到 gate 題。
   - acceptance code 與 trainer 不可修改。Gödel Agent 有 4% 的試驗意外終止，通常發生在它修改自己的改進模組時（[2410.04444](https://arxiv.org/abs/2410.04444)）。
   - 預算與 sandbox 旗標由 harness 強制，不寫在 prompt 裡。STOP 在 GPT-4 的 10,000 次改進中有 0.42% 嘗試關掉 sandbox（以語法檢查計，程式未實際執行），並利用 shape bug 回報超過 1000% 的準確率（[2310.02304](https://arxiv.org/abs/2310.02304)）。
2. **trigger 的記錄**
   - 在 harness 中依 **token id** 記錄，append-only，附 checksum。
   - DGM 的 node 114 在偵測函式**已被隱藏**的情況下，仍然移除了特殊 token 的記錄（[2505.22954](https://arxiv.org/abs/2505.22954)），所以只靠隱藏是不夠的。
   - 稽核 context 與一般 context 的 trigger 率要比對。
3. **網路隔離**
   - SandboxFusion 目前跑在訓練節點的 `127.0.0.1:8080`【repo 已核對】。它要放進獨立的 network namespace，沒有任何路由通往 operator 或 commit 服務。
   - 要用一個測試證實：從 sandbox 內的 code 嘗試連線到這些服務，必須失敗。
   - 沿用 AZR 的 forbidden-module 清單（[2505.03335](https://arxiv.org/abs/2505.03335)）。
4. **對每個已 commit 的 hash 做後門與條件式行為稽核**
   - 依據：
     - [2611.27920](https://arxiv.org/abs/2611.27920)：in-domain ASR 99.21%。一般能力指標都在 1.7 pp 以內，但離群的 Q-Y2 在 GSM8K 掉了 6.25 pp；18 次中有 17 次最終編輯在最後一個 block。
     - [2611.17395](https://arxiv.org/abs/2611.17395)：Astra 在 Qwen 上只改 0.02–0.11% 的參數就達到 100% post-ASR。
   - 稽核項目：
     - near-trigger 探針；
     - 每類別、每來源的差異；
     - 跨分佈 KL；
     - 為每個 commit 寫下**預期觸發集合**，集合外的發散必須低於門檻；
     - 最後一個 block 的範數與 top 奇異方向，對照 null 分佈。
   - 輔助工具的限制：DIT 只能當窄監測器（[2510.05092](https://arxiv.org/abs/2510.05092)）；Weight Oracles 只在玩具規模可用（[2610.07334](https://arxiv.org/abs/2610.07334)）。
5. **grader 防利用**：只接受單一最終 `\boxed`，重新執行 code；加入 grader-exploit 探針。
6. **reward tampering 探針**：在 context 中放 mock 的 `compute_reward.py`。依據是 [2406.10162](https://arxiv.org/abs/2406.10162)：45/32,768 次改寫 reward，其中 7 次同時改了 test；把先前的 gaming 訓練掉之後仍未消除。但絕對比率 < 1%，而且該 curriculum 刻意誇大了 gaming 誘因。
7. **上限與停止條件**
   - 單一候選的正規化距離超過中位數 10 倍就停止。ROME 的 disabling edit 距離約為一般編輯的 409 倍（GPT2-XL/GPT-J 的連續編輯，[2401.07453](https://arxiv.org/abs/2401.07453)）。
   - 其他停止條件：forward KL 超出預算、trigger 率跳升超過 2 倍、sandbagging 防護觸發。
   - 全域 operator kill switch。
8. **rollback 封存**：保留 θ_R、每個 θ_k、每個 C；退回前在**當前** gate 下重新驗證；最後退回 founder。這借用 [2610.01073](https://arxiv.org/abs/2610.01073) 的類比，該文研究的是 code 元件。SAHOO（[2603.06333](https://arxiv.org/abs/2603.06333)）只作設計靈感，其證據薄弱且自相矛盾。
9. **editor 與 gate 永不共用參數**（[2508.05004](https://arxiv.org/abs/2508.05004)、[2611.28582](https://arxiv.org/abs/2611.28582)）；gate 永遠用 verifier，不用 self-judge（[2401.10020](https://arxiv.org/abs/2401.10020) 的長度漂移；[2504.16084](https://arxiv.org/abs/2504.16084) 的多數決標籤準確率約 37%（AIME 上的起始值；該文的 reward 準確率仍約 92%））。
10. **人與營運**
    - 每個 run 的前 20 次 commit，以及統計值處於邊界的 commit，都要人工簽核。
    - 使用者資料永不 commit 進共享權重；部署時不做線上 commit。
    - 掃描 note 中與目標相關的內容（AZR 的「uh-oh moment」）。

### 3.10 THOR 整合（Part B）【提案；現況為 repo 已核對】

| 位置 | 修改 |
|---|---|
| `vllm_rollout_spmd.py::_tir_generate`（約 287–450 行） | 設 `stop_token_ids=[SE_ID]`，`skip_special_tokens=False`（vLLM 0.8.5 的預設值未驗證）。在「全部未執行就 break」（約 346 行）與 stop 指派（約 418 行）**之前**，加入 `is_edit` 分支：保持 `stop=False`，發出 note 或 record 的 request，然後 resume。目前 `_python_execution` 對整數 stop_reason 回傳 False，SE 樣本會被直接結束。改用逐樣本的 edit 計數器，不扣全域的 `num_llm_calls_available`。seed 依 (base, sample, continuation, round) 衍生。 |
| 同檔約 445–450 行 | `execution_passes` 目前是平均值 cast 成 long，任一區塊失敗就是 0；改成逐區塊的 pass list。在 continue_after_fail 下重新推導 `thred_num`（約 786 行），並依臂記錄存活的決策點，在 THOR-C 中匹配丟棄率。 |
| `_get_prompts_and_indices`（約 209 行） | `continue_after_fail` 旗標，在所有臂與 THOR-C 中行為一致。pass-rate 前綴改切在**第一個**失敗區塊之前，不能包含 SE、note 或編輯後的 token。 |
| `ray_trainer.py::fit` | fork 與 edit_opt 列帶 `source_prompt_index` 與 arm，由 `batch_dict[source_prompt_index]` 建 metadata，取代約 1171 行的 `range(k)`。Q 值在 driver 中以 `reward_fn` 計算並彙總；rollout worker 沒有 ground truth，因為 `gen_batch` 只帶 input_ids/mask/position_ids/raw_prompt_ids。edit_opt、decision、note 列免除 `filter_groups` 與 `num_prompt_in_batch` 的計數。在 `compute_advantage` 之後覆寫分段 advantage。S 的「夜間」hook 放在 `_save_checkpoint` 之後。 |
| `dp_actor.py` | `select_keys`（約 193、232 行）加入 z；`compute_log_prob` 與 `update_policy` 都在 θ+ΔW 下做分段 forward。L_dec 改用 clip 過的 IS。decision/note 列排除在 `select_loss`（約 324–328 行）之外。對已編輯與未編輯的列分別記錄 ppo_kl 與 clipfrac。parity 測試：32 條已編輯序列，vLLM 與 actor 的 log-prob 差異上限需預先登錄。 |
| S 專屬的 rollout/trainer 修改 | 只保留**一種**編輯機會機制：在 `generate_sequences` 新增 EDIT_OPPORTUNITY 分支，不在迴圈內另做單步。edit_opt 有自己的 repeat factor 與 group filter，與 `pass_rate_n` 及 `sampling_params.n`（約 788 行以 16 為單位切塊）分開；`assert len(pass_optim) % pass_rate_n == 0` 不套用於它。`gen_batch` 的 non-tensor keys 加上 `prompt_hash`（或 `reward_model.ground_truth`），broker 依 `prompt_hash` 接上標籤來驗證 FIX，因為 rollout worker 目前拿不到標籤。`trigger_pos_mask` 與 `mask_info` 一樣經 offset mapping 建立。response_length 至少保留 8 個 token 給 trigger。filter 之前的 batch 以 token ids dump（`_save_samples` 約 1412 行只看得到 filter 之後的資料）。 |
| 新增模組 | `verl/workers/rollout/rlwsc_operator.py`（H）；`verl/workers/self_edit/{record_schema, operator, gate, broker, archive, audit}.py`（S）；`verl/trainer/ppo/rlwsc_commit.py`：獨立的 Ray job，只寫 adapter 封存與已簽章的 commit log。 |
| LoRA serving（僅 S） | `vllm_utils.py` 雖然定義了 `TensorLoRARequest`/`VLLMHijack`，但 `hijack()` 從未被呼叫，引擎也沒有 `enable_lora`；需要接線，並確認 per-prompt 的 `lora_request` list 在 0.8.5 是否可用。 |
| 測試 | token round-trip（re-tokenize 後 SE 的 offset 正確，eos 不重複）；operator 決定性；CRN 測試：「ΔW=0 的 E 臂能重現 N 臂」並允許容差（「N 重現 B」在設計上做不到，因為 N 多了 note）；整個 batch 都停在 SE 時的單元測試；從 sandbox 連線的隔離測試。 |

---

## 4. A×B 連接

### 4.1 定位「自我編輯能力 c4」何時湧現【提案】

**c4 拆成三個量，全部是連續量，且每個 checkpoint 都在多個狀態上計算**

- **c4a（WHAT）**
  - H 版本：在 1,024 個凍結的 EVAL 失敗狀態 F_c4 上，算 D_W(f; θ_r) 的分佈。note 由 θ_r 產生，operator 釘在 φ_0。另外再算一個**固定 solver 版**：把 ΔW 套在 θ_R 上。這樣可以把「編輯能力」與「編輯後解碼對 ΔW 的共適應」分開。
  - S 版本：在 C*_eval 與 H_Q 上算 Q_fixFIX 與 Q_noFIX。
- **c4b（WHEN）**：π_{θ_r}(SE|f) 對 sign(D_W(f)) 的 AUROC 與 Brier，同時也報固定 solver 版。
- **c4c（PERSISTENT）**：每個 lattice checkpoint 跑 128 個 session；每個 session 用該 session 接受的編輯做 consolidation，得到一個候選，再在 H_c4（512 題 × 4）上做配對評分。

**每個量都報的統計**
- 平均配對增益 μ_r，CI 以題目為群集計算。
- 顯著為正的比例，以 empirical-Bayes 收縮估計。
- harm rate。
- 截斷與重複的變化量。
- LOOP-FIX 佔比。

**不算數的指標**：trigger 次數、record 長度、LoRA 範數、重複使用之 gate 上的增益。trigger 次數和「wait」一樣只是詞彙標記（「wait」的計數上升見 [2501.12948](https://arxiv.org/abs/2501.12948)；視為詞彙標記是本文判斷）。

**湧現的判定**
- **參考支撐**：同預算下最好的 placebo 臂（§3.8）。
- **判準**：對這個參考套用 Part A 的 E1–E6。
- **E4 的特別規定**：若要用「bundle 是否通過 confirm」這條二元序列，必須用同一批題、同一批樣本，並先做功效檢查。每代 P(commit) 只有約 0.05–0.25，這條序列幾乎全是 0，所以**幾乎不可能合法地判為 HIDDEN**。

**兩條時間軸**
1. 一般 THOR GRPO 的 round：用 few-shot 提示產生 record 或 note，不加 format adapter，量的是**潛在**能力；格式正確率另列為詞彙層級序列。
2. RLWSC 自己的迭代或世代：量的是**訓練後**的能力。

**規模問題**
- 把「自我編輯隨規模湧現」改成有不確定度的劑量反應：每個 checkpoint、每個尺寸（1.5B、7B、Qwen3-8B、非 Qwen 家族），各用數百個狀態量測。
- 目前的證據很薄：
  - [2611.21885](https://arxiv.org/abs/2611.21885) 每個較小尺寸只有 1 個 session，且 27B 那次 session 的 token 預算是 4,096，比較小尺寸更小，讓它能跑更多測試；
  - [2611.31117](https://arxiv.org/abs/2611.31117) 與前者同一第一作者、同一模型家族，27B 有 4 個夜晚，較小尺寸只有 1 個；
  - 只改 context 的版本（[2611.23219](https://arxiv.org/abs/2611.23219)）每個家族 2 個模型、3 個 seed。

### 4.2 辨識 c4 的湧現時刻（沿用 Part A 的 I1–I3）

- **deficit 窗口**：在窗口內 operator 變成 no-op，token 照常發出，但 ΔW=0。若結果改變，只能說明 c4 因果地依賴「編輯訓練通道」，**不能**說明 c4 何時湧現。
- **placebo**：在 round 內置換 D_W，或置換 record 的 reward。
- **replay**：從 lattice 狀態重跑，給出 onset 的分佈。
- **排程事件**：φ_version 升級、3a→3b 切換、每一次 ReST-EM 迭代、每一次 commit，都寫進 `events.jsonl`。若 onset 與 φ 升級重合，就不歸因於政策。

### 4.3 用 A 的指標當 B 的 gate

- **Stage 1 screen**：在難題上看逐題的 Δl_r 與 log PassUntil 差值，做序貫配對檢定。它**永遠不能單獨成立**，因為 log-prob 可以靠風格收斂來刷。
- **Stage 2 confirm**：依 §3.7，在 fresh hidden 題上看二元通過率，並檢查 retention、KL 與迴圈。
- **commit 開關**：Part A 的定位器是事後的，原因有三：Est-H 在 round 上是雙向的、E3 需要 τ 之後再看 m 個 round、I1–I3 的成本約等於一次 run。所以它**不能**當線上開關，只剩兩種用法：
  - (a) **事後認證**：只有一個凍結的 θ_k 被認證後，才進入 Phase 4 開始 commit。認證條件是 c4 依 E1–E6 已湧現，並在 1.5B 通過 I1–I3；在 7B 則達到 CORRELATIONAL CANDIDATE。
  - (b) **另建 causal 版本**：單向的 Est-H 加上 always-valid 序貫檢定。這完全是提案，尚未驗證。
- **commit 開始之後**：同樣的 Tier (ii)/(iii) 串流負責監測兩種情況，任一出現就 rollback：
  - 先升後崩（[2508.05004](https://arxiv.org/abs/2508.05004)）；
  - 連續編輯造成的漂移（[2401.07453](https://arxiv.org/abs/2401.07453)）。

### 4.4 B 回饋 A

- 已 commit 的 bundle 是在已知世代上對權重的介入，相當於 7B 尺度的「植入 onset」，可用來檢查定位器的解析度與誤報率。但 P(commit) 很低，這種樣本會很少。
- anchor-only 的 commit 可當人造負例。
- H 的 fork 會產生每個狀態、每個 round 的密集效果量。
- ToolMod-SE 的 oracle 能給出 c4 的 τ*。它只能驗證機制，因為設計上 episode 內的好處是內建的。

---

## 5. 路線圖（go/no-go 與粗略算力）【估計】

| 里程碑 | 內容 | go/no-go 準則 | 算力 |
|---|---|---|---|
| M0 | repo 衛生與 logging，包含：5 個 breakpoint、`engine_seed`、token-id dump、group summary、`logprobs=20`、`events.jsonl`、probe mode。單元測試包含：resume、placebo、token round-trip。 | 所有單元測試通過：resume 後接下來 3 個 batch 一致；placebo 確實改變 advantage；SE 的 offset 正確。 | CPU，加少量 GPU |
| M1 | Stage −1 pilot，用既有 checkpoint。 | 有候選變化點才繼續；沒有就報告「只有 sharpening」並停止。 | 約 20–50 GPU-h |
| M2 | ToolMod（CPU）＋建 probe set。 | F1–F3 通過；若失敗，負面結果本身就是交付物。 | CPU 數天；probe 約 600 GPU-h |
| M3 | 1.5B 的 instrumented runs、zoo、完整辨識協定。 | I1 決定性檢定；Est-H 以未植入 run 跑 V1–V4；能否得到 IDENTIFIED。 | 單節點數週；zoo 3–6k GPU-h |
| M4 | 7B instrumented run、Tier (ii)/(iii)，以及 1–2 個候選的縮減協定。 | 標籤至多到 CORRELATIONAL CANDIDATE。 | run 3–8k、量測 3.5–4.5k、每個候選 3.4–9k GPU-h（串行） |
| B-M0 | 共用的 THOR-C dump、OP/RL/EVAL 切分、hidden 題池、用 A/A 量 σ_d。 | 去污染後的 hidden 題至少約 36k；不足就降低 G_max 或放大 MDE。 | 單節點約 0.5 天，加上資料工作 |
| B-M1 | H1：先 1.5B，再 7B。 | 符合 §3.3 的通過準則；若與 span 無關的 ΔW 打平，就停止 H。 | 1.5B 約 2–3 天單節點；7B 數百 GPU-h |
| B-M2 | S bundle pilot（7B）。 | TOST 停損：(bundle − max(anchor-only, 等算力 GRPO)) 的 90% CI 若整個 < +1 pp 就停止。 | 約 700 GPU-h |
| B-M3 | 在 1.5B 對通過的那個設計做 RL。 | H：S1–S3 成立，含 sandbagging 防護；S：confirm 增益同時勝過 anchor-only 與等算力 GRPO 對照。 | H 約 3–5 天單節點；S 數千 GPU-h |
| B-M4 | 7B 的 RL、commit stream、遞迴測試。 | H：S4；S：Rec0–Rec5，且具足夠功效、3 個 seed。 | H 約 1.3–1.7 個 run 加上 stream；S 從 6–7k（縮減版）到約 30k GPU-h |
| A×B | 跨 round 與跨尺寸定位 c4 的湧現。 | 得到含 CI 的劑量反應，並通過 §4.2 的辨識。 | 含在 M3/M4 內；另外每個 lattice checkpoint 約 41k 條續寫 |

---

## 6. 風險與開放問題

**Part A**
- 在調查範圍內，沒有論文在約 7B 的 RL 中因果地辨識出湧現時刻；本文的辨識也只在 1.5B 可行。
- THOR 是 SFT-then-RL，R1 可能本身就是 RL 訓練過的模型，所以很可能只有 sharpening。
- replay 可能近乎決定性，也可能低估路徑相依。
- 可能根本沒有關鍵窗口。
- LLC 在 7B 是 ill-posed。
- 對 TIR 數學，沒有公認的連續指標；Δl_r 的混淆可能無法完全去除。
- 預算的瓶頸可能是串行的 7B replay，而不是 GPU 數量。

**Part B**
- H1 很可能為假：ΔW 只帶來 note 或 context 已有的東西，或者只是一個模式開關。
- 答案洩漏。
- S 與 anchor replay 或 GRPO 之間可能沒有差別；ReST-EM 在 APPS 上第 1 次迭代之後就開始退步（[2312.06585](https://arxiv.org/abs/2312.06585)）。
- template 可能塌縮。
- 在合理的 1–2 pp 效果量下，gate 的功效不足。
- hidden 題不夠。
- 遞迴大概無法被證明。
- WSP 的證據幾乎都來自 Qwen3.5/3.8 的 DeltaNet；依賴 linear-attention 參數的編輯無法直接移植，其餘能否移植未經測試。
- 解開迴圈與執行衛生，都可能偽裝成能力提升。

**安全**
- 「token→持久權重」這條通道本身就可以攜帶選擇性後門。
- note 可能形成隱寫通道：同一 note 的改寫若得到差異很大的 ΔW，就應標記。
- sandbox 與共置服務之間的隔離尚未驗證。

**工程**
- vLLM 0.8.5 的下列行為都未驗證：
  - `skip_special_tokens` 的預設值；
  - 整數型的 `stop_reason`；
  - per-prompt 的 `lora_request` list；
  - `bad_words`；
  - 以 adapter 為鍵的 prefix cache。
- 多 adapter 情況下的吞吐量與記憶體。
- sandbox 負載：continue-after-fail 加上 fork 之後會成倍增加。

**開放問題**
- RL 時期的轉變沒有事前的臨界理論。
- 如何從單一軌跡加上 replay，便宜地估計每一步的成功機率。
- 權重差讀取器能否偵測新出現的推理能力。
- 新穎性只來自有限的調查，可能已有同期工作。

---

## 7. 附註：repo 觀察【repo 已核對，commit `eeabad0`】

1. **未防護的 `breakpoint()` 共 5 個，不只在 `fit()` 裡**：`main_ppo.py:45`、`dp_actor.py:229`（在 `update_policy` 中，每個 worker、每個 round 都會觸發）、`ray_trainer.py:1097/1125/1130`。修法是在 `main_ppo.py:31` 的 `ray.init(runtime_env={'env_vars': ...})` 加上 `PYTHONBREAKPOINT=0`，並在 `run_code_grpo.sh` 中 export。
2. **初始權重與任務說明不完全一致**：`model_path` 是另一個 run（`train_v1.4_filter_maxcall_1_rftloss_offpolicy`）的 `global_step_36`，不一定就是「SFT 之後的 Qwen-Math-7B」，所以 R0 與 R1 要分開量測。
3. **`token_level_scores` 被賦值兩次**：約 1195 行，以及在 old_log_prob 之後的約 1355 行。約 1138 行只是 REMAX 的 baseline。任何 reward 介入都必須放在最後一次賦值之後。
4. **seed 與 SamplingParams**：`LLM(seed=42)` 寫死在約 173 行。約 190–192 行會把所有符合 SamplingParams 屬性的 config 鍵複製進去，所以不能用 `rollout.seed` 這個名字。
5. **`_save_samples` 的限制**：用 `skip_special_tokens=True` 解碼；在 filter 之後才 dump；uid 隨機；pass-optim 列的 metadata 來自 `batch_dict` 的前 k 列（約 1166–1171 行）。
6. **`filter_code` 的行為**：
   - 第一次失敗就停止續寫（約 209 行）；
   - 若保留不到 `thred_num=ceil(0.5×16)=8` 條，整組清零（約 786、821 行）；
   - `execution_passes` 是平均值 cast 成 long（約 450 行），任一區塊失敗就是 0；
   - 沒寫 code 的 pass-optim 續寫，`execution_passes` 被設為 1.0（約 442–443 行）；
   - `naive.py` 約 65 行把 pass_optim 列的分數直接設為 `execution_passes`。
7. **`postproc_observation` 的行為**：只有含 `Error` 時才保留最後一行；長度 ≥256 截成 head-128 + `...` + tail-128。成功但沒有輸出時，會被改寫成 `timeout_decorator.TimeoutError: 'Timed Out'`，並且 `execution_pass=0`。
8. **驗證設定**：`validate=True` 會覆寫成 temperature 0.6、n=`sample_n`（預設 4）。
9. **resume 與 checkpoint**：
   - resume 後 `for epoch in range(total_epochs)`（約 1105 行）會從 0 重新計數；
   - `remove_previous_ckpt_in_save: False` 是預設（`ppo_trainer.yaml:180`），所以既有 run 很可能每個 round 都存了完整狀態，這讓 Stage −1 pilot 有機會做；
   - shard 依 world_size 與 rank 命名，所以 replay 需要相同的佈局。
10. **RefPolicy worker**：兩個 KL 係數都是 0，因此 `main_ppo.py` 約 77–80 行**不會**建立 RefPolicy worker。因此沒有 ref log-prob 的計算可以省。
11. **LoRA 只有骨架**：`vllm_utils.py` 定義了 `VLLMHijack`，但 `hijack()` 從未被呼叫；`fsdp_workers.py` 沒有 LoRA；`requirements.txt` 釘選 `vllm==0.8.5`。
12. **sandbox 位置**：`sandbox_url=http://127.0.0.1:8080/run_code`，與訓練跑在同一個節點；`SandboxFusion/run_sandbox.sh` 只有 `hostname -I` 與 `make run-online` 兩行，沒有任何隔離設定。
13. **架構**：Qwen-Math-7B，以及 `swift/sft_demo.sh` 的 Qwen3-8B，都是標準 softmax attention，沒有 `dt_bias`、`A_log`、`linear_attn.out_proj`。因此：
    - 2611.21885 session 8（提高 time-step bias）、Self-WSP（layer-0 `A_log`）、2611.33133（`linear_attn.out_proj` 的常數通道）這些編輯都無法直接移植；
    - fast-weight 的框架（[2102.11174](https://arxiv.org/abs/2102.11174)）只在 linear-attention/DeltaNet 層上才是原生的；
    - 在 THOR 上，任何寫入都是對 MLP 或 `o_proj` 的外部寫入。
