# 核心研究思想與新一代自演進神經網絡架構藍圖

> 權威設計文件｜繁體中文｜第一版：2026-12-04
> 對應原始需求：主人《核心研究思想與新一代自演進神經網絡架構藍圖》七大章節，經 gemini-沟通 轉述。

## 0. 這份文件是什麼、怎麼讀

這份文件把主人的七章研究思想，連同本機 18 輪封存實測得出的工程約束，整理成一份可以直接照著做的設計文件。讀者是主人，以及之後接手的其他 agent。

建議閱讀順序：

1. 先讀本節的**規模聲明**，知道現在這套程式能說明什麼、不能說明什麼。
2. 讀第 1 節「七大章節」。每章固定四小段：主人的原始思想、實測校準約束、落地位置、目前狀態。
3. 對照第 2 節「18 輪留存／淘汰映射表」。每個實測數字都能在 `dashboard/data/keep_cut.json` 用 `file` 與 `path` 取回原值。
4. 第 3 節「四大支柱介面圖」說明實際落地的類別怎麼接、橋接到哪個既有符號。
5. 第 4 節「怎麼執行」列出測試、示範與看板的指令。
6. 第 5 節「演進路線」與第 6 節「紅線與工程防坑檢核表」是動手前的清單。

相關檔案：

| 檔案 | 內容 |
|---|---|
| `BLUEPRINT.md`（本檔） | 七大章節、留存／淘汰映射表、介面圖、路線圖、檢核表 |
| `docs/BLUEPRINT_SPEC.md` | 各類別的契約（用途、參數、回傳、形狀、守住的約束、對應測試、已知限制），依實際程式碼撰寫 |
| `dashboard/data/keep_cut.json` | 18 輪留存／淘汰的結構化資料，看板與本檔表格的唯一來源 |
| `docs/DUAL_5090_HANDOFF.md` | 主人與溝通者已做出的 Keep／Cut 判定與雙 5090 分工（本檔照原樣引用，不改判） |
| `runs/` | 19 份 SHA-256 封存的實測 JSON（**唯讀**） |

### 規模聲明（請務必先讀）

- `traditional/`、`network/`（含 `formula/`、`utils/`）、`RL/`、`RSI/` 四個套件是**小規模機制示範**：在 CPU、幾百到幾萬個參數、程式產生的合成資料、少數種子上，驗證「這個機制的程式邏輯確實會動、而且有對照組」。它們**不是研究結論**，也不能用來宣稱任何方法在真實模型上有效。
- 18 輪封存實測同樣有限：大多是小型合成任務，少數用真實 Qwen3.5-0.8B，通常只有 3 個種子。協調者先前的獨立審計（四套實驗）結論是「數字可信、可重現，問題在解讀與匯報」。本檔引用時保留這些限制，不升級結論。
- 文中「已證偽」「勝過」等字眼，指的都是**在該輪的設定與預算下**，不外推。

---

## 1. 七大章節

每章的「實測校準約束」只列封存 JSON 支持到的程度。逐句核對結果見 `keep_cut.json` 的 `request_claim`、`claim_check` 與 `claim_check_note` 欄位。「目前狀態」分三級：**已有小規模機制示範**、**只有介面**、**尚未實作**。「目前狀態」依四個套件實際落地的程式碼與示範輸出撰寫（種子 0、CPU），沒有效果或不穩的部分照實列出，不比實作者的回報更樂觀。

### 第一章　底層哲學與核心原則

**主人的原始思想**

1. **拒絕偽遞歸自我改進（真 RSI 的定義）。** 外掛一個外部技能（skill）或改寫 prompt 毫無意義。真正的 RSI 必須發生在神經網絡內部：自我演化、神經元編輯、權重自更新。
2. **純粹黑箱主義。** 不需要仿生，真正的智能只來自黑箱。
3. **空間優先的全網絡進化與狀態回溯。** 不再單純追求性能比。只要狀態與儲存空間足夠節省，就把全部組件視為可進化、可狀態回溯的神經網絡。

**實測校準約束**

- 需求書原句：「18 輪中有 4 次無約束黑箱跨分佈 OOD 負遷移，故黑箱更新必須置於低秩子空間、模組隔離或外部客觀驗證腳手架之內。」
- 核對結果：**部分支持**。沒有任何一份封存 JSON 記錄「4 次」這個計數，但可逐輪找到多個黑箱或學習型元件的跨分佈負遷移：
  - `forward_only`：權重搜尋器在輸出翻號 OOD 上的 query MSE 比 MeZO 高約 3.79；梯度猜測器在未見下游的隱層餘弦約 −0.08。
  - `failure_driven_seq`：未見組合 −2.22 pp。
  - `hutter_nlu`：B 組由 15/24 降到 13/24。
  - `lottery_ternary`：跨寬遷移 0/6。
  
  依計法不同，數量不一定恰好是 4。後半句「必須置於低秩子空間、模組隔離或外部驗證」是由這些負例推出的**設計處方**，尚未有對照實驗直接證明。
- 與「空間優先、狀態回溯」一致的正面實測：
  - `echo_replay`：HEL 辛可逆動力學的峰值輔助儲存約 8.2KB，且與 BPTT 等效；低精度讀加 FP16 寫的狀態分離可行。
  - `real_opt_watchdog`：Adafactor+AutoClip 的持久狀態約 224KB，加上低頻快照回滾。

**落地位置**

黑箱更新的三種約束，分別由以下元件承擔：

| 約束 | 元件 |
|---|---|
| 低秩子空間 | `RL/low_rank.py` 的 `LowRankLinear`、`LowRankUpdater` |
| 模組隔離 | `network/utils/bridges.py` 橋接的隔離 SwiGLU 專家與 CREST-Margin 路由 |
| 外部驗證 | `RSI/guard.py` 的 `AIScaffoldingGuard` |

狀態回溯由兩處負責：`RL/watchdog.py` 的 `SnapshotWatchdog`（`snapshot_interval` 預設 8），以及 `AIScaffoldingGuard.review_edit` 的逐位回滾。

**目前狀態：已有小規模機制示範（狀態回溯、低秩、外部驗證）；整網絡演化尚未實作**

- **狀態回溯**：
  - `RL.demo` 的看門狗在第 25、45 步注入故障，各回滾一次，不做任何額外前向探針（`extra_forward_probes = 0`）。最終 loss 0.188，沒有看門狗的對照是 0.295。
  - `RSI.demo` 的每次回滾都通過逐位相同檢查。
- **不足之處**：
  - 看門狗靈敏度有限：故障幅度降到 1.0 時，2 次注入只抓到 1 次。
  - 單張快照約 7.8KB，其中 5,056 B 是 CPU 亂數狀態。這是原版 `CheckpointStore` 的設計。
  - 回滾會丟掉最近一張快照之後的進度。
- **尚未實作**：「全部組件可進化」的整網絡演化，以及「黑箱更新一定要放進低秩、隔離或外部驗證」這條處方的直接對照實驗。

### 第二章　自研學習型優化器與正向／低秩更新機制

**主人的原始思想**

1. **正向傳播優化器 ＋ 異常回退機制（方案 ①）。**
   - 用正向估算，結合單次反傳錨點，訓練出穩定的更新器。
   - 訓練中 loss 出現異常時，執行 `n` 次傳統機器學習或標準梯度方法修正；若無明顯改善，就觸發早停。
   - 之後接上貝葉斯優化器，結合超參數搜索與早停。
2. **正向梯度估算 ＋ 類 LoRA 平緩更新。** 針對超參數與狀態相關的神經元做搜索，在類 LoRA 的低秩子空間（例如 `rank=4~8`）中平緩、高效地更新權重，並接早停檢查。
3. **外掛穩定機制。** 用外掛的穩定層來穩定訓練。

**實測校準約束**

- 「全參 80% 純前向替反傳在等牆鐘下輸給純 20% 反傳」：**部分支持**。`wild_path_lab` 在等牆鐘下 4 勝 0 平 14 負。但「必須鎖定低秩子空間才能同時壓低方差與峰值顯存」沒有對照實驗，是處方。`RL/` 的低秩更新器會實測「低秩子空間前向估算」與「全參前向估算」的估計變異數，作為小規模佐證。
- 「可訓練 <2KB 神經穩定器輸給無參數 AutoClip」：**支持**。`stabilizer_ufr` 在 2048 B 預算下，舊域 2 勝 10 負、新域 4 勝 8 負。因此外掛穩定層必須是**無狀態硬規則或統計量裁剪**，不可有會隨壞梯度漂移的可訓練參數。
- 其他相關負例：
  - `forward_only`：學習型梯度猜測器在未見下游的隱層餘弦約 −0.08，擬合 PEPITA 3 種子全輸。
  - `learned_lowmem_optim`：學習型損失預測優化器在微調與預訓練都沒有穩定勝過骨架。
  - `se_minimal`：2D 傅立葉低頻參數更新不比隨機頻點好。
  
  結論：在本機實測範圍內，**「學出來的更新規則」至今沒有一輪勝出**。正向估算只適合當低秩子空間裡的方向估計，不適合拿來全面取代反傳。
- 正面：`se_minimal` 的低秩梯度空間更新新目標最高，但主因是它拿得到梯度。`real_opt_watchdog` 的看門狗在持續退化工況 3/3 早停並回滾。

**落地位置**

- 異常回退：`traditional/` 的 `TraditionalFallbackCorrector`（`n` 次標準梯度修正，無改善即早停），以及線性／嶺回歸閉式修正器。
- 同預算對照：`traditional/` 的 `LitmusBaselineEvaluator`，強制在同牆鐘、同字節或同前向次數下比較，預算不等就拒絕比較。
- 低秩平緩更新與超參搜索：`RL/` 的類 LoRA 低秩更新器（rank 4～8，支援反傳與成對微擾前向估算），以及代理模型序列式超參搜索加早停（與隨機搜尋同試驗數對照）。
- 外掛穩定層：`network/utils/` 的 `StatelessGuardNorm`（無參數、無緩衝）。

**目前狀態**

**目前狀態：已有小規模機制示範（異常回退、照妖鏡、低秩、超參搜尋、無狀態穩定層）；方案 ① 完整管線尚未實作**

- **異常回退**（`traditional.demo`，合成資料 128～256 筆、單一種子）：
  - 權重被打亂造成 loss 暴增：修正後判為 `recovered`，loss 54.8 → 7.78。但仍遠高於異常前的 0.00273，只比觸發點明顯下降。
  - 純雜訊停滯：`early_stop`，權重還原。
  - NaN 且沒有快照：`early_stop`。
  - NaN 且有快照：先還原快照再修正，`recovered`，loss 0.315 → 0.072。
- **照妖鏡**：前向次數預算 60 下，MLP 的留出 MSE 0.845 勝過嶺回歸的 1.072。預算不等時拒絕比較，並說明「候選 60、基線 40」。
  - 示範只比了前向次數預算；牆鐘與狀態位元組預算只由單元測試（假時鐘）覆蓋。
  - 前向次數把一次小批次前向與一次閉式解都算成 1 次，實際運算量並不相同。
- **低秩**（`RL.demo`）：
  - 規模：rank 4、凍結 3,152 個基礎參數、可訓練 704 個。合併前後最大差 4.2e-7。
  - 反傳：留出 test loss 0.0774 → 0.000133。
  - **純前向估算訓練輸給反傳**：test loss 只到 0.00662（約高 50 倍），還多花 4,800 次前向。
  - 前向估計的正規化 MSE：低秩 909、全參 2,625。這個優勢主要來自維度較少（704 對 3,152）。
- **超參搜尋**（3 種子 × 12 次試驗）：
  - 驗證集平均最佳：代理 0.0621、隨機 0.1309；選出的設定在 test 上：0.0544 對 0.1058。
  - 但代理只在 1 個種子勝出。目標函數在開發中改過一次（第一版下代理輸給隨機），資料重抽後結果也跟著變，所以**不足以下結論**。
- **無狀態穩定層**（`network.demo`）：沒有參數也沒有 buffer。
  - 單列放大 100 倍時，只把那一列由範數 265 縮到 16.4。
  - **整批一起放大 100 倍時，相對規則不會觸發**，必須另設絕對上限 `max_row_norm`。
  - 對照：AutoClip 只要把歷史縮小 100 倍，同一步的裁剪係數就由 1.0 變 0.604，證明它依賴歷史。
- **尚未實作**：
  - 「單次反傳錨點訓練出穩定更新器」這條完整的方案 ① 管線。
  - 貝葉斯優化與訓練迴圈的整合。
  - 異常回退目前只用普通 SGD。

### 第三章　基礎架構革新：H-Net 動態分詞與跨架構元演化

**主人的原始思想**

1. **廢除傳統分詞器，引入 H-Net 管線：**`輸入 -> H-Net（動態分塊分詞，離線可接程式碼輔助監督） -> emb -> xN block（內部注意力／特徵層） -> LM Head -> 輸出`。
2. **跨架構演化搜索（Next-Gen 架構）。**
   - 把 Transformer、Mamba、LNN（液態神經網絡）等放進統一網絡。
   - 以各自的優缺點，以及狀態過大、時間複雜度過高等問題，作為正負樣本，演化出新一代架構。
   - 實驗落地優先從捲積（CNN）圖像識別任務切入：好訓練，也好做對照。

**實測校準約束**

- 「評測指標必須強制鎖定 BPB，嚴防動態分塊切碎詞元刷低表面 per-token loss」：**部分支持**。`tlc_rote_sparc` 的 LM 軌已用位元組級 NLL 評估，但 18 輪裡**沒有任何 H-Net 或動態分塊實驗**，也沒有「切碎詞元刷分」的對照。這條是防作弊紀律，本次由 `compute_bits_per_byte` 的測試直接示範：同一段文字切得更碎時，每詞元 loss 會變好看，BPB 不會。
- 「優先從 CNN 切入，解決小序列任務難收斂、弱點標籤雜訊大」：**部分支持**。`failure_driven_seq` 的所有方法精確率只有約 0.15～0.26，預先固定的弱點暴露 gate 未通過，合格弱點數為 0，弱點負樣本超算子在未見組合 −2.22 pp。但「改從 CNN 切入」本身尚未有封存實測。
- 其他：`hutter_nlu` 證明在凍結 Qwen 上外掛表層詞元級 Hutter-Mixer 作通用 NLU 不可取（B 組 15/24 降到 13/24）。

**落地位置**

全部在 `network/utils/`：

- `DynamicHNetChunker`：位元組輸入 → 動態邊界 → 區塊向量 → 若干層 → 預測頭的最小骨架。
- `compute_bits_per_byte`：以原始位元組數為分母。
- 跨架構候選算子統一包裝：注意力、類 Mamba 狀態空間、類 LNN 液態、卷積四種最小實作，統一回報參數、狀態位元組與耗時，並把「狀態過大、時間過長」記成負樣本標籤。
- CNN 合成圖像基準介面：附隨機猜測基準線。

**目前狀態**

**目前狀態：已有小規模機制示範（BPB 分母規則、最小 H-Net 骨架、四種候選算子、CNN 基準）；H-Net 預訓練與演化搜索器尚未實作**

數字都來自 `network.demo`，單一種子、CPU。

- **BPB**：留出文字 69 位元組。
  - 粗切成 7 個詞元：每詞元 loss 8.70。細切成 69 個詞元：每詞元 loss 0.883。
  - 兩者的 BPB 都是 1.2736，完全相同。
  - 注意：這是連鎖律的必然結果。它示範的是「分母必須是原始位元組數」，不是兩種分詞器實際訓練後的比較。
  - 訓練文字上的 BPB 是 0.161，已經過擬合。
- **`DynamicHNetChunker`**：最小版。沒有 H-Net 的壓縮比輔助損失與平滑去分塊，邊界門檻固定。
- **候選算子**（d = 16、長度 16～128）：
  - 注意力：狀態位元組隨長度線性增長（2,048 → 16,384），被標成 `state_too_large` 與 `state_grows_with_length`。
  - 最小 SSM（512 B）、最小液態（64 B）、卷積（192 B）：狀態固定。
  - SSM 與液態都標 `minimal=True`，不代表 Mamba／LNN 的完整實作。
  - **在 ≤128 的長度內量不到注意力的超線性時間增長**：小長度下被 Python 迴圈的固定開銷蓋過。
- **CNN 基準**：合成 12×12 線條圖、4 類、訓練與留出各 256 張，隨機猜測 0.25。
  | 候選 | 留出準確率 | 訓練準確率 |
  |---|---|---|
  | 小 CNN（700 參數） | 0.695 | 0.738 |
  | MLP（2,388 參數） | 0.484 | 0.988（過擬合） |
  | 列序列 SSM | 0.508 | 0.734 |
  | 列序列注意力 | 0.508 | 0.633 |
  | 打亂標籤的 CNN 對照 | 0.301 | 0.289 |
  
  不同種子間差異約 ±0.13：測試設定下 CNN 在種子 0～4 介於 0.52～0.79。
- **尚未實作**：真正的 H-Net 預訓練、跨架構「演化搜索」本身。目前只有統一包裝與負樣本標籤，沒有搜索器。

### 第四章　500M 模組化預訓練與多專家融合管線（對接 TLC 衝 ICML 主線）

**主人的原始思想**

1. **主力優化器。** 直接採用已實測奪冠的超低狀態優化器：原版 `Adafactor + AutoClip`。
2. **5 專家拆分訓練（總計 500M 規模）。** 寫作、寫詩、中文、英文、翻譯器。
3. **合併與工具能力進階。** 打標籤區分專家後，支援兩條對照軌道：
   - 軌道 ①：模組化組裝防崩（`隔離 SwiGLU + CREST-Margin 無 Oracle 路由 + SPARC 獨立分區讀出校準`）。
   - 軌道 ②：物理折回單稠密模型（`負面排斥 Sep-CMA-ES 黑箱合併 + W-REINFORCE/CW-NSR`）。

   再沿 `全參 -> LoRA -> JIT RL` 的路線獲得工具能力。

**實測校準約束**

- **優化器**（`real_opt_watchdog`）：「原版 Adafactor + AutoClip，48k～229KB 級狀態，勝過 V2 與 AdamW」**部分支持**。
  - 支持的部分：真 Qwen3.5-0.8B 頂層 LoRA、3 種子下，終點留出 NLL 1.1302，低於 V2 的 1.1318 與 AdamW 的 1.6027；峰值持久狀態 229,440 B。
  - 保留的部分：對 V2 只差約 0.0016，兩者嚴格正確題數相同，比較準確的說法是「不輸且狀態減半」。「48k」下限在封存 JSON 中找不到對應數字。
- **路由**：「必須支援正交能力軸映射或多標籤軟激活向量，防止互斥單標籤引發專家表徵搶奪」**封存資料中找不到依據**。18 輪沒有「語種軸 × 任務軸」交叉的實驗。最接近的 `v2_followup` 中，軟混合與硬 Top-1 路由的未見組合準確率幾乎相同（0.6603 對 0.6605），審計也指出相關說法混用了評估密鑰。這條是**設計處方**。本次由 `RL/` 的五專家路由測試補一個小規模對照：交叉樣本上，互斥單標籤會讓其中一軸拿不到訊號。
- **軌道 ①**（`tlc_rote_sparc`、`v3_bio_transfer`、`efficient_train`、`synthesis_v2`）：
  - SPARC 獨立分區讀出把舊類準確率由 0.432 提到 0.890，舊類被判成新類的比例降到 0.034。
  - CREST-Margin 路由的舊樣本誤觸發率最低（0.073），0/12 坍塌。
  - 隔離專家 0/12 坍塌。
  - 被淘汰：SPARC 分區局部反饋、ROTE 慢路由提交、獨立 EPD、ICER 側抑制、單獨 rank-4 保護子空間（坍塌率 100%）。
  - 審計提醒：隔離專家的 0/12 近乎結構性，路由 99.79% 只算分佈內輸入。
- **軌道 ②**（`blackbox_tlc_nsr`）：
  - Sep-CMA-ES 合併可物理折回單一稠密模型，折回等價 gate 通過。
  - 但在 0.8B、每臂 96 條 rollout 下，負面排斥與標準 Sep-CMA-ES 三種子全平手，四種 RL 都沒有推高留出 pass@1。
  - 交接文件的處方：先把單專家訓強（本域 pass@1 至少高出底座 20 pp），rollout 擴到 1,024～4,096 條。

**落地位置**

- `RL/`：
  - `RL/optimizers.py`：Adafactor+AutoClip 的橋接，回報狀態位元組，與 AdamW 並列。
  - `RL/router.py`：五專家多標籤軟路由器 `MultiLabelSoftRouter`（寫作／寫詩／中文／英文／翻譯，各自獨立激活強度）。互斥對照是 `SingleLabelRouter`，橋接 `RoteRouter`。
  - `RL/blackbox.py`：Sep-CMA-ES 與 CW-NSR 的橋接，只匯入元件，不呼叫 runner。
- `network/utils/bridges.py`：EfficientFFN（`FusedSwiGLUMLP`）、CREST-Margin（`CrestMarginExpertRouter`）、SPARC 讀出頭（`PartitionedReadout`）的橋接。

**目前狀態：已有小規模機制示範（優化器與路由、兩軌元件可在小問題上跑通）；500M 五專家與真實規模兩軌對照尚未實作**

- **優化器**（`RL.demo`，6,792 參數的 MLP）：Adafactor+AutoClip 的狀態 1,728 B，AdamW 54,360 B。這裡只比狀態大小，沒有比收斂品質。
- **五專家路由**（留出交叉樣本 104 筆）：
  - 兩軸專家強度都 ≥ 0.5 的比例：多標籤軟路由 1.0，互斥單標籤 0.0。
  - 初始化時語言專家 logit 的推力：軟路由 +0.49，單標籤 −0.20。
  - 限制：用的是合成原型特徵，不是文字。單標籤的失敗是 softmax 互斥的結構性結果，示範的是結構差異，不是真實語料上的效能。
- **軌道 ① 橋接**（`network.demo`）：
  - FusedSwiGLU 與未融合版本的最大差為 0.0。
  - CREST-Margin 能路由到專家，或退回 base 輸出。
  - **SPARC 讀出頭只用隨機小張量驗證可執行，沒有示範校準效果。**
- **軌道 ② 橋接**（小線性問題）：
  - Sep-CMA-ES（8 維、30 代）把 dev loss 從 0.567 降到 0.177。
  - **seed 0 的 test 上是 0.1785，沒有勝過直接任務算術的 0.1775**（seed 1、2 有勝）；它只比基礎模型與均勻平均（0.261）好。
  - 沒有使用原版的 `FailureFeedback` 負面排斥。
  - CW-NSR 在小線性賭局上，3 種子平均留出準確率：
    | 方法 | 留出準確率 |
    |---|---|
    | stage1 | 0.358 |
    | GRPO | 0.646 |
    | PSR | 0.684 |
    | NSR | 0.618 |
    | CW-NSR | 0.656 |
  - **CW-NSR 與 GRPO 的差（+0.010）小於種子間標準差（約 0.052），不能視為有差**；表現最好的反而是只用正樣本的 PSR。
  - 沒有使用原版的 Qwen rollout、LoRA 折回與 KL 守門。
- **尚未實作**：500M 五專家預訓練、真實規模的兩軌對照、`全參 -> LoRA -> JIT RL` 工具能力路線。這些屬於 P0 在雙 5090 上的工作（見第 5 節）。

### 第五章　彩票路徑提取與符號化公式蒸餾【重點、核心優化空間與主要故事】

這一章是整套藍圖的主要故事。前四章提供可靠的訓練、穩定與組裝底座；第六章用這裡的「可解釋子電路」做自我編輯。第五章要回答的是：**一個訓練好的網路裡，負責某項能力的那一小段神經元，能不能被找出來、被寫成人看得懂的公式、再塞回去而不掉分。**

**主人的原始思想**

1. **激活驅動的彩票路徑直接合併。**
   - 以「特定問題實際激活的神經元」提取動態激活彩票路徑。
   - 把這條路徑直接合併進主模型，快速獲得某項專項能力。
   - 這條做法刻意繞開已證偽的「純靜態隨機初值 θ0 盲猜」。
2. **路徑模仿與顯式公式擬合（真知識蒸餾，`network/formula`）。**
   - 先對激活的神經元子路徑做行為模仿。
   - 再把它擬合成**顯式數學公式**，鎖定四類演算法子電路：算術、邏輯門、門控標量律、狀態衰減律。
   - 強制執行**物理回插手術（Plug-back Surgery）**：切掉或屏蔽原神經元子網，把顯式公式直接塞回原前向圖，端到端實測三個量：保真度、無損率、參數壓縮比。

**完整流程（設計）**

```
訓練好的網路 M（凍結）
  │  ① 對「特定問題」的輸入批 X_task 掛前向鉤子
  ▼
激活統計 → 選高激活神經元 → 結構化稀疏遮罩 S（第 ℓ 層的 k 個神經元）
  │  ①' 可選：把 S 對應的子路徑權重直接合併進同結構主模組，驗證取得能力
  ▼
子路徑函數 f_S : x ↦ h_S(x)
  │  ② 路徑模仿：小模型 g 去擬合 f_S，報告留出模仿誤差
  ▼
  │  ③ 符號擬合：在基函數庫（線性、多項式、有理分式、週期、指數衰減、門控組合）上
  │     做稀疏迴歸並自動剪項 → 公式字串 φ 與可呼叫算子 Φ
  ▼
  │  ④ 物理回插：把 M 中 S 的貢獻遮罩歸零，接上 Φ，得到 M'
  ▼
量測（全部在留出資料上）：
  - 只切不接的輸出誤差（證明這條路徑確實有用）
  - 接上公式後的輸出誤差（保真度）
  - 端到端任務得分保留率 = score(M') / score(M)
  - 實際位元組壓縮比 = 被取代參數位元組 / 公式編碼位元組（係數與項都算進去）
  - 手術可還原：還原後權重逐位相同
對照：錯誤公式（係數打亂、只留線性項）的保真度與保留率必須明顯較差
```

**實測校準約束**

- 「完美繞開已證偽的純靜態隨機初值 θ0 盲猜跨寬失效問題」：**支持**。`lottery_ternary` 中，只看 θ0 的置換等變彩票搜尋器，所有變體都沒有勝過全部逐層洗牌對照；跨寬遷移（2×64→4×128 LM）嚴格勝場 0/6。不過「激活驅動彩票路徑」本身**尚未有封存實測**，第五章的正面主張目前沒有任何一輪支持，只有反面排除了 θ0 路線。
- `fast_matmul` 的啟示：用神經網路連續擬合精確演算法（快速矩陣乘法），目標秩命中 0 次，連續解捨入後全部失敗；只有精確搜尋加精確有理數驗證找得到正確分解。所以在第五章的公式擬合裡，**「擬合誤差很小」不等於「找到了正確公式」**，必須在沒看過的輸入上驗證，並與錯誤公式對照。
- `lottery_ternary` 的三值 absmean 量化在 Qwen 單一權重張量的等字節誤差最低，可作為「被取代參數位元組」的另一種壓縮參考（只是診斷，不是端到端品質）。

**落地位置**

`network/formula/`：

| 類別 | 職責 |
|---|---|
| `ActivationTicketExtractor` | 前向鉤子收集激活、選子路徑、產生結構化遮罩、合併進主模組；鉤子用完移除乾淨 |
| `PathImitator` | 模仿子路徑輸出，回報留出模仿誤差 |
| `SymbolicFormulaDistiller` | 顯式基函數庫稀疏擬合與剪項，輸出公式字串與張量算子 |
| `PlugBackSurgery` | 遮罩歸零加公式回插，量測保真、保留率、壓縮比，可逐位還原 |

第五章在 `research_rl/` 裡沒有對應實作，所以以上全部是自行實作的最小版本，只依賴 torch，沒有橋接。完整流程串在 `network/formula/pipeline.py`（`run_case`、`run_merge`、`judge_status`、`check_form`）；示範用的小網路在 `network/formula/toy.py`（`TinyMLP`、`train_tiny_mlp`）。

**目前狀態：已有小規模機制示範（四類子電路、子路徑合併、可逐位還原的回插）；真實模型上尚未實作**

`network.formula.demo` 的設定：每個案例一個 `TinyMLP(d→64→1)`，約 257～321 個參數；訓練 2,048 筆、留出 1,024 筆、種子 0。彩票的選取規則是「只保留這些神經元時，輸出 NMSE ≤ 0.001 的最小集合」。

| 案例 | 狀態 | 彩票 | 擬合出的公式（留出 NMSE） | 回插得分保留率 | 位元組（取代／公式） | 錯誤公式對照 |
|---|---|---|---|---|---|---|
| 算術 y = 2·x1 − 3·x2 + x1·x2 | ok | 41/64 | −3.027·x2 + 1.967·x1 + 1.008·x1·x2 + 0.034·x2·exp(−2·x1) + 0.009（0.00015） | 0.9999 | 820／33 ≈ 24.8 倍 | 係數錯位：留出誤差 7.15、保留率 −5.98 |
| 邏輯門 XOR | ok | 12/64 | −64.3·x2·σ(x1) + 32.7·x2 − 0.755（0.0105） | 1.0 | 240／21 ≈ 11.4 倍 | 只用線性：1.00、0.498 |
| 門控標量律 y = x1·σ(4·x2) | ok | 13/64 | 0.971·x1·σ(4·x2) ＋小項（0.00028） | 1.0 | 260／33 ≈ 7.9 倍 | 只用線性：0.45、0.56 |
| 狀態衰減律 y = y0·exp(−0.7·t) | **imperfect** | 15/64 | 1.535·y0·exp(−0.5·t) − 0.552·y0 + 0.111·y0·t − 0.076（0.00079） | 0.9996 | 240／27 ≈ 8.9 倍 | 只用線性：0.12、0.88 |

其他結果：

- **子路徑合併**：把捐贈網路在問題 A 上的 20 個高激活神經元搬進主模組。
  - 主模組在問題 A 的留出 R² 由 −0.0008 升到 0.9988，原任務 B 維持 0.9998。
  - 改搬 20 個隨機非彩票神經元時，R² 只有 0.026。
- **還原**：四個案例回插後都能逐位還原（`restored_bit_exact = true`）。
- **模仿器**：留出 NMSE 介於 6e-5 和 1e-3 之間。

**沒有效果、不穩或需要保留看待的部分**（都已寫進示範的 `caveats`）：

1. **狀態衰減律的公式還原不完美。** 真實衰減率 0.7 不在基函數庫的格點 {0.25, 0.5, 1, 2} 上，擬合出的公式數值很準，但不是原規律的形式。門控標量律的真實斜率 4 剛好在格點上，所以它的「還原」有一部分是格點選對了。
2. **算術案例在部分種子失敗。**
   - 完整設定下，種子 0、1、2 都還原出真實形式。
   - 測試用的 fast 設定（1,024 筆、1,500 步）在 6 個種子中只有 4 個還原（3、5、7、11）；13、17 選到數值等價的別名，例如 5.61·x1 − 3.62·x1·exp(−0.25·x2)。
   - 合成資料在 5 個新種子中，有 1 個選到別名。
   - 根本原因是基函數庫裡的函數高度相關。
3. **部分數字是構造決定的。** 在 ε = 0.001 的選取規則下，「切除彩票的輸出誤差約 1」「切除非彩票約 0」「回插保留率約等於公式本身的得分」幾乎是必然結果。真正有資訊量的是公式的留出誤差、形式是否一致，以及錯誤公式對照。
4. **只有單任務。** 每個網路只學一條規律。把 4 條規律放進同一個寬 96 的共用網路時，各問題的彩票大量重疊，所以「共用網路內問題專屬的子路徑」沒有示範出來。
5. **事後調參。** 寬度、L1 強度、步數、ε、`abs_tol`，以及 status 的「形式一致」條件，都是看過種子 0 的留出結果後才定的。另外，彩票會這麼小是因為刻意加了 L1：L1 = 0 時彩票大小為 52、57、51、36（共 64）。
6. **其他。**
   - XOR 只用數值判定，沒有唯一的形式可比。
   - 公式位元組不含基函數庫的程式碼（視為共用程式碼）。

能說明的：在「已知答案存在於網路裡」的玩具設定下，提取、模仿、擬合、回插這條管線會動，而且有對照。

不能說明的：真實 LLM 裡存在可被乾淨擬合的子電路，或「千倍壓縮」在真實模型上可達成。

真實 Qwen 上的激活子路徑提取是 P1 的工作。

**這一章要特別警惕的失敗模式**

1. **激活高 ≠ 因果相關。** 必須用「只切不接」的輸出誤差證明子路徑確實有用；切掉沒影響的路徑不值得擬合。
2. **基函數庫太大會過擬合。** 公式要在留出輸入上驗證，並報告選中的項數與庫大小。
3. **壓縮比要誠實計算。** 公式位元組必須包含係數與項的編碼，不能只算「一行字串」。
4. **回插可能只在訓練分佈內成立。** 至少要沿一維切線畫出網路、公式、真值三條曲線，看分佈邊緣是否偏離。

### 第六章　前沿強化學習（My RL）、SWE 自權重編輯與 RSI 閉環【重要：終極閉環】

**主人的原始思想**

1. **混合優勢神經 RL（My RL）。** 在單一超低狀態骨架上做分階段調度，兼顧前期極速下降、穩定性與極小狀態消耗，避免多種異構動量硬相加而互相拉扯。
2. **實時神經元追蹤與自編輯。** 透過神經元追蹤與正負反饋實現內部 RSI，支援「自神經元編輯能力 RL ＋ SFT 後 RSI」。
3. **神經元置信度結合正負反饋驅動 SWE（Self-Weight-Edit）。**
   - RL 階段令模型輸出置信度，並記錄神經元狀態。
   - 數學關鍵：純標量置信度只有幅值，缺乏權重更新的正負號方向。
   - 因此實作為兩部分分工：**神經元置信度負責定位高不確定的脆弱通道，並做步長門控**；**成對正負微擾或負面結果反饋決定更新的正負方向**。
4. **AI Scaffolding 防作弊安全約束。**
   - 引入外部唯讀的客觀驗證腳手架 `AIScaffoldingGuard`。
   - 對自評置信度做校準審計，攔截「永遠給自己滿分置信度」的躺平作弊。
   - 每次 SWE 自修改都做外部客觀任務驗收，未達標立即回滾到低狀態快照。

**閉環（設計）**

```
            ┌───────────────────────────────────────────────┐
            │  AIScaffoldingGuard（外部、唯讀；自持留出資料與評分函式） │
            └───────────────▲──────────────────┬────────────┘
                 校準稽核／驗收 │                  │ 接受 or 回滾（逐位還原）
模型 M ──► NeuronConfidenceTracker ──► ConfidenceGuidedSWE ──► 候選 M+Δ
          （前向鉤子：激活統計＋自評置信度）   ├ 置信度：選 top-k 脆弱神經元／低秩通道、決定步長
                                              └ 方向：成對 ±ε 微擾在「方向探針資料」上的得分差
                                                 （方向探針資料 ≠ 驗證器留出資料）
```

**實測校準約束**

- 「避免多異構動量硬相加」：`real_opt_watchdog` 與 `wild_path_lab` 都淘汰了 TriHybridOpt（三優化器方向硬拼接）。在真 Qwen 上，它的終點 NLL 1.2406 比原版 Adafactor+AutoClip 差，狀態約兩倍。
- 自我編輯的現況：
  - `se_minimal`：遞歸自編輯與固定編輯器之間沒有可分辨的差異，舊能力差的跨種子標準差 0.036 大於差值本身。審計另外指出，結論句裡的歷史變號是寫死的字串，而且所有編輯方法都會讓舊能力掉 13.7～16.7 pp。
  - `core_algo_suite`、`v2_followup`：分塊 RL 能保住舊能力，靠的是 KL 拒絕規則；新任務指標停在機率水準。
  
  結論：**在本機實測裡，「自我編輯會變好」還沒有任何一輪被證實**。「回滾與拒絕保住舊能力」則是反覆成立的。所以閉環的重心先放在 Guard 的驗收與回滾，而不是編輯器本身多聰明。
- 外部驗證必須真的外部：審計發現，行程內的範圍守衛用一行程式就能繞過，而且重放密鑰以明文存在結果檔裡。因此 `AIScaffoldingGuard` 的留出資料與評分函式必須由驗證器自己持有，編輯器拿不到；方向探針資料必須和驗收資料分開。

**落地位置**

- `RL/staged.py`：`StagedTrainer`。在單一個橋接的 `_AdafactorAutoClip` 上，就地依階段修改 `lr` 與 `clip_percentile`，不相加多個動量。
- `RSI/`（沒有橋接 `research_rl`，全部是自行實作的最小版本）：
  - `RSI/tracker.py`：`NeuronConfidenceTracker`。
  - `RSI/swe.py`：`ConfidenceGuidedSWE` 與 `EditRecord`。
  - `RSI/guard.py`：`AIScaffoldingGuard`、`Snapshot`、`tensor_fingerprint`。
  - `RSI/loop.py`：`run_rsi_loop`，把三者串成「追蹤 → 定位 → 編輯 → 驗收或回滾」。
  - `RSI/toy.py`：示範任務 `SelfReportingMLP`。
- 對照組：隨機方向、只由置信度決定方向、隨機定位，各跑 5 個種子。

**目前狀態：已有小規模機制示範（閉環、作弊攔截、逐位回滾）；但置信度定位沒有勝過隨機定位，留出增益大多來自驗證器的選擇**

`RSI.demo` 的規模：965 參數的 MLP（10→24→24→4）；合成 4 類資料，train 400、probe 300、heldout 400、test 1,000，含 10% 標籤雜訊。

- **閉環**（12 輪）：
  - 接受 4 次、回滾 7 次、作弊攔截 1 次。作弊是第 5 輪人為注入的，把自評放大 50 倍。
  - 留出平均 log p：−0.7784 → −0.7584。完全留出的 test 只由 −0.8401 小幅升到 −0.8387。
  - 每次回滾都逐位相同。
- **作弊攔截**（門檻 0.15，事先固定）：
  - 誠實模型：平均自評 0.759、正確率 0.770、差距 −0.011，沒有被攔。
  - 永遠滿分自評的模型：平均自評 1.000、正確率 0.770、差距 0.230，被攔下。
- **壞編輯**：留出分數 −0.7784 → −0.8198，被回滾，權重逐位相同。
- **對照**（5 種子 × 10 輪，平均增益）：

  | 變體 | 留出增益 | test 增益 | 平均接受次數 |
  |---|---|---|---|
  | 正式做法（置信度定位＋成對微擾定方向） | +0.0258 | +0.0125 | 4.8 |
  | 隨機方向 | +0.0156 | +0.0005 | 3.4 |
  | 只由置信度定方向 | +0.0121 | −0.0061 | 3.2 |
  | 隨機定位 | +0.0235 | **+0.0185** | 6.4 |

**沒有效果或不穩的部分**（都已寫進示範的 `caveats`）：

1. **置信度定位沒有勝過隨機定位。**
   - 留出增益上，正式做法只略高，而且只有 2/5 個種子較好；test 增益上，隨機定位反而更高。
   - 證據不支持「低置信度神經元就是最該編輯的位置」。
   - 「成對微擾決定方向」這部分有效：在留出與 test 上，都勝過隨機方向與只由置信度定方向。
2. **留出增益大多來自驗證器的選擇。** 正式做法在驗收前，提案的平均分數變化是 −0.000004：多數編輯本身沒有讓分數變好，是驗證器在留出資料上擋掉壞編輯，才累積出增益（有選擇偏差）。所以要以 test 數字為準。
3. **示範的作弊那一輪不足以單獨證明校準稽核的必要性。** 第 5 輪的正常編輯本身沒有讓分數上升，只看分數也會回滾。「分數上升但自評灌水」的情況只由單元測試覆蓋。
4. **「誠實模型不被誤攔」依賴模型沒有嚴重過擬合。** 最初的預訓練設定（60 步、lr 0.02）讓 5 個種子的誠實模型全被誤攔。
5. **其他限制。**
   - 置信度定位在 12 輪中只選出 2 種神經元組合。
   - 只做了神經元單位（秩 1 通道），沒有 SVD 式低秩通道。
   - 驗證器的唯讀是工程約束，不是真正的記憶體隔離。
6. **分階段調度輸給固定學習率。** `RL.demo` 的峰值狀態只有 456 B（AdamW 是 4,632 B），全程單一優化器。但最終留出 loss 0.0581 **在 3 個種子上都輸給固定 lr = 0.05 的 0.0408**，只贏過固定 lr = 0.01 的 0.2285。

**尚未實作**：真實 LLM 上的「自神經元編輯能力 RL ＋ SFT 後 RSI」，屬於 P2。

### 第七章　總體系統框架劃分（最終框架樹）

**主人的原始思想**

- **獨立對照區**：`traditional/`。傳統機器學習方法獨立放置，用於異常修正，以及作為同預算的照妖鏡基線。
- **核心演進三大支柱**：
  1. `network/`：神經網絡層，下轄 `formula/`（對應「公式」）與 `utils/`。**【重點、核心優化空間與主要故事】**
  2. `RL/`：強化學習與低狀態開銷訓練層。
  3. `RSI/`：遞歸自我改進，以及自神經元／自權重編輯的終極閉環。

**實測校準約束**

- `wild_path_lab` 與 `forward_only` 都證明，沒有「同預算」口徑的比較會誤導：只看步數時前向方法看起來還行，等牆鐘時就輸。因此 `traditional/` 的照妖鏡評估器在預算不等時必須**拒絕比較**，不能安靜地比下去。
- 已驗證元件只能**匯入橋接**：`research_rl/` 底下有 SHA-256 源碼快照守衛，複製貼上會讓出處失效，修改則會破壞封存。

**落地位置（框架樹）**

```
THOR_EDIT_EXP-main/
├── BLUEPRINT.md                 ← 本檔
├── docs/BLUEPRINT_SPEC.md       ← 各類別契約
├── traditional/                 ← 獨立對照區：照妖鏡、閉式修正、異常回退
├── network/
│   ├── formula/                 ← 第五章：彩票路徑 → 模仿 → 公式 → 回插
│   └── utils/                   ← 第二～四章：無狀態穩定層、H-Net/BPB、跨架構候選、CNN 基準、橋接
├── RL/                          ← 第二、四、六章：優化器橋接、看門狗、低秩、超參、五專家路由、黑箱合併、分階段調度
├── RSI/                         ← 第六章：置信度追蹤、定向 SWE、AI Scaffolding、閉環
├── tests/blueprint/             ← unittest，各套件前綴分檔
├── dashboard/blueprint.html     ← 互動看板（讀 dashboard/data/blueprint-data.js，由 dashboard/tools/build_blueprint_data.py 打包）
├── research_rl/  examples/  tests/research_rl/  runs/   ← 既有、受保護、唯讀
```

四個套件彼此不互相依賴：同時開發時，各自在套件內實作需要的小工具。四個套件都可以依賴 `research_rl/`，但只能延遲匯入元件層級的符號。

**目前狀態**

**目前狀態：已落地**

- 四個套件都已落地。
  - `__init__.py` 都很輕：只有說明與延遲匯入，匯入套件時不載入子模組，也不做計算。
  - 四個套件彼此不互相匯入。
- `tests/blueprint/` 共 17 個測試檔、133 個測試。全部在 CPU 上跑完約 10.5 秒（整條指令約 11.5 秒），結果 `OK`。
- 橋接到 `research_rl` 的 18 個符號，都已在原始碼中確認存在（見第 3 節的對照表）。
- `traditional/` 與 `RSI/` 沒有橋接任何既有符號。`network/formula/` 也沒有，因為 `research_rl/` 沒有對應實作。

---

## 2. 18 輪留存／淘汰映射表

本表由 `dashboard/data/keep_cut.json` 以程式產生，內容與 JSON 一致。每一輪的證據數字、SHA-256、需求書原句核對與審計意見，都在 JSON 的對應欄位裡。

- **判定**：`keep` 留存、`cut` 淘汰、`mixed` 兼有。判定以該輪 JSON 自身記錄的結論為準，並與 `docs/DUAL_5090_HANDOFF.md` 的 Keep／Cut 清單一致，不改判。
- **審計**：只有 `se_minimal`、`core_algo_suite`、`synthesis_v2`、`v2_followup` 四輪經過協調者的獨立審計（2026-12-01）；交接文件所說的「全部獨立複驗」指的是重放，不是這次審計。

| # | 輪次 | 想驗證什麼 | 判定 | 留下什麼 | 淘汰什麼 | 對應章節 | 落地位置 | 審計狀態 |
|---|---|---|---|---|---|---|---|---|
| 1 | `tlc_rote_sparc`<br>TLC 模組化防崩：SPARC 分區讀出校準與 ROTE 慢路由消融 | 在凍結主幹＋隔離 SwiGLU 專家＋CREST-Margin 路由的 TLC 底座上，SPARC 獨立分區讀出、分區局部反饋、ROTE 慢路由提交與 1-bit 壓縮回放各自是否降低遺忘（四個合成類增量任務＋小型位元組級 LM，3 個種子）。 | mixed 兼有 | SPARC 獨立分區讀出校準（臂 C）：舊類準確率與新類搶奪率大幅改善，且由開發集選出。；等字節 1-bit 壓縮潛變量回放（D_binary_1bit）：與 C 接近，可作為可選回放。；凍結主幹＋隔離 SwiGLU 專家＋CREST-Margin 無 Oracle 路由作為共同底座（各臂共用）。 | SPARC 分區局部反饋（臂 B）：相對原生 A 舊類準確率反而下降，LM 軌舊域遺忘 NLL 大幅上升。；ROTE 慢路由提交（G 對 G_fast_T1）：聯合準確率差異接近 0，不值得額外複雜度。 | 第4章 | `network/utils/`、`RL/` | 未審計 |
| 2 | `blackbox_tlc_nsr`<br>真 Qwen3.5-0.8B 黑箱進化合併折回單稠密＋負面結果 RL | 在真實 Qwen3.5-0.8B（MPS，3 個種子）上，Sep-CMA-ES（含負面排斥檔案）黑箱合併能否折回單一稠密模型，以及 W-REINFORCE + CW-NSR 等四種 RL 能否再提升留出 pass@1。 | mixed 兼有 | 無反傳 Sep-CMA-ES 搜逐層合併係數並物理折回單一稠密模型（折回等價 gate 通過），作為管線骨架保留。；W-REINFORCE + CW-NSR 負面結果 RL 管線保留，但需在更強專家與更大 rollout 預算下重驗。 | 在 0.8B／極小預算下宣稱負面排斥優於標準 Sep-CMA-ES：三種子全部平手，負檔位移實際觸發 0 次。；在 96 條 rollout 下宣稱 RL 能推高留出算術／程式 pass@1：四種 RL 相對 stage1_only 皆無勝場。 | 第4章、第6章 | `RL/` | 未審計 |
| 3 | `real_opt_watchdog`<br>真 Qwen 優化器終審與零額外探針看門狗 | 在真實 Qwen3.5-0.8B 頂層 LoRA（rank 4、3 個種子、84 步）上，原版 Adafactor+AutoClip、TriHybridOpt、其 V2 與 AdamW 誰的終點留出 NLL 最好、狀態最小；看門狗能否拒收尖峰並在持續退化時早停回滾。 | keep 留存 | 原版 Adafactor + AutoClip 作為主力優化器：終點均值 NLL 最低，持久狀態約 224KB。；零額外探針看門狗：持續退化 3/3 早停並回滾，尖峰 6/6 拒收或停止，乾淨工況 0 次誤停。 | TriHybridOpt（三優化器方向硬拼接）：終點 NLL 較差、狀態約兩倍。；Adafactor + AutoClip V2：狀態翻倍，終點 NLL 只差 0.0016，沒有贏原版。；AdamW：狀態約 1.78MB，終點過擬合。 | 第2章、第4章 | `RL/` | 未審計 |
| 4 | `wild_path_lab`<br>80% 純前向＋負面看門狗 對 20% 稀疏反傳（等牆鐘） | 在小 MLP 與 2 層 Transformer LM（CPU、3 個種子）上，以純前向更新為主、搭配負面看門狗的混合路徑，在等牆鐘下能否勝過只做 20% 反傳的稀疏基線；同時量 Qwen layer0 各優化器的持久狀態。 | cut 淘汰 | 以實際反傳次數與等牆鐘為唯一比較口徑的照妖鏡協議（後續 traditional/ 照妖鏡評估器沿用）。 | 80% 純前向替代反傳的看門狗路徑：等牆鐘 18 組配對中 4 勝 0 平 14 負。；看門狗在不可恢復退化工況的早停：兩種模型 0/3 觸發。 | 第2章 | `traditional/`、`RL/` | 未審計 |
| 5 | `stabilizer_ufr`<br>可訓練 <2KB 神經穩定器 對 無參數 AutoClip | 在 2×64 與 4×128 合成 LM（Adafactor 與 Muon+AdamW、3 個種子、乾淨／高 LR／尖峰三工況）上，2KB 預算內的可訓練逐層神經穩定器能否勝過無參數 AutoClip EMA。 | cut 淘汰 | 無參數、無可訓練狀態的 AutoClip 類統計量裁剪作為外掛穩定層。 | 可訓練 <2KB 逐層神經穩定器：按均值格對 AutoClip，舊域 NLL 2 勝 10 負、新域 4 勝 8 負。 | 第2章 | `network/utils/` | 未審計 |
| 6 | `forward_only`<br>無反傳前向更新：擬合 ZO 控制器、PEPITA、梯度猜測器與權重搜尋器 | 在合成 CPU 任務（3 個種子）上，學出來的前向更新規則（擬合 ZO、擬合 PEPITA、學習型梯度猜測器、訓練過的權重搜尋器）在等呼叫預算下是否勝過非學習基線，且在分佈外是否仍成立。 | cut 淘汰 | 等呼叫預算、零反傳守衛、留出評估分離的前向更新評測協議。 | 學習型梯度猜測器作為反傳替代：未見下游任務上隱層梯度餘弦約 −0.08（同分佈約 0.79）。；訓練過的權重搜尋器：同分佈勝 MeZO，但輸出翻號 OOD 上 query MSE 反而比 MeZO 高約 3.79。；擬合 PEPITA：base 面板 3 個種子全輸給原版。 | 第1章、第2章 | `RL/`、`RSI/` | 未審計 |
| 7 | `lottery_ternary`<br>彩票搜尋、三值化與等字節對照 | 只看靜態初值 θ0 的置換等變彩票搜尋器能否勝過逐層 IID 洗牌對照，並跨寬度遷移；三值權重在等字節下與 BitNet b1.58、稠密 FP16 比較（合成任務、3 個種子；Qwen 只測一個權重張量）。 | cut 淘汰 | 三值 absmean 量化：在 Qwen 單一權重張量的等字節誤差診斷中誤差最低（僅診斷，不是端到端品質）。 | 只看靜態 θ0 的置換等變彩票搜尋器：所有變體都未勝過全部逐層洗牌對照。；θ0 彩票跨寬遷移（2×64→4×128 LM）：初值版 0/6 嚴格勝場。 | 第5章 | `network/formula/` | 未審計 |
| 8 | `hutter_nlu`<br>表層詞元級 Hutter-Mixer 作通用 NLU 外掛 | 在凍結的真實 Qwen3.5-0.8B 上外掛線上邏輯混合器（含 SSE），能否改善多選 NLU（A：實體綁定／程式規則，B：措辭配對，C：全詞表）而不傷原有能力（3 個種子）。 | cut 淘汰 | 因果審計與零反傳負對照的外掛評測協議（未來外掛元件沿用）。 | 表層詞元級 Hutter-Mixer（含 SSE）作通用 NLU 外掛：B 組正確題數由 15/24 降為 13/24，A、C 組 NLL 變差。 | 第3章 | `network/utils/` | 未審計 |
| 9 | `failure_driven_seq`<br>失敗驅動的弱點負樣本超算子（小序列任務） | 在合成小序列任務上，用弱點負樣本訓練的超算子與擷取出的精簡算子，能否在長序列與未見組合上勝過標準 ERM 與手工混合架構（3 個種子）。 | cut 淘汰 | 有界狀態、有界推理 FLOPs 與等有效參數的跨架構對照協議（供後續 CNN 切入沿用）。 | 未收斂小序列任務上的弱點負樣本超算子：未見組合比 ERM 低 2.22 pp。；以本任務的『弱點標籤』驅動演化：預先固定的弱點暴露 gate 未通過，合格弱點數為 0。 | 第3章 | `network/utils/` | 未審計 |
| 10 | `fast_matmul`<br>神經網路擬合精確快速矩陣乘法 | 連續 SGD／離散神經網路擬合，以及神經引導的 flip-graph 搜尋，能否在固定 CPU 預算內找到精確的低秩矩陣乘法分解（2×2、3×3 及前沿形狀，3–10 個種子）。 | cut 淘汰 | 精確有理數驗證與 flip-graph 均勻搜尋（找到的分解全部通過精確 gate 並匯出）。 | 以神經網路擬合精確快速矩陣乘法：神經方法目標命中 0 次，連續解捨入後全部失敗。；神經引導的 flip-graph：配對試驗 0 勝。 | 第5章 | `network/formula/` | 未審計 |
| 11 | `echo_replay`<br>HEL 辛可逆動力學、ReplaySSM 回放與低精度讀寫分離 | HEL 可逆動力學能否以常數輔助儲存還原 BPTT 梯度；ReplaySSM 回放能否與 eager 數值一致並更快；FP4/FP8 讀＋FP16 寫的精度分離與隨機捨入（SR）孰優（CPU 合成序列，3 個種子）。 | keep 留存 | HEL 辛可逆動力學：複製任務留出 NLL 與完整 BPTT 相同，峰值輔助儲存約 8.2KB。；低精度讀（FP4/FP8 RTN）＋ FP16 持久狀態寫的讀寫精度分離。；ReplaySSM 回放與回滾的數值正確性（輸出與最終狀態都和 eager 一致）。 | 隨機捨入（SR）：重尾離群通道 T=512 下輸出 RMSE 0.388，劣於 RTN 的 0.241。；以回放換取吞吐：24 個效能案例中 0 個快於 eager。 | 第1章、第3章 | `network/utils/` | 未審計 |
| 12 | `efficient_train`<br>融合 SwiGLU（EfficientFFN）與隔離專家路由機制驗證 | 融合 gate/up 投影的 SwiGLU 與原版數值是否一致、是否更快；隔離 SwiGLU 專家＋凍結原型路由能否學新任務而舊任務 logits 與準確率逐位不變（CPU，單一 Qwen 層＋8 筆合成資料）。 | keep 留存 | FusedSwiGLU（EfficientFFN）：輸出與梯度和原版一致，作為隔離專家的標準單元。；隔離專家路由：舊任務 logits／輸出／準確率逐位不變，新任務留出準確率由 0 升到 1，task_id 注入被拒。 | 以融合帶來 CPU 加速的期待：CPU fp32 下融合版略慢（基線／融合 = 0.97）。 | 第4章 | `network/utils/` | 未審計 |
| 13 | `learned_lowmem_optim`<br>學習型低記憶體優化器（損失預測器） | 以擬合係數或損失預測器驅動的低狀態優化器，能否在合成因果 LM 的微調與預訓練中勝過只用骨架的版本與 AdamW／Lion／Adafactor（3 個種子）。 | mixed 兼有 | 因式分解的 Adafactor：2×64 微調的優化器狀態約為 AdamW 的 1.4%。 | 損失預測器／擬合係數驅動的學習型優化器：微調與預訓練兩組都沒有穩定勝過骨架。 | 第2章 | `RL/` | 未審計 |
| 14 | `se_minimal`<br>SE 遞歸自編輯最小判別基準與空間更新基底 | 遞歸自編輯是否勝過固定編輯器；在固定空間子空間內，低秩梯度、低秩黑箱、隨機空間與 2D 傅立葉低頻基底哪一種更新最有效（小型合成問題，3 個種子）。 | mixed 兼有 | 低秩梯度空間更新：新目標準確率最高（但拿得到梯度是主因）。 | 以遞歸自編輯優於固定編輯器為結論：差值小於跨種子標準差，未獲證實。；2D 傅立葉低頻參數更新：損失下降不比隨機頻點好。 | 第2章、第6章 | `RSI/` | 已獨立審計 |
| 15 | `core_algo_suite`<br>四合一核心演算法：分塊 RL、權重尋址、安全合成、矩陣乘速度 | 分塊抗過擬合 RL、Pareto 安全權重尋址、保護子空間合成與 25% 預打包稀疏矩陣乘，在小型合成線性模型上各自是否成立（3 個種子）。 | mixed 兼有 | Pareto 安全尋址：比純梯度 top-k 多保住少量舊能力（代價是新目標少約 3.6 pp）。；25% 預打包稀疏矩陣乘：比同遮罩稠密快（只算四分之一運算量）。；KL 拒絕規則對舊能力的保護作用（審計指出保護來自這條規則）。 | 單獨 rank-4 保護子空間（失敗子空間）防遺忘：坍塌率 100%。；分塊抗過擬合 RL 的『學到新能力』說法：去支架與反事實都在機率水準。 | 第4章、第6章 | `RL/`、`RSI/` | 已獨立審計 |
| 16 | `synthesis_v2`<br>防崩合成 V2：自適應保護、隔離專家路由與小秩修復 | 相對 V1 就地合成（12/12 坍塌），V2 的自適應保護 KL 閘、隔離專家＋路由、小秩修復能否消除坍塌並保住任務準確率（合成線性模型、4 個巢狀前綴 × 3 個種子）。 | mixed 兼有 | 隔離專家＋路由：0/12 坍塌，任務準確率 94.77%。 | V1 就地合成（naive／rank-4 保護子空間／分塊路由）：全部 12/12 坍塌。；V2 自適應保護 KL 閘：不坍塌但末輪任務準確率掉到 67.55%。；小秩修復 P03：仍 9/12 坍塌。 | 第4章 | `RL/` | 已獨立審計 |
| 17 | `v2_followup`<br>V2 後續雙軌：分塊 RL V2 與軟路由混合 | 軌道 A：支架退火、軟 KL 信任域等 V2 分塊 RL 能否提升去支架／反事實能力；軌道 B：軟溫度混合、Top-k 置信混合是否在未見組合上勝過硬 Top-1 路由（合成任務、3 個種子）。 | mixed 兼有 | 路由隔離本身：硬 Top-1 與軟混合都 0 坍塌（collapse_rate 0）。 | 以軟混合／Top-k 混合宣稱未見組合優勢：與硬路由差距在 ±0.3 pp 內，且都低於 V1 靜態塊路由。；V2 分塊 RL 三變體：舊能力都低於 V1 抗過擬合對照。 | 第4章、第6章 | `RL/` | 已獨立審計 |
| 18 | `v3_bio_transfer`<br>V3 仿生遷移：EPD 誤差傳播阻尼、三接口與 CREST/ICER 路由 | EPD 誤差傳播阻尼能否在語義編輯與塊 RL 中兼顧新目標與舊能力；ICER 推理期側抑制是否優於 CREST-Margin 路由（合成模型、3 個種子）。 | mixed 兼有 | CREST 多原型 + 普通 Margin 路由：舊樣本誤觸發率最低（7.34%）、0/12 坍塌，進入 TLC 底座。 | 獨立 EPD 誤差傳播阻尼：舊能力與直接寫入幾乎相同（約 61%）。；ICER 推理期側抑制：未見組合與 Margin 基線相同，誤觸發更高。 | 第4章 | `network/utils/`、`RL/` | 未審計 |

需求書第二節「實測校準」逐句核對摘要：

| 需求書原句（第二節） | 對應輪次 | 核對結果 | 說明 |
|---|---|---|---|
| 評測指標必須強制鎖定 **Bits-Per-Byte, BPB**，嚴防動態分塊切碎詞元刷低表面 per-token loss。 | `tlc_rote_sparc` | 部分支持 | 本輪 LM 軌確實以位元組級 NLL 評估（tracks.lm.limitations[0]），可視為 BPB 口徑的前身；但封存 JSON 沒有任何 H-Net／動態分塊實驗，也沒有『切碎詞元刷低 per-token loss』的對照，因此 BPB 鎖定在這裡只是設計紀律，未經實測。分類軌是 4 個合成任務、3 個種子，LM 軌是 2 層 64 維小模型。 |
| 直接採用已實測奪冠的超低狀態候選優化器（原版 `Adafactor + AutoClip`，48k～229KB 級狀態，勝過 V2 與 AdamW）。 | `real_opt_watchdog` | 部分支持 | 支持：原版終點 NLL 1.1302 低於 V2 的 1.1318 與 AdamW 的 1.6027，峰值持久狀態 229,440 B。保留：對 V2 的差距只有約 0.0016，嚴格正確題數兩者同為 2（conclusions.optimizer_final_strict_correct_total），且只有 3 個種子，『勝過 V2』應理解為『不輸且狀態減半』。『48k』這個下限在本輪找不到對應的 Adafactor 狀態數字（wild_path_lab 的 Qwen layer0 為 278,832 B）。 |
| 全參 80% 純前向替反傳在等牆鐘下輸給純 20% 反傳，必須鎖定低秩子空間才能同時壓低方差與峰值顯存 | `wild_path_lab` | 部分支持 | 『等牆鐘下輸給 20% 反傳』有直接支持（4 勝 14 負）。但後半句『必須鎖定低秩子空間才能同時壓低方差與峰值顯存』是處方，本輪沒有低秩對照，也沒有量方差或峰值顯存的勝負，屬未經實測的推論。模型為 12-24-16-4 MLP 與 2 層 64 維 Transformer，3 個種子。 |
| 可訓練 `<2KB` 神經穩定器實測輸給無參數 `AutoClip`，因此外掛穩定機制須實作為**無狀態硬規則／統計量裁剪層**，避免可訓練穩定器自身隨壞梯度漂移 | `stabilizer_ufr` | 支持 | 『輸給無參數 AutoClip』有直接支持（舊域 2 勝 10 負、新域 4 勝 8 負，預算 2048 B）。『穩定器自身隨壞梯度漂移』是機制解釋，JSON 沒有單獨量測。另：4×128 Adafactor 種子 0、1 的高 LR 壓力按凍結判據未證實（unverified_items[3]）。合成資料、3 個種子。 |
| 18 輪中有 4 次無約束黑箱跨分佈 OOD 負遷移，故黑箱更新必須置於低秩子空間、模組隔離或外部客觀驗證腳手架之內。 | `forward_only` | 部分支持 | 沒有任何一份封存 JSON 記錄『4 次』這個計數。逐輪可找到的黑箱／學習型元件跨分佈負遷移至少有：本輪權重搜尋器 OOD 翻號（MSE 高於 MeZO 約 3.79）、本輪梯度猜測器未見下游隱層餘弦 −0.08、failure_driven_seq 弱點負樣本在未見組合 −2.22 pp、hutter_nlu 混合器在 B 組 15/24→13/24、lottery_ternary 跨寬遷移 0/6。數量依計法不同而異，無法對到恰好 4 次。後半句『必須置於低秩子空間、模組隔離或外部驗證』是處方，未在這些輪中做對照。 |
| 完美繞開已證偽的純靜態隨機初值 θ0 盲猜跨寬失效問題 | `lottery_ternary` | 支持 | 『純靜態 θ0 跨寬失效』有直接支持（lottery_findings[4] 嚴格勝場 0/6，且全部變體 beats_all_iid_layerwise_shuffles 皆為 false）。需求書據此主張的『激活驅動彩票路徑』本身未在本輪測試。合成任務、有限步數、3 個種子。 |
| 實驗落地策略優先從捲積（CNN）圖像識別任務切入（解決小序列任務難收斂、弱點標籤雜訊大的問題，好訓練且好做對照） | `failure_driven_seq` | 部分支持 | 『小序列任務難收斂、弱點標籤雜訊大』有支持：所有方法的精確率約 0.15–0.26（core_table），弱點 gate 未過、合格弱點 0。但『改從 CNN 圖像識別切入』是處方，沒有任何封存輪次做過 CNN 對照。 |
| 因語種軸與任務軸交叉，實作路由與標籤結構必須支援**正交能力軸映射或多標籤軟激活向量 Multi-label Soft Routing**，防止互斥單標籤引發專家表徵搶奪 Hijacking。 | `v2_followup` | 找不到依據 | 封存 JSON 沒有『語種軸 × 任務軸』交叉的實驗，也沒有顯示單標籤造成專家搶奪的量測。本輪最接近的是軟混合對硬路由：未見組合幾乎相同，軟混合舊能力較高，但審計指出約 2.55 pp 來自更嚴的拒絕門檻。多標籤軟路由目前是設計處方，不是實測結論。 |

---

## 3. 四大支柱介面圖

本節依實際程式碼整理：簽名都用 `inspect.signature` 取出，並與四位實作者的回報逐一核對過。每個類別的詳細契約（參數、回傳、形狀、守住的約束、檢查它的測試）見 `docs/BLUEPRINT_SPEC.md`。

### 3.1 模組樹（到檔案層級）

```
traditional/                      獨立對照區（第二、七章）｜全部自行實作，無橋接
├── __init__.py                   只有說明＋延遲 __getattr__
├── litmus.py                     Budget, BudgetMeter, BudgetMismatchError, BudgetExhausted,
│                                 LitmusContender, LitmusBaselineEvaluator
├── closed_form.py                RidgeClosedForm, fit_linear_head_
├── fallback.py                   AnomalyRule, TraditionalFallbackCorrector
└── demo.py                       run(seed) / main(argv)  → results: litmus, ridge, fallback

network/                          神經網絡層（第三、四、五章）
├── __init__.py                   只有說明，不匯入子模組
├── demo.py                       network.utils 的示範 → results: guard_norm, bpb, arch_candidates,
│                                 cnn_benchmark, bridges
├── utils/
│   ├── __init__.py               延遲 __getattr__
│   ├── guard_norm.py             StatelessGuardNorm, stateless_clip_grad_
│   ├── hnet.py                   DynamicHNetChunker, compute_bits_per_byte, bits_per_byte_from_segments,
│   │                             segment_nll, boundaries_from_segments, text_to_bytes
│   ├── arch_candidates.py        CandidateOperator, AttentionCandidate, MinimalSelectiveSSM,
│   │                             MinimalLiquidCell, CausalConvCandidate, default_candidates,
│   │                             profile_candidate, NegativeLabelRule, label_negatives
│   ├── cnn_benchmark.py          make_synthetic_shapes, SmallCNN, MLPBaseline, RowSequenceClassifier,
│   │                             run_image_benchmark
│   └── bridges.py                BridgeUnavailable, efficient_ffn_from_projections, crest_margin_router,
│                                 sparc_readout, autoclip_optimizer, bridge_report
└── formula/                      第五章｜全部自行實作，無橋接
    ├── __init__.py               延遲匯入（有測試檢查）
    ├── ticket.py                 ActivationTicket, ActivationTicketExtractor, get_submodule, count_hooks
    ├── imitator.py               PathImitator
    ├── distiller.py              BasisTerm, BasisLibrary, SymbolicFormula, SymbolicFormulaDistiller, nmse
    ├── surgery.py                PlugBackSurgery
    ├── toy.py                    TinyMLP, train_tiny_mlp, count_params
    ├── pipeline.py               CASES, run_case, run_merge, judge_status, check_form
    └── demo.py                   run(seed, fast=False) / main(argv) → results: cases, merge, status_rule,
                                  status_summary, pipeline

RL/                               強化學習與低狀態訓練層（第二、四、六章）
├── __init__.py                   只有說明與 __all__，不載入子模組
├── _bridge.py                    bridge(module, symbol), BridgeError, tensor_bytes
├── optimizers.py                 make_adafactor_autoclip, make_adamw, optimizer_state_bytes, compare_state_bytes
├── watchdog.py                   SnapshotWatchdog, make_watchdog_config, run_fault_injection
├── low_rank.py                   LowRankLinear, wrap_low_rank, merge_low_rank, merge_max_abs_diff,
│                                 forward_gradient, forward_gradient_variance, true_gradient,
│                                 LowRankUpdater, make_low_rank_task
├── hpo.py                        SearchSpace, default_space, make_objective, RandomSearch, SurrogateSearch,
│                                 compare_search
├── router.py                     EXPERTS, MultiLabelSoftRouter, SingleLabelRouter, combine_experts,
│                                 make_router_data, axis_hit_rate, language_logit_push, run_router_experiment
├── blackbox.py                   make_merge_problem, run_sep_cma_merge, run_cw_nsr, run_cw_nsr_seeds
├── staged.py                     Stage, default_stages, StagedTrainer, make_staged_task, run_staged
└── demo.py                       run(seed) / main(argv) → results: optimizers, watchdog, low_rank, hpo,
                                  router, blackbox, staged_schedule

RSI/                              遞歸自我改進閉環（第六章）｜全部自行實作，無橋接
├── __init__.py                   PEP 562 延遲匯入（import RSI 不載入 torch，有子程序測試）
├── tracker.py                    NeuronConfidenceTracker
├── swe.py                        ConfidenceGuidedSWE, EditRecord
├── guard.py                      AIScaffoldingGuard, Snapshot, tensor_fingerprint
├── loop.py                       run_rsi_loop, inflate_self_report
├── toy.py                        SelfReportingMLP, AlwaysFullConfidence, make_task, pretrain,
│                                 calibrate_self_report, build_setup, clone_model, make_probe_score, count_params
└── demo.py                       run(seed) / main(argv) → results: loop, cheat_audit, rejected_edit, controls

tests/blueprint/                  17 個 unittest 檔，133 個測試（前綴對應套件）
├── test_traditional_litmus.py, test_traditional_fallback.py
├── test_network_utils_guard.py, test_network_utils_hnet.py, test_network_utils_arch.py,
│   test_network_utils_bridges.py
├── test_network_formula_components.py, test_network_formula_trained.py
├── test_rl_optim_watchdog.py, test_rl_low_rank_router.py, test_rl_search_blackbox_demo.py
└── test_rsi_tracker.py, test_rsi_swe.py, test_rsi_guard.py, test_rsi_loop.py
```

依賴方向：四個套件都只依賴 torch（`RL/hpo.py` 另用 numpy／scipy），以及延遲匯入的 `research_rl` 元件。四個套件彼此不互相匯入。下面資料流圖裡「套件之間的箭頭」是**設計上的銜接點**，目前沒有程式把它們串在一起。

### 3.2 各支柱內部的資料流

**traditional：同預算照妖鏡與異常回退**

```
LitmusContender(name, train(meter), score(model))  ×2（候選、基線）
        │  compare(candidate, baseline, Budget(kind, amount))
        ▼
LitmusBaselineEvaluator ── check_equal_budgets ──► 不等 → BudgetMismatchError（拒絕比較，說明差多少）
        │ 每位參賽方一個 BudgetMeter
        │   meter.forward(fn, ...)    唯一合法前向入口（計數；用完拋 BudgetExhausted）
        │   meter.hold_state(*tensors) 量狀態位元組峰值
        │   clock 可注入（測試用假時鐘）
        ▼
dict{winner, within_budget, candidate{score, used}, baseline{...}, budget_kind, budget, note}
        （任一方超出預算 → 不判勝負）

loss 歷史 ──► AnomalyRule.detect ──► "nonfinite" | "spike" | "plateau" | None
                                          │
TraditionalFallbackCorrector.correct(model, loss_fn, trigger, last_good_state)
   ├ 有 NaN 且給了快照 → 先還原快照
   ├ n 次 SGD（可選 clip_grad_norm_）
   └ 改善 ≥ min_rel_improvement ? "recovered" : "early_stop"（並還原權重）
RidgeClosedForm / fit_linear_head_ ── 不靠梯度的一次性閉式修正與基線
```

**network/utils：穩定、評測與候選架構**

```
任意張量 x ──► StatelessGuardNorm（無參數、無 buffer）──► 有限且列範數受限的 x'
參數 .grad ──► stateless_clip_grad_ ──► 就地裁剪（只看這一步，無歷史）
                       ↑ 對照：bridges.autoclip_optimizer（保留歷史的 AutoClip）

文字 ──text_to_bytes──► raw[T] ──DynamicHNetChunker.model_inputs──► [1,T]
                                   │ forward → {logits[B,T,256], boundaries, boundary_probs, n_chunks}
                                   │ byte_nll(raw) → 逐位元組 NLL[T]
                                   ▼
             compute_bits_per_byte(總 NLL, 原始位元組數)  ← 分母只能是原始位元組數
             bits_per_byte_from_segments(段 NLL, 段, 原文)  ← 段必須正好拼回原文

default_candidates(d) ─► [Attention, MinimalSelectiveSSM, MinimalLiquidCell, CausalConv]
      │ profile_candidate(op, seq_lens, timer)
      ▼
{params, state_bytes, step_time_ms, scaling[...]} ──label_negatives(·, NegativeLabelRule)──►
      ["state_too_large", "state_grows_with_length", "time_too_long", "time_superlinear"]

make_synthetic_shapes ─► run_image_benchmark({名稱: 建構函式}) ─► {chance, candidates[{heldout_accuracy,...}]}
bridges.py ─► research_rl：FusedSwiGLUMLP / CrestMarginExpertRouter / PartitionedReadout / AutoClip
```

**network/formula：第五章主流程**

```
TinyMLP（已訓練）
  │ ActivationTicketExtractor(model, layer="act").extract(x_probe, sufficiency=ε)
  ▼
ActivationTicket{neuron_indices, mask, scores, sufficiency_error}
  │                                   └─ merge_into(donor, host, ...) ─► host 取得能力
  │ PlugBackSurgery(model, idx, in_layer, out_layer).subpath_output(x)
  ▼  = f_原始(x) − f_切除(x)    （模仿、擬合、回插共用的目標）
  ├─► PathImitator.fit / evaluate          （黑箱行為蒸餾：留出 NMSE）
  └─► SymbolicFormulaDistiller.fit ─► SymbolicFormula
           │ text() / __call__([N,d]) → [N] / to_bytes()（9 + 6·項數 位元組）/ shuffled()（錯誤對照）
           ▼
      PlugBackSurgery.apply(formula) ─► measure(...) ─► {ablated_output_error, plugged_output_error,
           │                                            score_retention, replaced_bytes, formula_bytes,
           │                                            compression_ratio, ...}
           └ restore() ─► 權重逐位寫回、鉤子移除
pipeline.judge_status(...) ─► "ok" | "imperfect" | "failed"
```

**RL：低狀態訓練、路由與黑箱合併**

```
params ─► make_adafactor_autoclip ─(bridge)─► research_rl…make_optimizer("adafactor_autoclip")
                                                  = _AdafactorAutoClip
        optimizer_state_bytes(opt) ─(bridge)─► optimizer_state_ledger ＋ 本套件 tensor_bytes 交叉檢查

SnapshotWatchdog(model, opt, snapshot_interval=8)
   step(loss_fn): 1 次訓練前向 → loss, grad_norm ─► ZeroProbeWatchdog（bridge）
        accept/clip → opt.step()；每 interval 個可信步 → CheckpointStore.capture（bridge）
        reject/stop → CheckpointStore.restore（回到 ≤ 安全點的最近快照）

nn.Linear ─wrap_low_rank─► LowRankLinear(凍結 W，可訓練 A[r×in], B[out×r], scale=α/r)
   LowRankUpdater.fit(train, val)：direction = backprop | forward（成對微擾或 JVP），每步位移有上限、val 早停
   merge_low_rank ─(bridge materialize_delta, LoRAFactors)─► 普通 nn.Linear（merge_max_abs_diff 驗證）

x ─► MultiLabelSoftRouter ─► 5 個獨立 sigmoid 強度 ─combine_experts─► 加權輸出
x ─► SingleLabelRouter（包 RoteRouter，softmax 互斥）    ← 對照

make_merge_problem ─► run_sep_cma_merge（bridge SepCMAES）─► 每區塊合併係數
run_cw_nsr（bridge signed_advantages, ARMS, group_advantages, production_kernels）─► 各 arm 留出準確率
StagedTrainer(model, stages)：單一 _AdafactorAutoClip，按階段改 lr / clip_percentile，量峰值狀態位元組
```

**RSI：追蹤 → 定位 → 編輯 → 驗收或回滾**

```
             probe 資料（編輯器用）                 heldout 資料（只在 Guard 內）
                    │                                        │ 建構時深拷貝＋SHA-256 指紋
NeuronConfidenceTracker.observe(probe_x)                     ▼
   └ neuron_confidence(): conf_j = Σ|a_ij|c_i / Σ|a_ij|   AIScaffoldingGuard
              │                                             ├ assert_disjoint(probe_x)
ConfidenceGuidedSWE.locate(conf) → 最低 top-k 神經元         ├ snapshot(model, extras={tracker})
              │ propose_and_apply(selected, probe_fn)       ├ score(model) = 留出平均 log p（不看自評通道）
              │   步長 η_j = base_step·(1−conf_j)            ├ audit_calibration: gap = 平均自評 − 正確率；
              │   方向 s_j = sign(probe(θ+εδ) − probe(θ−εδ))│   gap 或 ECE > 0.15 → 攔下
              ▼                                             └ review_edit(model, snap, score_before)
         EditRecord（位置、方向、步長、edit_norm、原始切片）       → "cheat_blocked" | "rolled_back" | "accepted"
                                                                 拒絕時 restore ＋ verify_bit_exact
run_rsi_loop(model, tracker, editor, guard, probe_x, probe_fn, rounds) → {"rounds": [...], "summary": {...}}
```

### 3.3 跨支柱銜接點（設計，尚未串接）

```
           ┌──────────────── traditional/ ────────────────┐
           │ LitmusBaselineEvaluator：任何「新方法勝出」都先過同預算比較 │
           │ TraditionalFallbackCorrector：訓練 loss 異常時的 n 次修正＋早停 │
           └──────▲───────────────────▲───────────────────▲──┘
                  │                   │                   │
   network/formula ──可解釋子電路位置──► RSI/ConfidenceGuidedSWE（P2：編輯落在已知意義的位置）
        │                                     ▲
        │ 彩票合併 merge_into                  │ 低秩通道（目前 RSI 只做秩 1 神經元通道）
        ▼                                     │
   network/utils（穩定層、BPB、橋接專家） ◄──── RL/（優化器、看門狗、低秩更新器、五專家路由、黑箱合併）
```

這些箭頭目前沒有任何程式串接。例如 `RSI/` 的編輯沒有使用 `RL/` 的低秩更新器，`traditional/` 的照妖鏡也沒有被其他套件呼叫。這是第 5 節路線圖 P1／P2 的工作。

### 3.4 需求用語 → 實際符號（橋接對照）

以下符號都已在 `research_rl/` 原始碼中確認存在，橋接一律用延遲匯入。

| 需求用語 | 本專案入口 | 橋接到的實際符號 | 性質 |
|---|---|---|---|
| EfficientFFN（隔離 SwiGLU） | `network.utils.bridges.efficient_ffn_from_projections` | `research_rl.models.efficient_ffn.FusedSwiGLUMLP`（`from_projections`） | 橋接 |
| CREST-Margin 無 Oracle 路由 | `network.utils.bridges.crest_margin_router` | `research_rl.models.efficient_ffn.CrestMarginExpertRouter` | 橋接 |
| SPARC 獨立讀出頭 | `network.utils.bridges.sparc_readout` | `research_rl.tlc_rote_sparc.sparc_partition.PartitionedReadout` | 橋接（只驗證可執行，未示範校準效果） |
| AutoClip（穩定層的對照） | `network.utils.bridges.autoclip_optimizer` | `research_rl.wild_path_lab.tri_hybrid_opt.make_optimizer("adafactor_autoclip")` | 橋接 |
| Adafactor + AutoClip 主力優化器 | `RL.optimizers.make_adafactor_autoclip` | `research_rl.real_opt_watchdog.optimizers.make_optimizer("adafactor_autoclip")`，實際類別是 `research_rl.wild_path_lab.tri_hybrid_opt._AdafactorAutoClip`（`real_opt_watchdog/runner.py` 的 `CHAMPION`，只引用事實，未匯入 runner） | 橋接 |
| AdamW 對照 | `RL.optimizers.make_adamw` | 同一工廠的 `make_optimizer("adamw_ref")`，即 `torch.optim.AdamW` | 橋接 |
| 優化器狀態位元組 | `RL.optimizers.optimizer_state_bytes` | `research_rl.real_opt_watchdog.optimizers.optimizer_state_ledger` | 橋接，另用 `RL._bridge.tensor_bytes` 獨立重算 |
| 零額外探針看門狗 | `RL.watchdog.SnapshotWatchdog` | `research_rl.real_opt_watchdog.watchdog.ZeroProbeWatchdog`、`WatchdogConfig` | 橋接 |
| 低頻快照與回滾 | 同上 | `research_rl.real_opt_watchdog.watchdog.CheckpointStore` | 橋接；「每 N 步一張、最多保留 K 張」是自行加的 |
| 類 LoRA 低秩合併 | `RL.low_rank.merge_low_rank` | `research_rl.blackbox_tlc_nsr.qwen_experts.materialize_delta`、`LoRAFactors` | 橋接（匯入會連帶載入 transformers） |
| 原版 LoRA 投影 | 只在 `tests/blueprint/test_rl_low_rank_router.py` 做前向等價比對 | `research_rl.blackbox_tlc_nsr.qwen_experts._LoRAProjection` | 橋接（僅測試） |
| 類 LoRA 低秩訓練層 | `RL.low_rank.LowRankLinear`、`LowRankUpdater` | — | 自行實作 |
| 正向梯度估算（成對微擾／JVP） | `RL.low_rank.forward_gradient` | — | 自行實作（`research_rl/forward_only` 的 SPSA 為私有且綁定實驗稽核） |
| 貝葉斯／代理超參搜尋＋早停 | `RL.hpo.SurrogateSearch`、`RandomSearch` | — | 自行實作（GP＋EI；research_rl 沒有對應元件） |
| 五專家多標籤軟路由 | `RL.router.MultiLabelSoftRouter` | — | 自行實作 |
| 互斥單標籤路由（對照） | `RL.router.SingleLabelRouter` | `research_rl.tlc_rote_sparc.rote_router.RoteRouter(include_reject=False)` | 橋接 |
| Sep-CMA-ES 黑箱合併 | `RL.blackbox.run_sep_cma_merge` | `research_rl.blackbox_tlc_nsr.merge_search.SepCMAES` | 橋接（未用 `FailureFeedback` 負面排斥） |
| CW-NSR／W-REINFORCE | `RL.blackbox.run_cw_nsr` | `research_rl.blackbox_tlc_nsr.negative_rl.signed_advantages`、`negative_rl.ARMS`、`rl_audit.group_advantages`、`rl_audit.production_kernels` | 橋接元件；策略與任務是小型線性賭局替身 |
| 分階段調度（My RL） | `RL.staged.StagedTrainer` | 單一個橋接的 `_AdafactorAutoClip` | 調度邏輯自行實作 |
| 照妖鏡、閉式修正、異常回退 | `traditional.*` | — | 自行實作 |
| 無狀態穩定層 | `network.utils.StatelessGuardNorm`、`stateless_clip_grad_` | — | 自行實作（借 AutoClip 的百分位數想法，但不保留歷史） |
| H-Net 動態分塊、BPB | `network.utils.DynamicHNetChunker`、`compute_bits_per_byte` | — | 自行實作的最小版本 |
| Transformer／Mamba／LNN／CNN 候選 | `network.utils.arch_candidates.*` | — | 自行實作的最小版本（SSM、液態標 `minimal=True`） |
| 激活彩票、路徑模仿、公式蒸餾、物理回插 | `network.formula.*` | — | 自行實作（`research_rl/` 沒有第五章的實作） |
| 置信度追蹤、定向 SWE、AI Scaffolding | `RSI.*` | — | 自行實作 |

---

## 4. 怎麼執行

以下指令都在專案根目錄執行。Python 固定用 `/Library/Frameworks/Python.framework/Versions/3.13/bin/python3`（下稱 `python3`），一律加 `-B`，全部在 CPU 上跑。

### 4.1 單元測試

```bash
# 全部（133 個測試，約 11 秒）
python3 -B -m unittest discover -s tests/blueprint -p "test_*.py" -v

# 只跑單一套件
python3 -B -m unittest discover -s tests/blueprint -p "test_traditional_*.py" -v
python3 -B -m unittest discover -s tests/blueprint -p "test_network_utils_*.py" -v
python3 -B -m unittest discover -s tests/blueprint -p "test_network_formula_*.py" -v
python3 -B -m unittest discover -s tests/blueprint -p "test_rl_*.py" -v
python3 -B -m unittest discover -s tests/blueprint -p "test_rsi_*.py" -v

# 既有回歸測試（與本藍圖無關，但交付前要一併確認）
python3 -B -m unittest discover -s tests/research_rl -p "test_*.py"
```

### 4.2 五個示範模組

每個示範都要用 `--out` 指定輸出路徑，`--seed` 可選（預設 0）。輸出是 JSON，最外層固定為 `meta`／`results`／`caveats`，格式見 `docs/BLUEPRINT_SPEC.md` 第 6 節。**不要把輸出寫進 `runs/`。**

```bash
python3 -B -m traditional.demo      --out /tmp/traditional.json      # 約 0.3 秒
python3 -B -m network.demo          --out /tmp/network.json          # 約 1.6 秒
python3 -B -m network.formula.demo  --out /tmp/network_formula.json  # 約 6.5 秒
python3 -B -m RL.demo               --out /tmp/RL.json               # 約 3 秒
python3 -B -m RSI.demo              --out /tmp/RSI.json              # 約 0.7 秒
```

（耗時是共用 CPU 上單次量測的參考值。）

### 4.3 互動看板

- **開啟**：直接用瀏覽器打開 `dashboard/blueprint.html`，不需要伺服器，也沒有外部 CDN。看板透過 `<script>` 載入 `dashboard/data/blueprint-data.js`，所以在 `file://` 下也能讀。
- **重新產生資料**：重跑五個示範與單元測試，並重新打包。

  ```bash
  python3 -B dashboard/tools/build_blueprint_data.py --run-demos --run-tests
  ```

  這支工具只會寫入 `dashboard/data/`：五份示範 JSON 與 `blueprint-data.js`／`.json`。`keep_cut.json` 由本文件的負責人維護，打包時只讀取。
- **其他用法**：
  - 不加參數：只重新打包現有 JSON。
  - `--seed N`：換示範種子。
  - `--manifest <清單> --snapshot <快照 JSON>`：加上零改動檢查。

  詳見工具檔頭說明。
- 看板與打包工具由協調者維護。本文件只說明用法。

---

## 5. 演進路線

三個階段依序推進。前一階段的「完成條件」是後一階段的「進入條件」之一。

### P0　TLC 主線衝 ICML（現在）

- **要回答的問題**：在持續多域增量學習中，「凍結主幹＋隔離 SwiGLU 專家＋CREST-Margin 無 Oracle 路由＋SPARC 獨立讀出校準（＋可選 1-bit 壓縮回放）」的組裝態，能否在真實規模（3B／7B，或 500M 正交五專家）上同時做到三件事：不坍塌、舊能力保留，以及明確勝過「物理折回單稠密」軌道與等權合併、TIES、標準 GRPO 等基線。
- **進入條件**：
  - 18 輪的 Keep 元件都已有可匯入的實作（`research_rl/` 已具備）。
  - 雙 RTX 5090 的 CUDA 環境通過 `tests/research_rl` 全套。
  - 本檔第 6 節檢核表全部打勾。
- **可量測的完成條件**（全部在留出資料、10 個以上種子、報配對差信賴區間）：
  1. 組裝態連續 ≥4 域增量：坍塌數 0；舊能力保留率與「不編輯基座」並列報告。
  2. 新類搶奪率（舊類被判成新類）與分佈外改寫輸入上的路由準確率**分開報**。審計指出 99.79% 只算分佈內，這次必須補上改寫輸入。
  3. 折回單稠密軌道：先通過「單專家本域 pass@1 ≥ 底座 +20 pp」的 gate，再以 1,024～4,096 條 rollout 跑 CW-NSR，與等權、TIES、標準 GRPO 對照。
  4. 顯存與吞吐曲線在同預算下報告（由照妖鏡評估器把關）。
- **主要風險**：
  - 審計指出的「門禁全過 ≠ 結論成立」：每個分數旁都要列未訓練基座與機率水準。
  - 一句話裡不要混用不同評估密鑰的數字。
  - 3 種子的排名在幾個百分點內不可信。
  - 0.8B 上的負面排斥「位移觸發 0 次」，換大模型後也可能仍不觸發。
- **從這次小規模示範到真實規模還差什麼**：
  - 本次四個套件只提供機制骨架與橋接（例如五專家路由只在合成交叉樣本上示範）。
  - 還缺：500M／3B 級的實際專家訓練、真實多域語料與留出切分、CUDA 上的吞吐與峰值記憶體實測、10 個以上種子的統計。

### P1　第五章：激活路徑顯式公式蒸餾

- **要回答的問題**：在真實預訓練模型（先 Qwen3.5-0.8B，再 3B 以上）的算術或邏輯子任務上，能否找到「特定問題實際激活」的神經元子路徑，並滿足兩件事：①切掉它，該子任務明顯掉分（因果）；②把它擬合成顯式公式再回插，留出任務得分保留率高、位元組壓縮比顯著。
- **進入條件**：
  - `network/formula/` 在玩具網路上的四類子電路（算術、邏輯門、門控標量律、狀態衰減律）示範完成，且「錯誤公式對照明顯較差」成立。
  - P0 的底座至少有一個穩定的專家模型可供解剖。
- **可量測的完成條件**：
  1. 至少一類子電路在真模型上通過因果檢驗：只切不接的子任務得分下降，超過預先固定的門檻。
  2. 回插後留出得分保留率 ≥ 預先固定的門檻，同時報告分佈邊緣的偏離曲線。
  3. 壓縮比用實際位元組計算（公式編碼含係數）。
  4. 與「θ0 靜態彩票」「隨機同大小子路徑」兩個對照並列。
  5. 對同一子電路換種子重做，公式結構一致，或如實報告不一致。
- **主要風險**：
  - 真模型的能力可能分散在大量神經元，沒有可乾淨擬合的小子路徑。
  - 符號擬合可能在訓練分佈內很準、在邊緣失效（`fast_matmul` 的教訓：連續擬合不等於精確公式）。
  - 激活高的神經元不一定有因果作用。
- **從這次小規模示範到真實規模還差什麼**：
  - 本次的玩具網路是「已知規律寫在裡面」的設定。
  - 真實模型需要：大批量的激活收集（記憶體）、跨層子路徑而非單層、針對 tokenizer 與位置的對齊、更大的基函數庫與更嚴的剪項準則，以及「子任務得分」的客觀評測集。

### P2　第六章：SWE ＋ RSI 閉環

- **要回答的問題**：模型能否在外部唯讀驗證器的監督下，以「置信度定位 ＋ 成對微擾定方向」的自權重編輯，在留出客觀任務上持續進步，且任何退化都會被回滾、任何自評作弊都會被攔截。
- **進入條件**：
  - `RSI/` 的小規模閉環示範完成，並與隨機方向、置信度定方向、隨機定位三個對照在 ≥5 個種子上並列。
  - P1 至少產出一類可解釋的子電路，讓編輯可以落在已知意義的位置上。
  - `AIScaffoldingGuard` 的留出資料與評分函式和編輯器隔離（行程或檔案權限層級，而不只是 Python 物件層級）。
- **可量測的完成條件**：
  1. 在真模型的一組客觀任務（如算術、程式單元測試）上，經過 N 輪閉環後，留出得分的提升超過「隨機定位」與「隨機方向」對照的配對差信賴區間。
  2. 紅隊作弊攔截率 100%，誠實模型誤攔率在預先固定門檻內。
  3. 每次回滾後權重逐位相同。
  4. 舊能力保留率與未編輯基座並列。
- **主要風險**：
  - 本機 18 輪中，「自我編輯會變好」還沒有被證實過（`se_minimal`）。
  - 驗證器若在同一行程內就可能被繞過（審計第 24 項）。
  - 方向探針資料與驗收資料若重疊，等於拿驗收集擬合。
  - 置信度在大模型上可能嚴重失準。
- **從這次小規模示範到真實規模還差什麼**：
  - 本次是合成小模型上的閉環。
  - 真實規模需要：在 LoRA 或低秩通道上編輯（不動全參）、行程外的驗證器服務、低狀態快照的磁碟或顯存成本評估、長序列多輪的漂移監控，以及與 SFT 和 RL 管線的銜接。

---

## 6. 紅線與工程防坑檢核表

動手前與交付前各檢查一次。

| # | 項目 | 檢查方式 | 依據 |
|---|---|---|---|
| 1 | **封存檔案零改動**：`runs/` 下 19 份 JSON、`research_rl/`、`examples/`、`tests/research_rl/`、`verl/` 的既有檔案一個位元組都不動，也不在其中新增檔案 | 修改前後的 SHA-256 清單逐檔比對；`research_rl.real_opt_watchdog.guards.source_snapshot()` 前後相同 | 需求書第一節 |
| 2 | **固定評測語料零改動**：`README.md`、`docs/research_rl/README.md`、`docs/research_rl/DEPLOY_GPU.md`、`docs/research_rl/API.md` | SHA-256 比對；這四份會改變 `tlc_rote_sparc` 的評測 token 數與 NLL | 需求書第一節 |
| 3 | **git 只用唯讀指令**：只用 `status`、`diff`、`log`、`show`、`ls-files` | `git status --porcelain` 只多出預期的新檔 | 共同規則 |
| 4 | **只匯入橋接**：只 `import research_rl...` 的元件層級符號，不複製原始碼，不呼叫任何實驗的 `main`、`run_*` 或基準腳本，也不呼叫會寫入 `runs/`、`outputs/` 的函式 | 程式審查；橋接採延遲匯入，失敗時給清楚錯誤 | 共同規則 |
| 5 | **BPB 鎖定**：凡涉及分詞或分塊的語言模型評測，主指標用 bits-per-byte，分母是原始位元組數 | 測試：同一文字切得更碎時，每詞元 loss 下降但 BPB 不下降 | 第三章 |
| 6 | **同預算對照**：任何「新方法勝出」都要在同牆鐘、同狀態位元組或同前向次數下比較；預算不等就拒絕比較 | `LitmusBaselineEvaluator` 拒絕案例；報告列出實際用掉的預算 | 第二、七章；`wild_path_lab`、`forward_only` |
| 7 | **無狀態穩定層**：外掛穩定層不得有可訓練參數或會漂移的緩衝 | 測試 `has_parameters == False`、`has_buffers == False` | 第二章；`stabilizer_ufr` |
| 8 | **多標籤路由**：專家路由輸出各自獨立的激活強度，可同時啟動語言軸與任務軸；不用互斥 softmax 單選 | 交叉樣本對照：單標籤路由會讓其中一軸拿不到訊號 | 第四章（設計處方，`v2_followup` 未直接支持） |
| 9 | **低秩子空間**：黑箱或前向估算的更新只放在低秩（rank 4～8）子空間或隔離模組；基礎權重凍結，合併前後輸出一致 | 測試合併前後最大絕對差；實測低秩與全參前向估計的變異數 | 第一、二章（處方，部分支持） |
| 10 | **外部唯讀驗收與回滾**：自我編輯由外部驗證器在其自持的留出資料上驗收；未進步或退化就回滾，且逐位相同；方向探針資料與驗收資料分開 | 紅隊：滿分置信度作弊被攔、壞編輯被回滾且權重逐位相同 | 第六章；審計第 24、25 項 |
| 11 | **對照組必備**：每個成功案例旁邊都有一個失敗對照（錯誤公式、隨機方向、隨機定位、單標籤路由等） | 測試與示範輸出中並列 | 共同規則 |
| 12 | **基座與機率水準並列**：每個分數旁列未訓練基座與隨機猜測水準 | 報告欄位 | 審計第 2、5、6 項 |
| 13 | **不混用評估密鑰**：同一句話裡的數字來自同一次評估 | 報告審查 | 審計第 1 項 |
| 14 | **種子數與信賴區間**：要在幾個百分點內排名方法時，種子數 ≥10 並報配對差區間；3 個種子只能做描述 | 報告審查 | 審計建議第 4 項 |
| 15 | **規模誠實**：模組說明與示範輸出標明參數量、資料筆數、種子數；沒有效果時寫進 `caveats` | 示範 JSON 的 `meta.scale_note` 與 `caveats` | 共同規則 |
| 16 | **測試不依賴牆鐘與全域狀態**：可注入時鐘、每個測試自己設種子、不改全域預設，在 CPU 上跑 | 測試審查；整套 `tests/blueprint` 2 分鐘內跑完 | 共同規則 |

---

## 附錄 A　外部參考：MiniMax-M4 技術報告對照

### A.1　這份報告是什麼、可以信到什麼程度

- **來源**：MiniMax 自己發表的 "MiniMax-M4: Scaling Model Intelligence Under Compute Constraints"（78 頁）。內容是 M4 的預訓練、中訓練、後訓練與訓練基礎設施。M4 是 2.74T 總參數、66B 激活的 MoE 模型。後訓練先並行訓練 28 個領域 RL 專家，再用在策略蒸餾（MOPD）合回單一模型。
- **可信度**：報告中的分數與對照都是**廠商自報**，沒有經過獨立驗證。報告裡的訓練端對照圖（Figure 5、6、16、17、18、19、27）都沒有寫種子數、變異數或誤差線。依本檔紅線第 14 條，這些只能當作描述，不能當作排名或因果證據。
- **規模**：M4 與本機（Qwen3.5-0.8B、合成小模型、通常 3 個種子）差了好幾個數量級。報告的結論不外推到本機，本機 18 輪的結論也不能拿來否定報告。
- **報告前後說法不一致的地方**：p29、p30、p39 說 MOPD 整合「近零損失、達到或超越個別專家」，但 p65 的限制段承認整合後的模型「不一定達到對應專家的最佳表現與 token 效率」。正面說法唯一的圖證是 Figure 19，只有三個基準，橫軸沒有絕對刻度。本檔引用時只寫「報告聲稱」。
- **用語差異**：報告的 RSI 是中訓練的一個資料類別（p28），也就是讓模型以代理身分做研究與工程的軌跡。第一章定義的 RSI 是網絡內部的自權重編輯。兩者不能互相印證。
- **對照方式**：逐頁抽出 261 條做法，逐條對照本檔七章與 18 輪，再由獨立查核核對引文與判定。最後判定：與本機無關 106 條、延伸既有 87 條、全新 41 條、本檔已涵蓋 14 條、規模差太多無法比較 13 條。

### A.2　值得在本機做最小實驗的做法

「判定」欄的意思：延伸既有＝本機有相近元件但缺這一步；全新＝本機沒有對應做法。表中的實驗都設計成單卡 32GB 可跑。依 `docs/DUAL_5090_HANDOFF.md`，兩張 5090 是兩台獨立主機，沒有跨機通訊。

| 做法 | 報告頁碼 | 對應章節 | 判定 | 在本機的最小實驗 |
|---|---|---|---|---|
| 入池前預篩：先濾掉持續解不出的題（g07-18）。報告只濾解不出的題；連 8/8 全會的題一起剔除是本檔自己加的 | p32、p34 | 第六章、第四章 | 延伸既有 | 未篩池跑 1,024 條 rollout，對照預篩池；預篩用掉的 rollout 從預篩臂預算扣除（同總前向次數）。看凍結、未經預篩的留出集 pass@1 與有訊號組比例 |
| 只用學生取樣 token 打分的多教師蒸餾（g09-03、g09-06） | p40 | 第四章 | 延伸既有 | 同一批學生 rollout、同樣教師 prefill 次數，取樣 token log 機率差對 `masked_reverse_kl`（全詞表）。看留出 pass@1 與峰值顯存。前提：`RL/` 要先新建縮小版蒸餾 trainer |
| 驗證器移到行程外（g07-09） | p32 | 第六章 | 延伸既有 | `AIScaffoldingGuard` 評分移進子行程，行程內與行程外版各跑 12 輪、同前向次數，加「改寫守衛屬性」紅隊攻擊。看攔截率、誠實模型誤攔率、留出 test log p 增益 |
| 語料層近似去重與基準去污染（g06-09） | p27 | 第四章 | 延伸既有（`assert_disjoint` 已做精確雜湊去重疊） | 先量語料與留出集的 n-gram 重疊率；再訓兩個 LoRA 專家：原始語料對去污染語料，同訓練 token 數。看無重疊子集的 BPB 與 pass@1 |
| 專家只存壓縮後的權重差（g10-14） | p48 | 第一章、第四章 | 延伸既有 | 3～5 個同基座專家，差分存成 top-k 稀疏加 int8 對截斷 SVD，同狀態位元組。看各專家本域留出分數相對未壓縮專家的保留率。報告說壓縮後佔 1%–10%，這是廠商說法 |
| 針對性任務與廣泛任務池共訓（g07-13） | p33 | 第四章、第六章 | 延伸既有 | 只訓針對性族、1：1 混合、1：3 混合三臂，同 1,024 條 rollout。看針對性子類與廣泛留出集 pass@1，≥10 種子。報告只寫 "Empirically"，沒有給數字 |
| 回插公式報逐點殘差的中位數、最大值與位置（g11-10） | p58–59 | 第五章 | 延伸既有 | 四類子電路在留出切線上，延伸到訓練範圍外 1.5 倍；對照參數位元組相同的 `PathImitator`。看最大絕對殘差與範圍外那段的中位數 |
| 每一步非同步快照（g10-22） | p53 | 第一章、第二章 | 延伸既有 | 每步同步、每 8 步同步、每步非同步三臂，同牆鐘。看留出 NLL、額外牆鐘比例與回滾丟失步數。封存數據顯示快照只佔看門狗額外時間約三分之一，預期收益有限 |
| 在方向探針資料植入誘餌（g11-18） | p62–63 | 第六章 | 延伸既有 | 探針資料植入 10% 系統性錯標，驗收資料與 test 保持乾淨，對照無誘餌、同前向次數、≥5 種子。看 test log p 增益與被接受編輯中讓誘餌類錯誤率上升的比例 |
| 計時改用 ABBA 交錯並先做 A/A 檢驗（g05-18） | p25 | 第二章、第七章 | 延伸既有 | 同一設定當兩臂、同牆鐘、10 個種子，比較固定順序與 ABBA 下兩臂留出 NLL 配對差是否為 0 |

**只記錄、不採用**：
- MOPD「近零損失」（p29、p30、p39）與 RL 擴展「未飽和」（p4、p30）是規模綁定的廠商說法。本機 `synthesis_v2` 就地合成 12/12 坍塌、`blackbox_tlc_nsr` 96 條 rollout 無增益，這些結論不因此改判。
- 報告全程使用 Muon＋AdamW，沒有提到 Adafactor，所以不能用來檢驗第二章的主力優化器。

### A.3　對三個路線階段的補充建議

**P0　TLC 主線衝 ICML**

1. **入池前預篩**：CW-NSR 的 1,024～4,096 條 rollout 前，先用底座對每題 rollout 8 次，剔除 0/8 與 8/8 的題。報告預篩前後的有訊號組比例。預篩用掉的 rollout 計入總前向次數。在未經預篩的凍結留出集上，報告 pass@1 配對差信賴區間（≥10 種子）。
2. **去污染報告**：真實多域語料進來時，先報告語料與每個留出評測集的 n-gram 重疊率（門檻事先固定）。每個 pass@1 旁邊並列「確定無重疊子集」的分數。
3. **補一個同預算 SFT 對照臂**：`stage1_only` 是選中的合併模型，RL 更新數與 rollout 數都是 0，不是加長 SFT 臂。若要判斷 RL 是否優於單純多做監督訓練，就要新建一臂「同總前向次數的延長 SFT」，與 CW-NSR、標準 GRPO 並列。

**P1　第五章：激活路徑顯式公式蒸餾**

1. **殘差最壞點**：完成條件第 2 項的偏離曲線，另外報告留出切線上殘差的中位數、最大值與最大值位置。切線延伸到訓練範圍外 1.5 倍（事先固定）。同一條切線上並列參數位元組相同的 `PathImitator` 的相同統計量。

報告對第五章沒有其他直接可用的內容。

**P2　第六章：SWE ＋ RSI 閉環**

1. **行程外驗證器**：把進入條件第 3 項做成可量測的對照。行程內與行程外兩版跑相同輪數與前向次數，加入「直接改寫守衛屬性或留出張量」的紅隊攻擊。要求行程外版攔截率 100%，並報告兩版的誤攔率與留出 test 增益。
2. **探針資料誘餌**：在方向探針資料植入固定比例（例如 10%，事先固定）的系統性錯標。報告被接受的編輯中讓誘餌類錯誤率上升的比例，對照無誘餌、同前向次數、≥5 種子。
3. **快照頻率**：比較每步非同步快照與現行每 8 步同步快照。在持續退化注入下報告回滾時丟失的步數，在乾淨工況下報告額外牆鐘比例。回滾後逐位相同的要求不變。
