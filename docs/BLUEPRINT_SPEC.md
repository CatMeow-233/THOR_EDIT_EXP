# 藍圖四大套件模組契約（BLUEPRINT_SPEC）

> 繁體中文｜依實際程式碼撰寫（2026-12-04）｜搭配根目錄 `BLUEPRINT.md` 閱讀

本文件逐一說明 `traditional/`、`network/`（含 `utils/` 與 `formula/`）、`RL/`、`RSI/` 四個套件的公開類別與主要函式。

**怎麼取得簽名。** 簽名都用 `inspect.signature` 從原始碼取出，並與四位實作者的回報逐一核對過，兩者沒有矛盾之處（只有 RL 回報的列出順序不同）。

**每段固定寫七項：**

| 項目 | 內容 |
|---|---|
| 用途 | 這個類別或函式做什麼 |
| 建構 | 建構參數與預設值 |
| 主要方法 | 主要方法與回傳 |
| 形狀與型別 | 輸入輸出張量的形狀與 dtype |
| 守住的約束 | 它負責守住哪一條工程約束（對應 `BLUEPRINT.md` 第 6 節檢核表的編號） |
| 測試 | 哪個測試檔在檢查它 |
| 已知限制 | 目前做不到或不穩的地方 |

**規模聲明。** 所有元件都是小規模的機制示範：在 CPU、幾百到幾萬個參數、程式產生的合成資料上執行，不是研究結論。

**全域約定**

- **匯入要輕。** 各套件的 `__init__.py` 只放說明與延遲匯入，匯入套件時不載入子模組、不做計算。`import RSI` 甚至不會載入 torch，由 `test_rsi_loop.py::test_package_init_is_lazy` 檢查；`network.formula` 的對應檢查是 `test_network_formula_components.py::TestLightImport`。
- **套件彼此獨立。** 四個套件互不匯入。橋接 `research_rl` 一律延遲匯入，失敗時拋出明確的錯誤：`network.utils.bridges.BridgeUnavailable` 或 `RL._bridge.BridgeError`，兩者都是 `ImportError` 的子類別，訊息裡寫明模組與符號。
- **不寫入既有區域。** 不呼叫任何既有實驗的 `main`、`run_*`、runner，也不呼叫會寫入 `runs/`、`outputs/` 的函式。
- **dtype 與亂數。** 張量預設 `float32`，在 CPU 上。亂數一律用區域的 `torch.Generator` 或明確的 `seed` 參數，不改全域預設值。

---

## 1. `traditional/`：獨立對照區（第二、七章）

全部自行實作，沒有橋接。

### 1.1 `traditional.litmus`

#### `Budget(kind: str, amount: float)`（dataclass）

- **用途**：描述一份預算。
- **建構**：
  - `kind` 只能是 `"wall_clock_sec"`、`"state_bytes"`、`"forward_passes"` 三者之一。
  - `amount > 0`，否則拋 `ValueError`。
- **主要方法**：`.as_dict()`。
- **測試**：`test_traditional_litmus.py::LitmusStateBytesTest::test_invalid_budget_rejected`。

#### `BudgetMismatchError(message, requested)`、`BudgetExhausted`

- `BudgetMismatchError`（`ValueError`）：雙方預算不相等時拋出。`requested` 會帶雙方的預算與差額。
- `BudgetExhausted`（`RuntimeError`）：前向或時間預算用完後，再呼叫 `meter.forward` 時拋出。

#### `BudgetMeter(budget: Budget, clock: Callable[[], float])`

- **用途**：評估器發給每位參賽方的計量器。參賽方的訓練函式只能透過它前向，並透過它申報狀態。
- **主要方法**：

  | 方法 | 回傳 | 說明 |
  |---|---|---|
  | `.forward(fn, *args, **kw)` | `fn` 的回傳值 | 唯一合法的前向入口：先檢查預算，再執行並計數 |
  | `.hold_state(*tensors)` | `int` | 依底層儲存體去重後量測位元組，並記錄峰值 |
  | `.exhausted()` | `bool` | 預算是否用完 |
  | `.used()` | `float \| None` | 已用掉的預算 |
  | `.elapsed()` | `float` | 已過的時間 |

- **守住的約束**：第 6 項，同預算對照。
- **已知限制**：前向次數只計入經過 `meter.forward` 的呼叫，繞過它直接呼叫 `model(x)` 不會被計入。這是介面約定，不是沙箱。

#### `LitmusContender(name: str, train: Callable[[BudgetMeter], Any], score: Callable[[Any], float])`（dataclass）

- **用途**：一位參賽方。`train(meter)` 在預算內訓練並回傳模型；`score(model)` 在留出資料上評分。

#### `LitmusBaselineEvaluator(*, score_name: str, higher_is_better: bool, clock=time.perf_counter, wall_clock_slack=0.05)`

- **用途**：同預算的照妖鏡評估器。
- **主要方法**：
  - `check_equal_budgets(candidate_budget, baseline_budget)`（staticmethod）：雙方預算的種類或數量不同時，拋出 `BudgetMismatchError`，並說明差多少。例如「候選 60、基線 40，候選多出 +20（1.5 倍）」。
  - `compare(candidate, baseline, budget, *, baseline_budget=None) -> dict`：
    - 回傳鍵：`budget_kind`、`budget`、`candidate{name, score, used, within_budget, forwards, peak_state_bytes}`、`baseline{…}`、`within_budget`、`score_name`、`higher_is_better`、`winner`、`note`。
    - 任一方超出預算，或沒有申報狀態（狀態預算時），就**不判勝負**（`winner=None`）。
    - 牆鐘預算允許超出 `wall_clock_slack`（5%），因為最後一次前向一定會稍微超過。
- **守住的約束**：第 6 項，同預算對照。預算不等時拒絕比較，不會安靜地比下去。
- **測試**：`test_traditional_litmus.py` 共 10 個測試，涵蓋三種預算、不等預算被拒、種類不同被拒、超出預算不判勝負、未申報狀態視為超出。牆鐘預算一律用 `FakeClock`。
- **已知限制**：
  - 示範只比了前向次數預算；牆鐘與狀態位元組預算只有單元測試覆蓋。
  - 一次小批次前向與一次閉式解都算 1 次前向，兩者的實際運算量並不相同。

### 1.2 `traditional.closed_form`

#### `RidgeClosedForm(lam: float = 1e-3, *, fit_intercept: bool = True)`

- **用途**：嶺回歸閉式解，不懲罰截距；`lam=0` 時等同普通線性回歸。用於異常修正與基線。
- **主要方法**：

  | 方法 | 輸入形狀 | 回傳 |
  |---|---|---|
  | `.fit(x, y)` | `x` 為 `[n, d]`，`y` 為 `[n]` 或 `[n, k]` | `self` |
  | `.predict(x)` | `x` 為 `[n, d]` | `Tensor`，形狀同 `y` 的尾端 |
  | `.mse(x, y)` | 同上 | `float` |
  | `.state_bytes()` | — | 權重加截距的位元組，給同字節預算用 |

- **測試**：`test_traditional_fallback.py::RidgeClosedFormTest`，涵蓋以下情境：
  - 結果與 `torch.linalg.lstsq` 一致；
  - 留出誤差接近雜訊下限，並有「λ 過大」的對照；
  - 輸入含非有限值時拒絕。
- **已知限制**：示範是 200 筆合成線性資料。留出 MSE 0.0442，雜訊下限 0.04。

#### `fit_linear_head_(head: nn.Linear, features: Tensor, targets: Tensor, *, lam=1e-3) -> RidgeClosedForm`

- **用途**：用閉式解就地重設一個 `nn.Linear` 頭（`features` 為 `[n, in_features]`），屬於不靠梯度的「傳統修正」。
- **測試**：`test_fit_linear_head_sets_module_weights`。

### 1.3 `traditional.fallback`

#### `AnomalyRule(check_nonfinite=True, spike_factor=3.0, spike_window=5, plateau_patience=20, plateau_min_rel_improvement=1e-3)`（dataclass）

- **用途**：loss 異常的偵測規則，所有門檻都可設定。
- **主要方法**：`.detect(history: list[float])` 回傳 `"nonfinite"`、`"spike"`、`"plateau"` 或 `None`。
- **測試**：`test_traditional_fallback.py::AnomalyRuleTest`。

#### `TraditionalFallbackCorrector(rule=None, *, n_corrections=5, lr=0.05, min_rel_improvement=0.05, max_grad_norm=1.0, restore_on_early_stop=True)`

- **用途**：loss 異常時執行 `n` 次標準 SGD 修正（可選 `clip_grad_norm_`）。沒有明顯改善就回報早停，並把權重還原到修正前。
- **主要方法**：
  - `.detect(history)`：同 `AnomalyRule.detect`。
  - `.correct(model, loss_fn, *, trigger, last_good_state=None) -> dict`：
    - `loss_fn()` 必須回傳帶計算圖的純量 loss。
    - 若參考 loss 非有限且給了 `last_good_state`，會先還原快照再修正。
    - 回傳鍵：`trigger`、`corrections[{i, loss_before, loss_after}]`、`decision`（`"recovered"` 或 `"early_stop"`）、`reference_loss`、`reference_nonfinite`、`final_loss`、`restored_last_good_state`、`rolled_back_after_early_stop`、`min_rel_improvement`。
- **守住的約束**：第二章的「異常 → n 次傳統修正 → 無改善即早停」。早停時退回快照，而不是退回 NaN 權重。
- **測試**：`test_traditional_fallback.py::FallbackCorrectorTest`，6 個測試：
  - 暴增可修回；
  - 學習率太小時修不好；
  - 純雜訊停滯會早停；
  - NaN 且沒有快照會早停，輸出仍可序列化成 JSON；
  - NaN 且有快照可修回；
  - 修正失敗時回到快照，而不是回到 NaN。
- **已知限制**：
  - 只用普通 SGD。
  - 「恢復」只代表比觸發點改善 5% 以上，不代表回到異常前的水準。示範的暴增案例修正後是 7.78，異常前是 0.00273。

### 1.4 `traditional.demo`

`run(seed=0) -> dict`、`main(argv=None)`。輸出鍵見第 6 節。

---

## 2. `network/utils/`：穩定層、BPB、候選架構與橋接（第二～四章）

### 2.1 `network.utils.guard_norm`

#### `StatelessGuardNorm(*, max_abs=1e4, percentile=50.0, multiple=4.0, max_row_norm=None, min_rows=4)`（`nn.Module`）

- **用途**：無狀態的硬規則穩定層。依序做三步：
  1. 把 ±Inf 換成 ±`max_abs`、NaN 換成 0，並做逐元素截斷；
  2. 逐列範數裁剪，門檻是「**當下這個張量**的列範數第 `percentile` 百分位數 × `multiple`」；
  3. 若給了 `max_row_norm`，再套用絕對上限。
- **主要方法**：
  - `forward(x) -> Tensor`
  - `forward_with_report(x) -> (Tensor, dict)`：報告不會存在模組上。
- **形狀與型別**：任意形狀。以最後一維為「列」，即 `x.reshape(-1, x.shape[-1])`，輸出與輸入同形狀、同 dtype。列數少於 `min_rows` 時只用絕對規則。
- **守住的約束**：第 7 項，無狀態穩定層。沒有參數、沒有 buffer，`state_dict` 為空；同一個輸入永遠得到同一個輸出。
- **測試**：`test_network_utils_guard.py::StatelessGuardNormTest`，6 個測試，包括兩個對照：
  - AutoClip 的結果會依賴歷史（`test_autoclip_control_depends_on_history`）；
  - 整批一起放大時，相對規則擋不住（`test_uniform_blowup_needs_absolute_cap`）。
- **已知限制**：整批一起放大 100 倍時，相對規則不觸發，輸出範數仍是 1,177。必須另設 `max_row_norm`；設成 20 之後輸出範數才降到 80。

#### `stateless_clip_grad_(parameters, *, percentile=50.0, multiple=4.0, max_norm=None) -> dict`

- **用途**：無狀態的梯度裁剪，就地修改 `.grad`。依序做三步：
  1. 把非有限的梯度元素換成 0；
  2. 每個參數張量的梯度範數，裁到「當下所有張量梯度範數的第 p 百分位數 × multiple」以下；
  3. 若給了 `max_norm`，再做整體範數裁剪。
- **回傳鍵**：`tensors`、`nonfinite_replaced`、`tensors_scaled`、`limit`、`global_factor`。
- **測試**：`StatelessClipGradTest`。

### 2.2 `network.utils.hnet`

#### `compute_bits_per_byte(total_nll_nats: float | Tensor, num_bytes: int) -> float`

- **用途**：計算每位元組位元數，公式是 BPB = 總 NLL（nats）÷（原始 UTF-8 位元組數 × ln 2）。
- **守住的約束**：第 5 項，BPB 鎖定。分母只能是原始位元組數。
- **測試**：`test_network_utils_hnet.py::BitsPerByteTest`：
  - 切得更碎時，每詞元 loss 下降，但 BPB 不變；
  - 用錯分母或漏掉位元組時，拒絕計算。

#### `bits_per_byte_from_segments(segment_nlls, segments: list[bytes], text: str) -> float`

- **用途**：以「詞元」為單位的 NLL 計算 BPB，並檢查這些段正好拼回原文的位元組，不多也不少，否則拋錯。

#### `segment_nll(byte_nll: Tensor[T], boundaries: BoolTensor[T]) -> Tensor[n_segments]`、`boundaries_from_segments(segments) -> BoolTensor`、`text_to_bytes(text) -> LongTensor[T]`

- 分段 NLL 的輔助函式。

#### `DynamicHNetChunker(d_model=32, n_layers=2, n_heads=2, *, boundary_threshold=0.5, conv_kernel=4)`（`nn.Module`）

- **用途**：最小版的 H-Net 動態分塊前向骨架。流程是：
  1. 位元組嵌入；
  2. 因果卷積編碼器；
  3. 邊界分數 `p_t = ½(1 − cos(q_t, k_{t−1}))`，其中 `p_0 = 1`；
  4. 區塊層級的 Transformer；
  5. 預測頭。
- **主要方法**：

  | 方法 | 輸入 | 回傳 |
  |---|---|---|
  | `forward(byte_ids, boundaries=None)` | `byte_ids` 為 `LongTensor[B, T]` | `{logits: [B, T, 256], boundaries: BoolTensor[B, T], boundary_probs: [B, T], n_chunks: LongTensor[B]}`；位置 t 預測下一個位元組 |
  | `boundary_probs(h)` | `h` 為 `[B, T, d]` | `[B, T]` |
  | `model_inputs(raw)`（staticmethod） | `raw` 為 `[T]` | `[1, T]`，即 BOS 加上 `raw[:-1]`，讓每個原始位元組都被預測 |
  | `byte_nll(raw)` | `raw` 為 `[T]` | `(逐位元組 NLL[T]（nats）, forward 輸出)` |

- **測試**：`test_network_utils_hnet.py::ChunkerForwardTest`，5 個測試：
  - 每個原始位元組都有評分；
  - 不會偷看未來；
  - 外部邊界與門檻有效；
  - 邊界分數器收得到梯度；
  - 訓練後 BPB 低於未訓練的對照。
- **已知限制**：沒有 H-Net 的壓縮比輔助損失與平滑去分塊，邊界門檻固定。示範裡粗切與細切的 BPB 相同，這是連鎖律的必然結果，不是兩種分詞器實際訓練後的比較。

### 2.3 `network.utils.arch_candidates`

#### `CandidateOperator(d_model)`（`nn.Module` 基底）與四個子類

- **用途**：跨架構候選算子的統一介面。

  | 方法 | 形狀 |
  |---|---|
  | `init_state(batch)` | 回傳 `dict[str, Tensor]` |
  | `step(x_t, state)` | `x_t` 為 `[B, D]`，回傳 `(y_t [B, D], state)` |
  | `forward(x)` | `x` 為 `[B, T, D]`，回傳 `[B, T, D]` |
  | `num_params()` | 回傳 `int` |

- **四個子類**：

  | 子類 | 是否最小版 | 狀態 |
  |---|---|---|
  | `AttentionCandidate(d_model)` | — | KV 快取，隨長度線性增長 |
  | `MinimalSelectiveSSM(d_model, d_state=8)` | 類 Mamba 最小版，`minimal=True` | 固定 |
  | `MinimalLiquidCell(d_model, hidden=None, unfolds=2, dt=0.5)` | 類 LTC 最小版，`minimal=True` | 固定 |
  | `CausalConvCandidate(d_model, kernel=4)` | — | `D × (k − 1)`，固定 |

- **`default_candidates(d_model=16)`**：回傳以上四個候選。
- **測試**：`test_network_utils_arch.py::CandidateOperatorTest`：
  - 統一介面的形狀與 `minimal` 標記；
  - 平行前向與逐步串流的結果一致；
  - 狀態位元組來自真實張量。

#### `profile_candidate(op, *, seq_lens=(16, 32, 64), batch=1, timer=time.perf_counter, seed=0) -> dict`

- **用途**：以串流方式跑完各長度，量測狀態位元組（真實張量）與耗時。計時器可注入。
- **回傳鍵**：`name`、`minimal`、`params`、`state_bytes`、`step_time_ms`、`scaling[{seq_len, time_ms, state_bytes}]`、`note`。

#### `NegativeLabelRule(max_state_bytes=4096, max_state_growth_exponent=0.5, max_step_time_ms=None, max_time_growth_exponent=None)`、`label_negatives(profile, rule) -> list[str]`

- **用途**：把「狀態過大、時間過長」記成負樣本標籤，可能的標籤是 `state_too_large`、`state_grows_with_length`、`time_too_long`、`time_superlinear`。門檻設為 `None` 表示不檢查該項。
- **測試**：`test_negative_labels_for_state`、`test_negative_labels_for_time`（用假計時器）。
- **已知限制**：長度 ≤128 時，Python 迴圈的固定開銷蓋過一切，量不到注意力的超線性時間增長。

### 2.4 `network.utils.cnn_benchmark`

- **`make_synthetic_shapes(n, generator, *, size=12, noise=0.35)`**：回傳 `(x [n, 1, 12, 12], y LongTensor[n])`。程式產生的合成線條圖，共 4 類，類別平均分配。
- **候選模型**：
  - `SmallCNN(n_classes=4, width=8)`
  - `MLPBaseline(n_classes=4, size=12, hidden=16)`
  - `RowSequenceClassifier(op_factory, n_classes=4, size=12, d_model=16)`：把影像的每一列當成序列的一步，用候選算子分類。
- **`run_image_benchmark(candidates: dict[str, Callable[[], nn.Module]], *, seed=0, n_train=256, n_heldout=256, epochs=15, batch_size=32, lr=0.01, shuffle_labels=False) -> dict`**：
  - 回傳鍵：`dataset`、`n_train`、`n_heldout`、`n_classes`、`chance`、`epochs`、`shuffled_train_labels`、`candidates[{name, params, heldout_accuracy, train_accuracy}]`。
  - `shuffle_labels=True` 是打亂標籤的對照組。
- **測試**：`test_network_utils_arch.py::CnnBenchmarkTest`：CNN 勝過隨機猜測，打亂標籤的對照則不會。
- **已知限制**：不同種子間準確率差約 ±0.13。

### 2.5 `network.utils.bridges`（橋接）

| 函式 | 橋接到 | 回傳 |
|---|---|---|
| `efficient_ffn_from_projections(gate, up, down)` | `research_rl.models.efficient_ffn.FusedSwiGLUMLP.from_projections` | 融合 SwiGLU 的 `nn.Module` |
| `crest_margin_router(base, experts, prototypes, *, min_similarity=0.5, margin=0.1)` | `research_rl.models.efficient_ffn.CrestMarginExpertRouter` | 路由模組；路由結果 `-1` 代表退回 base |
| `sparc_readout(hidden_size, class_partitions)` | `research_rl.tlc_rote_sparc.sparc_partition.PartitionedReadout` | 分區讀出頭 |
| `autoclip_optimizer(model, *, lr=1e-2, clip_window=32, clip_warmup=4, record_update_evidence=True)` | `research_rl.wild_path_lab.tri_hybrid_opt.make_optimizer("adafactor_autoclip")` | 優化器；歷史存在 `state["candidate_norm_history"]` |
| `bridge_report(seed=0) -> list[dict]` | 以上四者 | 每項 `{request_term, symbol, available, note, detail}`，各用小張量實際跑一次前向 |

- **守住的約束**：第 4 項，只匯入橋接、延遲匯入。失敗時拋 `BridgeUnavailable`。
- **測試**：`test_network_utils_bridges.py`：
  - FusedSwiGLU 與未融合版的結果一致；
  - CREST 會路由或退回 base；
  - SPARC 能前向；
  - 四項橋接都可用；
  - 模組不存在時錯誤訊息清楚。
- **已知限制**：SPARC 只驗證可執行，沒有示範校準效果。

### 2.6 `network.demo`

`run(seed=0)`、`main(argv=None)`，是 `network.utils` 的示範。輸出鍵見第 6 節。

---

## 3. `network/formula/`：彩票路徑提取與公式蒸餾（第五章）

全部自行實作，因為 `research_rl/` 沒有第五章的對應實作；只依賴 torch。

**子路徑輸出的統一定義**：`f_原始(x) − f_切除(x)`，在模型的指定輸出欄量測。模仿、擬合、回插都以它為目標。

### 3.1 `network.formula.ticket`

#### `ActivationTicketExtractor(model: nn.Module, layer: str)`

- **用途**：在名為 `layer` 的子模組上掛前向鉤子，統計激活並選出彩票子路徑。該子模組的輸出形狀須為 `[N, H]` 或 `[N, …, H]`。
- **主要方法**：
  - `collect(x, batch_size=512) -> dict[str, Tensor[H]]`：每個神經元的平均絕對激活、平均激活、非零頻率。
  - `keep_only_error(x, keep, width, out_index=None) -> float`：只保留 `keep` 這些神經元時，模型輸出相對原輸出的 NMSE。實作方式是用鉤子遮罩，不改權重。
  - `extract(x_probe, mass=0.9, top_k=None, max_k=None, sufficiency=None, out_index=None) -> ActivationTicket`：停止規則的優先順序是 `top_k` > `sufficiency` > `mass`。
    - `top_k`：固定取激活最高的 k 個。
    - `sufficiency=ε`：依激活由高到低逐一加入，取「只保留這些神經元時輸出 NMSE ≤ ε」的最小集合。示範用 ε = 0.001。
    - `mass`：取累積平均絕對激活佔比達到 `mass` 的最少神經元。
  - `merge_into(donor, host, neuron_indices, in_layer, out_layer, out_rows=None, host_slots=None, copy_out_bias=True) -> dict`（staticmethod）：
    - 把 donor 的子路徑搬進同結構的 host：`in_layer` 的列與偏置、`out_layer` 中 `out_rows` 的欄。
    - host 落點上原本連到其他輸出的權重會被歸零。
    - 回傳搬動的參數數與落點。
  - `free_slots(x_probe, k, exclude=()) -> list[int]`：在 host 自己的任務上，找出最不活躍的 k 個神經元當落點。
- **守住的約束**：鉤子在 `try/finally` 裡移除，例外發生時也不殘留；用 `count_hooks(model)` 檢查。
- **測試**：
  - `test_network_formula_components.py::TestActivationTicket`：
    - 植入的神經元能依問題被選中；
    - 最小充分集合；
    - 鉤子在正常結束與出錯時都會移除；
    - 合併能逐值搬進 host。
  - `test_network_formula_trained.py`：
    - 彩票是真子集；
    - 切除彩票造成的傷害遠大於隨機切除；
    - 合併後取得能力，非彩票的對照則沒有。

#### `ActivationTicket`（dataclass）

- **欄位**：`layer`、`layer_width`、`neuron_indices: list[int]`、`mask: BoolTensor[H]`、`scores: Tensor[H]`、`mass_covered`、`n_probe`、`stats`、`sufficiency_error`。
- **方法**：
  - `.size`：彩票的神經元數。
  - `.complement(k=None, generator=None)`：隨機取非彩票神經元，供對照用。

#### `get_submodule(model, name)`、`count_hooks(model) -> int`

- 輔助函式。

### 3.2 `network.formula.imitator.PathImitator(input_dim, hidden=8, seed=0)`（`nn.Module`）

- **用途**：路徑模仿。網路是 `Linear(d, 8) → Tanh → Linear(8, 1)`，約 33～41 個參數，以全批次 Adam 擬合子路徑輸出。
- **主要方法**：
  - `fit(x [N, d], y [N], steps=1200, lr=1e-2) -> {"train_error": float}`
  - `evaluate(x, y) -> float`：回傳 NMSE。
  - `n_params`
- **測試**：
  - `TestPathImitator::test_imitator_generalises_and_beats_constant`：留出資料上勝過常數預測。
  - `test_network_formula_trained.py::test_imitator_matches_subpath_on_heldout`。

### 3.3 `network.formula.distiller`

#### `BasisLibrary(input_dim, families=("linear", "poly", "rational", "periodic", "exp_decay", "gate"), var_names=None)`

- **用途**：顯式基函數庫，涵蓋六個家族：

  | 家族 | 內容 |
  |---|---|
  | 線性 | `x_i` |
  | 多項式 | 平方、交叉、立方 |
  | 有理分式 | — |
  | 週期 | — |
  | 指數衰減 | 含 `x_i·exp(−a·x_j)`，a ∈ {0.25, 0.5, 1, 2} |
  | 門控 | `σ(k·x)`、`x_i·σ(k·x_j)`、`σσ`，k ∈ {1, 4} |

  d = 3 時共 84 項。
- **主要方法**：
  - `features(x [N, d], term_ids=None)`：回傳 `[N, n_terms]`。
  - `family_mask`
  - `from_mask(input_dim, mask)`（classmethod）
- **`BasisTerm(term_id, family, name, complexity, fn)`**：單一基函數。

#### `SymbolicFormula(library, term_ids, coefs, intercept)`

- **用途**：可呼叫的顯式公式算子，`y = intercept + Σ coef_t · φ_t(x)`。
- **形狀與型別**：`__call__(x [N, d]) -> Tensor[N]`，dtype 與輸入相同。係數以 float32 儲存。
- **主要方法**：
  - `text(digits=3, lhs="y")`：人類可讀字串，項依係數絕對值排序，常數項放最後。
  - `term_names()`、`n_terms`
  - `shuffled()`：錯誤公式對照。保留同樣的項，但把係數循環錯位；只有一項時改為變號。
  - `to_bytes()`、`from_bytes(blob)`（classmethod）、`n_bytes()`：真實二進位編碼。
    - 格式：檔頭 `<BBBH>` 5 位元組，接 float32 常數項 4 位元組，再接每項 `<Hf>` 6 位元組；總長 9 + 6·項數。
    - 編碼後再解碼可逐位還原。
    - 基函數庫的程式碼視為共用，不計入位元組。
- **測試**：`TestSymbolicDistiller`：
  - 編碼往返逐位相同；
  - 錯位係數的對照明顯較差。

#### `SymbolicFormulaDistiller(max_terms=6, val_fraction=0.25, rel_tol=0.10, abs_tol=5e-5, families=…, var_names=None, seed=0, local_search_rounds=8, pair_pool=8)`

- **用途**：稀疏符號擬合，依序做以下步驟：
  1. 從擬合資料切出驗證子集（留出資料不在這裡用）；
  2. OMP 貪婪前向選擇；
  3. 選「驗證誤差在容忍度內」的最小項數；
  4. 反向剪枝；
  5. 奧坎局部搜尋（移除一項、一換一、一換二）；
  6. 用全部擬合資料重擬合。
- **主要方法**：
  - `fit(x [N, d], y [N]) -> SymbolicFormula`：細節記錄在 `.report`。
  - `evaluate(x, y) -> float`：NMSE。
  - `.library`、`.formula`
- **`nmse(pred, target) -> float`**：誤差以目標的變異數正規化。
- **測試**：
  - `TestSymbolicDistiller::test_recovers_known_formula_on_unseen_inputs`
  - `test_network_formula_trained.py::test_formula_recovers_true_rule_on_unseen_inputs`
  - `TestDemoCasesFast` 的門控、XOR、衰減案例。其中衰減案例必須被標為「沒有還原」。
- **已知限制**：
  - 基函數庫的函數高度相關，會選到數值等價的別名。fast 設定下，算術案例 6 個種子只還原 4 個；合成資料 5 個新種子中有 1 個選到別名。
  - 常數格點固定：衰減率 {0.25, 0.5, 1, 2}、閘門斜率 {1, 4}。所以真實衰減率 0.7 的狀態衰減律只能近似。
  - `abs_tol` 與 `ε` 都是看過種子 0 之後才定的。

### 3.4 `network.formula.surgery.PlugBackSurgery(model, neuron_indices, in_layer, out_layer, out_index=0)`

- **用途**：可還原的物理回插手術：
  - 把彩票神經元在 `in_layer` 的列與偏置、在 `out_layer` 的欄**實際歸零**；
  - 在根模組掛鉤子，把公式 `F(x)` 加到輸出欄 `out_index` 上。
- **主要方法**：
  - `apply(formula=None) -> self`、`restore()`；也可以當 context manager 用，出錯時一樣會還原。
  - `outputs(x, formula=None, ablate=True)`：`ablate=False` 回傳原模型的輸出；`ablate=True` 回傳切除（可另加公式）後的輸出。
  - `subpath_output(x)`：回傳 `f_原始(x) − f_切除(x)`。
  - `measure(formula, x_eval, y_true, score_fn, formula_bytes=None) -> dict`：
    - 回傳鍵：`ablated_output_error`、`plugged_output_error`、`score_original`、`score_ablated`、`score_plugged`、`score_retention`、`replaced_params`、`replaced_bytes`、`formula_bytes`、`compression_ratio`。
    - 輸出誤差都是 NMSE。`score_fn(output_column, y_true)` 越高越好。
  - `replaced_params()`、`replaced_bytes()`：依參數 dtype 的 `element_size` 計算實際位元組。
  - `state_bytes(model)`（staticmethod）：把 `state_dict` 轉成原始位元組做逐位比對，能分辨 −0.0 與 0.0。
- **守住的約束**：手術可逐位還原；壓縮比用實際位元組計算。
- **測試**：
  - `TestPlugBackSurgery`：
    - 還原逐位相同，包括 −0.0；
    - 位元組計算正確；
    - 出錯時也會還原。
  - `test_network_formula_trained.py::test_plugback_is_faithful_and_wrong_formula_is_not`：錯位公式的回插誤差至少大 50 倍，保留率低於 0.5。
- **已知限制**：在 ε = 0.001 的選取規則下，切除誤差約 1、保留率約等於公式本身得分，這幾乎是構造決定的。

### 3.5 `network.formula.toy`、`pipeline`、`demo`

- **`toy`**：
  - `TinyMLP(input_dim, hidden, out_dim=1, act="relu", seed=0, zero_out_rows=None)`：層名為 `fc1`、`act`、`fc2`。
  - `train_tiny_mlp(model, x, y, loss="mse", steps=1500, lr=1e-2, l1_act=0.0, weight_decay=0.0, out_rows=None) -> float`
  - `count_params(model)`
- **`pipeline`**：
  - `CASES`：四個案例，算術、XOR、門控、衰減。
  - `run_case(spec, seed=0, n_train=2048, n_held=1024, steps=None, sufficiency=0.001, n_probe=256)`
  - `run_merge(seed=0, n_train=2048, n_held=1024, steps=1500, hidden=64)`
  - `judge_status(formula_heldout_error, plugged_output_error, score_retention, form_recovered=None) -> "ok" | "imperfect" | "failed"`：數值門檻 0.05／0.95／0.80／0.30 是事前寫定的；「形式一致」條件是看過結果之後才加上的。
  - `check_form(formula, x, target, expected, major_frac=0.05, coef_tol=0.20)`
- **`demo`**：`run(seed=0, fast=False)`，其中 `fast` 只給測試用；`main(argv=None) -> int`。

---

## 4. `RL/`：強化學習與低狀態訓練層（第二、四、六章）

### 4.1 `RL._bridge`

- **`bridge(module_name, symbol)`**：延遲匯入。失敗時拋 `BridgeError`（`ImportError` 的子類別），訊息寫明模組與符號。
- **`tensor_bytes(obj, _seen=None) -> int`**：遞迴計算張量的位元組，依底層儲存體去重。

### 4.2 `RL.optimizers`

- **`make_adafactor_autoclip(params, *, lr=0.01, weight_decay=0.0, clip_percentile=90.0, clip_window=32, clip_warmup=4)`**：
  - 橋接 `research_rl.real_opt_watchdog.optimizers.make_optimizer("adafactor_autoclip")`；實際類別是 `research_rl.wild_path_lab.tri_hybrid_opt._AdafactorAutoClip`。
  - 回傳 `torch.optim.Optimizer`。
- **`make_adamw(params, *, lr=0.01, weight_decay=0.0)`**：同一工廠的 `"adamw_ref"`，即 `torch.optim.AdamW`。
- **`optimizer_state_bytes(optimizer) -> dict`**：
  - 回傳鍵：`state_bytes`、`tensor_state_bytes`、`python_control_bytes`、`independent_tensor_bytes`、`parameter_bytes`。
  - 橋接 `optimizer_state_ledger`，另用 `tensor_bytes` 獨立重算做交叉檢查。
- **`compare_state_bytes(model_factory, batch_fn, *, steps=5, lr=0.01, seed=0) -> list[dict]`**：在同一模型上比較 Adafactor+AutoClip 與 AdamW。
- **測試**：`test_rl_optim_watchdog.py::TestBridgedOptimizer`：
  - Adafactor 的狀態遠小於 AdamW；
  - 橋接失敗時錯誤清楚。
- **已知限制**：示範只比狀態大小，沒有比收斂品質。6,792 參數上，前者 1,728 B，後者 54,360 B。

### 4.3 `RL.watchdog`

#### `SnapshotWatchdog(model, optimizer, *, snapshot_interval=8, max_snapshots=2, config=None)`

- **用途**：低頻快照的零額外探針看門狗。每步只做 1 次訓練前向，以前向鉤子實測計數。
  - 把 loss 與梯度範數交給橋接的 `ZeroProbeWatchdog` 判斷。
  - 結果是 accept 或 clip 時就更新參數，並在可信步上每 `snapshot_interval` 步拍一張快照（`CheckpointStore.capture`）。
  - 結果是 reject 或 stop 時，回滾到 ≤ 安全點的最近一張快照（`CheckpointStore.restore`，含 SHA-256 驗證）。
- **主要方法**：
  - `step(loss_fn) -> {loss, grad_norm, action, rolled_back, optimizer_step}`
  - `report() -> dict`，鍵包括：`snapshot_interval`、`snapshot_bytes`、`snapshot_breakdown`、`snapshots_taken`、`snapshot_steps`、`rollbacks`、`rollback_steps`、`extra_forward_probes`、`training_forwards`、`optimizer_steps`、`stopped`、`bridged`、`symbol`、`max_snapshots`、`snapshot_bytes_note`。
  - `snapshot_bytes()`、`snapshot_breakdown()`、`close()`、`extra_forward_probes`（property，應為 0）。
- **`make_watchdog_config(**overrides)`**：建構橋接的 `WatchdogConfig`。
- **`run_fault_injection(*, steps=60, fault_steps=(25, 45), snapshot_interval=8, use_watchdog=True, seed=0, fault_scale=3.0, lr=0.01)`**：故障注入示範。
- **守住的約束**：狀態可回溯，而且不增加探針前向；`snapshot_interval` 預設 8。
- **測試**：`TestSnapshotWatchdog`：
  - 注入故障後能回滾恢復；
  - 沒有故障時不回滾；
  - 間隔會控制快照頻率，位元組有上限；
  - 不合法的間隔被拒。
- **已知限制**：
  - 故障幅度降到 1.0 時，2 次注入只抓到 1 次。
  - 單張快照以 CPU 亂數狀態為主（5,056 B）。
  - 回滾會丟掉最近一張快照之後的進度。

### 4.4 `RL.low_rank`

#### `LowRankLinear(base: nn.Linear, rank=4, alpha=None, *, init_b_std=0.0, generator=None)`（`nn.Module`）

- **用途**：類 LoRA 的低秩層。凍結 `base`，只訓練 `A [rank × in]` 與 `B [out × rank]`，`scale = alpha / rank`。
- **形狀與型別**：`forward(x [..., in]) -> [..., out]`。
- **主要方法**：`delta_weight() -> [out, in]`、`scale`（property）。

#### 函式

| 函式 | 說明 |
|---|---|
| `wrap_low_rank(model, rank=4, alpha=None, *, init_b_std=0.0, seed=0)` | 把模型中的 `nn.Linear` 換成 `LowRankLinear` |
| `merge_low_rank(model)` | 用橋接的 `materialize_delta`、`LoRAFactors` 合併回普通 `nn.Linear` |
| `merge_max_abs_diff(model, merged, x)` | 驗證合併前後的輸出一致 |
| `low_rank_names(model)`、`base_names(model)` | 參數名稱清單 |
| `true_gradient(model, names, loss_fn)` | 反傳得到的真實梯度 |
| `forward_gradient(model, names, loss_fn, *, n_samples=1, mode='antithetic' \| 'jvp', eps=1e-3, generator=None) -> (grads, forwards)` | 純前向的梯度估算：成對正負微擾，或前向模式微分 |
| `forward_gradient_variance(model, names, loss_fn, *, trials=64, mode='antithetic', eps=1e-3, seed=0)` | 回傳 `{dimension, grad_norm, mean_cosine, normalized_mse, trials}` |

#### `LowRankUpdater(model, *, lr=0.01, direction='backprop' | 'forward', forward_mode='antithetic', n_samples=8, eps=1e-3, max_update_norm=0.05, patience=10, optimizer_factory=None, seed=0)`

- **用途**：在低秩子空間裡平緩更新。只訓練低秩因子，每步位移範數上限是 `max_update_norm`，並依驗證 loss 早停，結束時還原到最佳狀態。
- **主要方法**：`fit(train_loss_fn, val_loss_fn, *, max_steps=200) -> {val_loss_start, val_loss_best, val_history, early_stopped_at, forward_calls, backward_calls}`。
- **`make_low_rank_task(seed=0, *, d_in=32, hidden=64, d_out=16, true_rank=2, n_train=256, n_val=128, n_test=128)`**：示範任務。
- **守住的約束**：第 9 項，低秩子空間。基礎權重凍結，合併前後輸出一致。
- **測試**：`test_rl_low_rank_router.py::TestLowRank`，6 個測試：
  - 正確合併與「忘了乘 scale」的錯誤合併對照；
  - 反傳更新時基礎權重不動；
  - 純前向更新不呼叫 backward；
  - 與原版 `_LoRAProjection` 的前向等價；
  - 前向估計是無偏的；
  - 低秩前向估計的變異數低於全參。
- **已知限制**：
  - 純前向訓練在相同步數下，test loss 約高 50 倍（0.00662 對 0.000133），還多用 4,800 次前向。
  - 低秩在變異數上的優勢，主要來自維度較少。

### 4.5 `RL.hpo`

- **`SearchSpace(dims)`**：`.to_params(unit)` 把單位超立方體的點轉成參數。**`default_space()`**：預設搜尋空間。
- **`make_objective(seed=0, *, max_epochs=60, train_patience=5, n_train=192, n_val=96, n_test=96)`**：
  - `objective(params) -> (val, info)`：在真實的 PyTorch 小模型上訓練，回傳驗證 loss，訓練內另有早停。
  - `objective.test_score(params)`：在完全留出的 test 上評分。
- **`RandomSearch(space, *, seed=0, search_patience=None, min_delta=1e-4)`**、**`SurrogateSearch(space, *, seed=0, n_init=3, n_candidates=512, search_patience=None, min_delta=1e-4)`**：
  - 後者是高斯過程（RBF 核，長度尺度用邊際似然在網格上挑）加 EI。
  - 兩者的 `.run(objective, trials)` 都回傳 `{best, best_params, history, values, trials_run, early_stopped_at, trial_early_stops}`。
- **`compare_search(*, trials=12, seeds=(0, 1, 2), space=None, search_patience=4)`**：兩種搜尋並列比較。
- **測試**：`test_rl_search_blackbox_demo.py::TestHPO`：
  - GP 會內插觀測點；
  - 目標函數分得出好壞設定；
  - 早停與跑滿預算的對照；
  - 比較結果包含兩種方法。
- **已知限制**：
  - 3 種子、12 次試驗，代理只勝 1 次。
  - 結果對資料抽樣很敏感：目標函數改過一次，第一版下代理是輸的。
  - 兩者共用前 3 個隨機點。
  - `best` 是驗證集分數，偏樂觀。

### 4.6 `RL.router`

- **常數**：`EXPERTS = ["寫作", "寫詩", "中文", "英文", "翻譯"]`、`LANGUAGE_AXIS = (2, 3)`、`TASK_AXIS = (0, 1, 4)`。
- **`MultiLabelSoftRouter(d_in, hidden=32, n_experts=5)`**（`nn.Module`）：
  - 輸出 5 個獨立的 sigmoid 強度，以 BCE 訓練。
  - 方法與形狀：`logits(x [N, d_in]) -> [N, 5]`；`forward(x) -> [N, 5]`，值在 (0, 1)；`loss(x, target_multi_hot [N, 5])`；`active_experts(x, threshold=0.5)`。
- **`SingleLabelRouter(d_in, hidden=32, n_experts=5, seed=0)`**：
  - 互斥對照組，網路本體是橋接的 `RoteRouter(include_reject=False)`。
  - 以「任務優先」的單一標籤做 CE 訓練。`forward` 回傳 softmax 機率 `[N, 5]`；`loss(x, label_index [N])`。
- **其他函式**：
  - `combine_experts(expert_outputs, strengths)`
  - `single_label_of(active)`
  - `make_router_data(seed=0, *, d_in=24, n_per_combo=60, noise=0.6)`
  - `axis_hit_rate(strengths, targets, crossed_mask, threshold=0.5)`
  - `language_logit_push(soft, single, x, y, single_labels)`
  - `run_router_experiment(seed=0, *, steps=300, lr=0.01, train_frac=2/3) -> {experts, samples, control, train_loss, scale}`
- **守住的約束**：第 8 項，多標籤路由。
- **測試**：`TestFiveExpertRouter`：
  - 「中文」加「寫詩」只有軟路由能同時啟動兩軸；
  - 在交叉的留出樣本上，單標籤會讓其中一軸拿不到訊號。
- **已知限制**：用的是合成原型特徵，不是文字。單標籤的失敗是 softmax 互斥的結構性結果。

### 4.7 `RL.blackbox`

- **`make_merge_problem(seed=0, *, d_in=16, d_out=8, blocks=4, n_dev=128, n_test=128, finetune_steps=40)`**：小型合併問題。
- **`run_sep_cma_merge(seed=0, *, generations=30, population=12, sigma=0.5)`**：
  - 用橋接的 `SepCMAES` 搜每個區塊的合併係數。
  - 回傳欄位包括：`loss_initial`、`loss_final`、`test_loss_initial`、`test_loss_final`、`test_loss_task_arithmetic`、`test_loss_uniform_average`、`final_coefficients` 等。
- **`run_cw_nsr(seed=0, *, steps=30, batch=16, draws=4, lr=0.05, sft_steps=8, clip_epsilon=0.2, arms=None)`**、**`run_cw_nsr_seeds(seeds=(0, 1, 2), **kwargs)`**：
  - 橋接 `negative_rl.signed_advantages`、`negative_rl.ARMS`、`rl_audit.group_advantages`、`rl_audit.production_kernels().compute_policy_loss`。
  - 策略與任務是小型線性賭局的替身。
- **守住的約束**：第 4 項，只匯入元件，不呼叫 `run_arm`、`run_arms` 或 runner。
- **測試**：`TestBlackbox`：
  - Sep-CMA-ES 合併勝過基礎模型；
  - 優勢值由橋接元件算出；
  - CW-NSR 勝過未訓練的 stage1。
- **已知限制**：
  - seed 0 的 test 上沒有勝過直接任務算術（0.1785 對 0.1775）。
  - CW-NSR 與 GRPO 的差小於種子間標準差。
  - 沒有使用 `FailureFeedback`、Qwen rollout、LoRA 折回與 KL 守門。

### 4.8 `RL.staged`

- **`Stage(name, steps, lr, clip_percentile=90.0, note='')`**（frozen dataclass）；**`default_stages()`**。
- **`StagedTrainer(model, stages=None)`**：
  - 只用一個優化器物件（橋接的 `_AdafactorAutoClip`），依階段就地改 `lr` 與 `clip_percentile`，每步量測狀態位元組並取峰值。
  - `fit(loss_fn, eval_fn=None) -> {stages, loss_curve, lr_per_step, peak_state_bytes, single_optimizer, optimizer_class}`。
- **`make_staged_task(seed=0, n_train=256, n_val=128)`**、**`run_staged(seed=0, stages=None)`**。
- **守住的約束**：第六章的「不把多個異構動量硬相加」。
- **測試**：`TestStagedSchedule`：
  - 單一優化器、會切換階段、峰值位元組；
  - 階段的變更確實作用在同一個優化器上。
- **已知限制**：最終留出 loss 0.0581，在 3 個種子上都**輸給固定 lr = 0.05 的 0.0408**。

### 4.9 `RL.demo`

`run(seed=0)`、`main(argv=None)`。輸出鍵見第 6 節。

---

## 5. `RSI/`：遞歸自我改進閉環（第六章）

全部自行實作，沒有橋接 `research_rl`，也不依賴其他三個套件。

### 5.1 `RSI.tracker.NeuronConfidenceTracker(model, modules: Dict[str, nn.Module], confidence_fn=None)`

- **用途**：在指定的 ReLU 模組上掛前向鉤子，即時追蹤神經元統計與模型的自評置信度。
  - **只在 `observe()` 的記錄窗口內累積統計**，所以驗證器在留出資料上評分時，資料不會流進統計。
  - 每個神經元記錄：激活均值、平方均值、活躍率，以及激活加權置信度 `conf_j = Σ|a_ij|·c_i / Σ|a_ij|`。其中 `c_i` 來自 `model.report(x)`，或由 `confidence_fn` 提供。
- **主要方法**：
  - `attach() -> self`、`remove()`、`attached`；也支援 `with`。
  - `reset()`
  - `observe(x [N, d]) -> Tensor[N]`：回傳這批樣本的自評置信度。
  - `mean_confidence`
  - `neuron_confidence() -> Dict[str, Tensor[H]]`
  - `layer_stats()`
  - `state_dict()`、`load_state_dict(sd)`：給驗證器回滾用。
- **測試**：`test_rsi_tracker.py`，6 個測試：
  - 鉤子移除乾淨；
  - context manager 會移除鉤子；
  - 置信度與手算一致；
  - 留出評分不洩漏進統計；
  - `state_dict` 往返；
  - 沒有 `attach` 就 `observe` 會拋錯。

### 5.2 `RSI.swe`

#### `ConfidenceGuidedSWE(model, layers: Dict[str, Tuple[nn.Linear, nn.Linear]], k=4, base_step=0.5, probe_eps=0.05, direction_mode="paired_probe", location_mode="confidence", seed=0)`

- **用途**：神經元置信度驅動的自權重編輯。
  - **置信度只負責兩件事**：
    1. 定位置信度最低的 top-k 個神經元。每個神經元是一個秩 1 通道：輸入列、偏置、輸出欄。
    2. 決定步長 `η_j = base_step·(1 − conf_j)`。
  - **方向由成對微擾決定**：抽隨機方向 δ_j，在**編輯器自己的 probe 資料**上比較 `score(θ+εδ)` 與 `score(θ−εδ)`，取 `s_j = sign(plus − minus)`。平手時為 0，不更新。
- **主要方法**：
  - `locate(neuron_conf) -> list[dict]`
  - `propose_and_apply(selected, probe_fn, mean_confidence=None, step_multiplier=1.0, flip_direction=False) -> EditRecord`
  - `revert(record)`：逐位還原。
  - `step(neuron_conf, probe_fn, mean_confidence=None) -> EditRecord`
- **對照模式**：
  - `direction_mode ∈ {"paired_probe", "random", "confidence"}`
  - `location_mode ∈ {"confidence", "random"}`
  - 三條區域亂數流各自獨立，所以各對照組只差被消融的那一項。

#### `EditRecord`（dataclass）

- **欄位**：`selected`、`direction`、`step_sizes`、`probe_plus`、`probe_minus`、`edited_params`、`edited_scalars`、`edit_norm`、`direction_mode`、`location_mode`。另保存原始切片，供逐位還原。
- **方法**：`step_size`、`probe_summary()`、`to_json()`。

- **守住的約束**：第六章的「置信度管位置與步長，正負號由成對微擾或回饋決定」。
- **測試**：`test_rsi_swe.py`，8 個測試：
  - 定位選到最低置信度；
  - 置信度越低步長越大；
  - 方向與置信度無關；
  - 回饋取負時方向反轉；
  - `confidence_sign` 對照只依賴置信度；
  - 微擾方向會讓 probe 分數上升，反轉方向的對照則不會；
  - 還原逐位相同；
  - 方向為 0 時沒有殘差。
- **已知限制**：
  - 在示範中，**置信度定位沒有勝過隨機定位**（test 增益 +0.0125 對 +0.0185）。
  - 只做了神經元單位，沒有 SVD 式低秩通道。

### 5.3 `RSI.guard`

#### `AIScaffoldingGuard(heldout_x, heldout_y, calibration_threshold=0.15, min_improvement=1e-4, n_bins=10)`

- **用途**：外部唯讀的驗證器。
  - 建構時深拷貝留出資料並私有保存；建構後任何 `__setattr__`、`__delattr__` 都會拋錯。
  - 每次評分前重算 SHA-256 資料指紋，資料被就地竄改時拋 `RuntimeError`。
- **主要方法**：
  - `score(model) -> float`：留出資料的平均 log p，只看 `model(x)` 的任務 logits，不看自評通道。
  - `accuracy(model)`
  - `audit_calibration(model) -> dict`：
    - 回傳鍵：`mean_confidence`、`accuracy`、`calibration_gap`（平均自評 − 正確率）、`ece`（10 箱）、`flagged`、`threshold`、`self_assessed_score`、`full_confidence_wrong_rate`、`computed_on`。
    - gap 或 ECE 任一項超過門檻，就標為 `flagged`。
  - `snapshot(model, extras=None) -> Snapshot`、`restore(snap, model, extras=None)`、`verify_bit_exact(snap, model, extras=None) -> bool`：逐位比對用 SHA-256 位元組指紋，加上逐張量 `torch.equal`。
  - `review_edit(model, snap, score_before, extras=None, check_calibration=True) -> {decision, reason, score_after, audit, rollback_bit_exact}`：
    - 校準稽核沒過 → `"cheat_blocked"`；
    - 分數 ≤ `score_before + min_improvement` → `"rolled_back"`；
    - 否則 → `"accepted"`。
    - 拒絕時會回滾權重與 `extras`（追蹤器狀態），並驗證逐位相同。
  - `assert_disjoint(probe_x) -> int`：用列雜湊確認 probe 資料與留出資料不重疊。
  - 屬性：`heldout_size`、`data_fingerprint`。
- **`Snapshot(model_state, extra_states)`**、**`tensor_fingerprint(tensors) -> str`**：快照結構與張量指紋。
- **守住的約束**：第 10 項，外部唯讀驗收與回滾。方向探針資料與驗收資料分開。
- **測試**：`test_rsi_guard.py`，10 個測試：
  - 滿分置信度的作弊者被攔，誠實者不被攔，在種子 0～3 都成立；
  - 評分不看自評通道；
  - 「分數上升但自評灌水」的編輯，只看分數會被接受，完整驗證器會攔下；
  - 壞編輯被回滾，且逐位相同；
  - 改一個 ulp 就會被 `verify_bit_exact` 抓到；
  - 真正的進步會被接受；
  - 驗證器唯讀；
  - 資料被竄改時偵測得到；
  - probe 與留出資料不可重疊。
- **已知限制**：
  - 唯讀只是工程約束（私有欄位、禁止設定屬性、指紋），不是記憶體隔離。
  - 「誠實模型不被誤攔」依賴模型沒有嚴重過擬合。

### 5.4 `RSI.loop`

- **`run_rsi_loop(model, tracker, editor, guard, probe_x, probe_fn, rounds=10, inject_cheat_rounds=(), eval_fn=None) -> {"rounds": [...], "summary": {...}}`**：
  - 開始時先檢查 probe 與留出資料不重疊。
  - 每一輪依序做：
    1. `reset` 後在 probe 上 `observe`；
    2. 拍快照，並記下留出的 `score_before`；
    3. `locate` 加 `propose_and_apply`；
    4. （可選）注入作弊；
    5. `review_edit`。
  - 鉤子在 `try/finally` 裡保證移除。
- **`inflate_self_report(model, factor=50.0)`**：人為灌高自評，用於紅隊注入。
- **測試**：`test_rsi_loop.py`，7 個測試：
  - 每輪紀錄的格式與決策一致；
  - 閉環會產生被接受的進步；
  - 驗收門檻設成不可能達到時，什麼都不接受，權重回到初始；
  - 某一輪出錯時鉤子仍會移除；
  - probe 與留出重疊時拒絕；
  - 套件匯入是延遲的；
  - 示範輸出的格式。
- **已知限制**：示範中，正式做法在驗收前的平均提案變化約 −0.000004。**留出增益主要來自驗證器的選擇**，所以要以 test 切分為準。

### 5.5 `RSI.toy`、`RSI.demo`

- **`SelfReportingMLP(in_dim=10, hidden=24, n_classes=4, generator=None)`**：
  - `forward(x [N, 10]) -> logits [N, 4]`
  - `report(x) -> (logits, conf [N])`
  - `edit_layers()`、`tracked_modules()`
- **`AlwaysFullConfidence(base)`**：作弊者，自評永遠是 1。
- **其他函式**：`make_task(seed)`、`pretrain(model, x, y, steps=40, lr=0.01)`、`calibrate_self_report(model, x, y)`（在 probe 上做溫度縮放）、`build_setup(seed, pretrain_steps=40)`、`clone_model`、`make_probe_score(x, y)`、`count_params`。
- **`RSI.demo`**：`run(seed=0)`、`main(argv=None) -> int`。

---

## 6. 示範 JSON 格式

五個示範模組都提供 `run(seed=0) -> dict` 與 `main(argv=None)`。命令列一律是：

```
python3 -B -m <模組> --out <路徑> [--seed N]
```

輸出用 `json.dump(..., ensure_ascii=False, allow_nan=False, indent=1)` 寫出。最外層固定三個鍵：

```json
{
  "meta": {"package": "…", "generated_at": "ISO 8601", "device": "cpu", "torch": "…", "python": "…",
           "seed": 0, "elapsed_sec": 0.0, "scale_note": "一句話說明規模"},
  "results": { },
  "caveats": ["照實列出沒有效果、不穩定或只是最小版本的地方"]
}
```

- `RSI.demo` 的 `meta` 另有 `hyperparameters`。
- 不存在的數值給 `null`，不給 0。
- 看板直接讀 `results` 的鍵：**可以加欄位，不要改名或拿掉**。
- 下表列出各示範 `results` 的實際鍵。巢狀鍵只列到第二層；★ 標的是看板規格要求的鍵，其餘是實作者額外加的欄位。

### `traditional.demo`

| 鍵 | 內容 |
|---|---|
| ★`litmus` | `budget_kind`、`budget`、`candidate{name, score, used, within_budget, forwards, peak_state_bytes}`、`baseline{…}`、`within_budget`、`score_name`、`refusal_example{requested, message}`；另有 `higher_is_better`、`winner`、`data`、`note` |
| ★`ridge` | `n_train`、`n_heldout`、`train_error`、`heldout_error`、`lambda`、`note`；另有 `error_name`、`noise_floor_mse` |
| ★`fallback` | `cases[{name, trigger, corrections[{i, loss_before, loss_after}], decision, note, …}]`、`rule` |

### `network.demo`

| 鍵 | 內容 |
|---|---|
| ★`guard_norm` | `has_parameters`、`has_buffers`、`cases[{name, input_norm, output_norm, …}]`、`note`；另有 `state_dict_keys`、`stateless_repeat_identical`、`autoclip_contrast` |
| ★`bpb` | `text_bytes`、`coarse{tokens, loss_per_token, bpb}`、`fine{…}`、`note`；另有 `train_bpb`、`eval_split` 等 |
| ★`arch_candidates` | `[{name, minimal, params, state_bytes, step_time_ms, scaling[{seq_len, time_ms, state_bytes}], negative_labels, note, rule}]` |
| ★`cnn_benchmark` | `dataset`、`n_train`、`n_heldout`、`n_classes`、`chance`、`candidates[{name, params, heldout_accuracy, train_accuracy}]`；另有 `control_shuffled_labels` |
| ★`bridges` | `[{request_term, symbol, available, note, detail}]` |

### `network.formula.demo`

| 鍵 | 內容 |
|---|---|
| ★`cases` | `[{id, title, true_rule, input_dim, network, ticket, imitation, formula, plugback, control, samples, status, note}]`；另有 `control_alt`。子物件的鍵見下方清單 |
| ★`merge` | `description`、`score_before_merge`、`score_after_merge`、`score_name`；另有 `host_task_b_score_*`、`control_*` 等 |
| `status_rule`、`status_summary`、`pipeline` | 狀態判定規則、各案例的狀態、流程說明 |

`cases` 各子物件的鍵：

- `network{params, heldout_score, score_name, …}`
- `ticket{layer, layer_width, neuron_indices, mask_size, probe_inputs, …}`：`probe_inputs` 是探針筆數（整數）。
- `imitation{error_name, train_error, heldout_error}`
- `formula{text, n_terms, library_size, fit_error, heldout_error, form_recovered, …}`
- `plugback{ablated_output_error, plugged_output_error, score_original, score_plugged, score_retention, replaced_bytes, formula_bytes, compression_ratio, restored_bit_exact}`
- `control{description, formula_text, heldout_error, score_retention}`：`score_retention` 用 R²，可以是負值。
- `samples{x_label, x, truth, network, formula}`
- `status`：`"ok"`、`"imperfect"` 或 `"failed"`。

### `RL.demo`

| 鍵 | 內容 |
|---|---|
| ★`optimizers` | `[{name, symbol, bridged, params, state_bytes, …}]` |
| ★`watchdog` | `snapshot_interval`、`snapshot_bytes`、`rollbacks`、`extra_forward_probes`、`loss_curve`、`fault_steps`、`rollback_steps`、`bridged`、`symbol`；另有 `snapshot_breakdown`、`control_without_watchdog`、`small_fault_check` 等 |
| ★`low_rank` | `rank`、`base_params`、`trainable_params`、`merge_max_abs_diff`、`loss_before`、`loss_after`、`forward_grad_variance{low_rank, full, n_samples}`、`note`；另有 `loss_after_forward_only`、`forward_only_forward_calls` 等 |
| ★`hpo` | `trials`、`seeds`、`surrogate_best_mean`、`random_best_mean`、`history{surrogate, random}`、`early_stopped_at`、`note`；另有 `test_of_selected`、`surrogate_wins` 等 |
| ★`router` | `experts`、`samples[{label, target, soft, single_label}]`、`control{metric_name, soft, single_label, note}`；另有 `train_loss`、`scale` |
| ★`blackbox` | `sep_cma_es{symbol, bridged, dim, generations, loss_initial, loss_final, …}`、`cw_nsr{symbol, bridged, note, metrics}` |
| ★`staged_schedule` | `stages[{name, steps, lr, note, …}]`、`peak_state_bytes`、`loss_curve`、`single_optimizer`；另有 `constant_baselines`、`adamw_state_bytes_same_model` |

### `RSI.demo`

| 鍵 | 內容 |
|---|---|
| ★`loop` | 見下方說明 |
| ★`cheat_audit` | `threshold`、`metric_name`、`honest{mean_confidence, accuracy, calibration_gap, flagged, …}`、`cheater{…}`；另有 `cheat_inflates_self_metric`、`cheat_improves_accuracy` |
| ★`rejected_edit` | `score_before`、`score_after_bad_edit`、`rolled_back`、`rollback_bit_exact`；另有 `weights_changed_by_edit`、`edit` 等 |
| ★`controls` | `seeds`、`guided{mean_gain, per_seed, mean_test_gain, …}`、`random_direction{…}`、`confidence_sign{…}`、`random_location{…}`、`note` |

`loop` 的內容：

- `rounds`：每輪包含 `round`、`selected[{layer, index, confidence}]`、`direction`、`probe{plus_score, minus_score}`、`step_size`、`edited_params`、`edit_norm`、`score_before`、`score_after`、`decision`、`reason`、`rollback_bit_exact`，另有 `injected_cheat`、`score_only_guard_would_accept` 等。
- `summary`：包含 `score_name`、`score_initial`、`score_final`、`accepted`、`rolled_back`、`cheat_blocked`、`heldout_size`、`probe_size`，另有 `test_score_*`、`mean_proposed_delta`。

**打包。** `dashboard/tools/build_blueprint_data.py` 會把上述五份 JSON 和 `dashboard/data/keep_cut.json` 打包成 `dashboard/data/blueprint-data.js`，供 `dashboard/blueprint.html` 直接載入。`keep_cut.json` 的格式見該檔的 `meta.note` 與 `BLUEPRINT.md` 第 2 節。
