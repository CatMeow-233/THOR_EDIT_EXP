# 2026-12-03 變更：最佳化、狀態、模型與專家路由

設定合法的單 GPU 路徑數值不變；以下只影響原本安靜出錯或算錯的情況。

## 行為變更、錯誤與選項

| 項目 | 現在的行為 |
| --- | --- |
| 梯度遮罩裝置 | `register_gradient_masks` 依梯度所在裝置快取遮罩，註冊後可以搬動模型。 |
| GradScaler | `HookedOptimizer._step_supports_amp_scaling = False`：由 GradScaler 先還原縮放；inf/NaN 步不呼叫 `step()`，所以 `nominal_steps`、`skipped_steps` 不增加，`on_skip` 也不會執行。以 fp16 儲存的梯度會由 torch 明確報錯。 |
| `MaskRule` 名稱 | 掛上時核對；建構包裝器時沒給過的名稱（`module.` 前綴、權重共用別名）或形狀不符會 `MaskError`。名稱已知但不在最佳化器裡的凍結參數仍合法。`add_param_group` 會沿用原名稱。`add_rule` 失敗時規則不會留在清單裡。 |
| 非有限梯度 | 被遮住的位置直接歸零（鉤子與 `MaskRule`）。負梯度歸零後由 `-0.0` 變成 `+0.0`，數值相等。 |
| 通道凍結檢查 | `setup_channel_training(enforcement="warn"｜"error"｜"off")`，預設每個 handle 警告一次；`error` 在任何參數移動前 `RuntimeError`。以 torch 全域 step 前鉤子實作；不經 `torch.optim.Optimizer.step` 的引擎（如 DeepSpeed）偵測不到。 |
| `set_trainable` | 所有被凍結參數的 `.grad` 設為 `None`（`create_expert`、`freeze_backbone`、`load_state_dict` 套用凍結時也一樣）。 |
| 規則狀態 | 鍵為「同名規則中的第幾個:名稱」，與別種規則的順序無關；存檔多了 `rules_format: 2`。同名規則請設唯一的 `UpdateRule.state_key`，沒設時依相對順序並警告一次。對不上的鍵預設警告，`HookedOptimizer(strict_rule_state=True)` 則在載入前 `ValueError`。舊格式可載入；新檔給舊程式讀時，不在第 0 位的規則狀態可能對不上。 |
| `P2PriorRule` | 步驟被任何規則否決時，係數、動量、步數、軌跡都不前進。`last_grad` 等診斷欄位不還原。 |
| 融合 FFN | 激活不是 SiLU 時 `ValueError`（`from_mlp`、`from_projections(act_fn=...)`、`to_unfused(template)`）。SiLU 以固定輸入逐位比對，因此也接受 `SiLUActivation`。沒有 `act_fn` 屬性、或 `from_projections` 沒給 `act_fn` 時無從判斷，視為呼叫者保證是 SiLU。 |
| 模型介面 | 遇到融合 FFN 時錯誤訊息會指引 `to_unfused`。`check_no_fused_ffn(model)` 可在存檔前檢查，`ExpertManager.export_merged` 會自動檢查。 |
| `best_of_depth` | 不選 NaN。某樣本全部是 NaN：預設 `ValueError`；`all_nan="first"` 取深度 1 並警告。 |
| torch 最佳化器鉤子 | 註冊在 `HookedOptimizer` 上的 step、state_dict、load_state_dict 前後鉤子會觸發；全域鉤子只由 inner 觸發一次。 |

## 融合 FFN 的存檔與載入

融合模型的鍵是 `gate_up_proj.*`，不是 HF 格式；gate/up 的 `requires_grad` 不同時鍵又會改變。直接
`save_pretrained` 再 `from_pretrained` 會讓 FFN 被重新初始化，**框架攔不到這個直接呼叫**。正確流程：

```python
for layer, original in zip(model.model.layers, original_mlps):  # 融合前保留的原模組
    layer.mlp = layer.mlp.to_unfused(original)
check_no_fused_ffn(model)          # research_rl.models.model_interface
model.save_pretrained(path)        # 載入：from_pretrained 之後再 FusedSwiGLUMLP.from_mlp
```

## 已知限制（只記錄，未實作）

- `CrestMarginExpertRouter` 的凍結主幹只靠 `requires_grad`，會就地修改呼叫者傳入的模組；之後若
  `requires_grad_(True)`，最佳化器會移動主幹。請用 `check_backbone_unchanged` 核對。
- 多行程時某行程的專家沒收到樣本就沒有梯度，DDP 可能報錯或停住（未實測）；需要
  `find_unused_parameters=True` 或自行補零貢獻項。
- 包裝器與規則假設每個行程有完整未分片的模型。FSDP／ZeRO 下 `clip_norm` 只看到本地分片，範數會錯；
  名稱與形狀核對、`pre_write` 也不適用（未實測）。
- `master_weights=True` 峰值約每參數 20 位元組：權重 2＋梯度 2＋master 4＋暫時 fp32 梯度 4＋Adam 8，
  不含 activations；每個被規則追蹤的參數每步另有一份快照（master 為 fp32，4 位元組）。此為算術估計，未在 GPU 量測。
- CUDA、fp16 autocast 與 Accelerate 的 GradScaler 路徑未驗證（只測過 CPU GradScaler 與 MPS 遮罩）。
