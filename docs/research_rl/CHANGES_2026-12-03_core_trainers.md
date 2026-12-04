# 2026-12-03 變更：實驗核心與訓練器

設定合法、不中斷的單裝置訓練，數值與修正前逐位相同。以下只改「安靜出錯」的情況。

## 新選項（`run.train(...)` 與 `trainer.train(...)` 的關鍵字，預設全為 `False`）

| 選項 | 作用 |
| --- | --- |
| `overwrite` | 目錄裡有別輪檢查點時仍開新訓練。舊檢查點移到 `trainer/superseded-<n>/`，不刪除 |
| `allow_incomplete_checkpoint` | 允許缺最佳化器、排程、RNG、框架狀態或元件。權重與 `trainer_state.json` 不可缺 |
| `allow_config_change` | 允許設定與檢查點不同。最佳化器與排程（含學習率）仍以檢查點為準 |
| `allow_legacy_checkpoint` | 允許沒有識別碼或設定雜湊的舊檢查點。若舊檢查點也缺元件（例如當時沒有登記 `expert_manager`），要同時給 `allow_incomplete_checkpoint` |

設定檔新選項 `optim.strict_rule_state`（布林，預設 `false`）：傳給 `HookedOptimizer`，檢查點的規則狀態對不上時報 `ValueError`，而不只是警告；需要 `hooked: true`，否則 `ConfigError`。續訓比對設定時，檢查點沒有的新設定鍵視為預設值。

## 新的明確錯誤

- `CheckpointError`（`ValueError` 子類別，`research_rl.core.checkpoint`）：目錄有別輪檢查點、檢查點不完整、設定已變、舊格式、找不到本輪檢查點、狀態檔損壞。
- `ConfigError`：`seed` 不是整數；布林欄位、`clip_in_wrapper`、`tags`、`extra`、`trainer.args` 型別錯；數值參數是字串（YAML 要寫 `1.0e-5`，不是 `1e-5`）；非 RL 演算法開 `skip_zero_advantage_steps`。
  常見數值參數在載入時檢查；其餘依 TRL 欄位型別在 `build_run` 時檢查，早於載入模型。
- `RuntimeError`：看得到多張 GPU 又不是分散式啟動（會變成 `nn.DataParallel`）。

## 檢查點與目錄

- `research_rl_state.json` 多了 `run_id`、`config_sha256`、`config`；`trainer/research_rl_run.json` 記錄目錄目前屬於哪一輪。
- `resume_from_checkpoint=True` 只接該輪的檢查點；給路徑則接指定的檢查點，並沿用它的 `run_id`。
- 比設定時忽略 `output_dir`、`tags`、`data.notes`。其他欄位（含 `max_steps`、`save_steps`）改了都要 `allow_config_change`。資料集與 `update_rules` 等 Python 物件不在設定裡，不會被比對。
- 最新的檢查點缺狀態檔（存檔途中被中斷）時會報錯並指出可用的上一個，不會自動退回。
- 傳給 RL 訓練器的 `expert_manager` 自動登記為元件 `expert_manager`。

## 紀錄

- 目錄有舊結果時，到訓練真正開始才改寫；被取代的檔案留一份 `*.prev`。損壞的 `record.json` 會警告並留成 `record.json.corrupt`。
- `status`：新增 `failed`（附 `error`）與 `no_steps`。行程被強制結束（SIGKILL）時仍會停在 `created`。
- 新欄位：`run_id`、`num_processes`、`saved_artifacts`（整輪沒存檔時 `nothing_saved` 為真並警告）、`resume_history`（來源檢查點、缺漏、設定差異、生效的最佳化器／排程來源與學習率）。
- 只有主行程寫檔。多行程時 `record["rollout"]` 帶 `scope: rank0_local`；元件檔也只存主行程的狀態，沒有跨行程彙總。

## 其他

- `trainer.args` 的 `seed`、`output_dir` 被覆寫時警告。
- DPO 的 `model=` 路徑覆寫：分詞器與 revision 跟著走；`record.json` 的 revision 在 SFT、DPO 都記為 `null`。
- 蒸餾介面卡接受 `TeacherEnsemble`，並記錄每個教師。
- 重新載入模組時，同限定名稱的登錄視為取代。
- `cuda_smoke_test.py`：非 `cuda:0` 或有多卡時，TRL 步在鎖定單卡的子行程執行，並以裝置 UUID 核對；核對不到就不算通過。

## 未驗證

- 真實 CUDA、多 GPU、真實 DDP（torchrun）都沒有跑過；多行程保護只用模擬測試，裝置數為注入值。
- TRL 1.18 的訓練器本身也會拒絕 `nn.DataParallel`，所以審查報告所說「安靜改用」在此版本不成立；框架的檢查提早在建構前擋下，並涵蓋沒有這項檢查的 TRL 類別。
- `save_on_each_node` 的多節點非共享磁碟：框架狀態只在全域主行程寫出。

## 逐項狀態

| 項 | 狀態 |
| --- | --- |
| 1 別輪檢查點、2 完整性、3 設定改動、4 舊格式 | 已修，四項都以真正的 `build_run` 重現審查情境 |
| 5 不清空舊紀錄、6 原子寫入、7 失敗狀態、8 零步、9 沒存檔警告 | 已修（7：SIGKILL 仍會停在 `created`） |
| 10 rank 保護 | 已修；rollout 計數只標明不彙總。只有模擬測試，未跑真實 DDP |
| 11 `nn.DataParallel` | 已修；注入裝置數測試，未在真實 GPU 驗證 |
| 12 煙霧測試裝置 | 已修；子行程與 UUID 邏輯以假物件測試，未在真實 GPU 驗證 |
| 13–19 | 已修 |

審查另列、但不在這 19 項內，沒有做：`deterministic` 設定開關、以名稱從設定檔選外掛、off-policy 數值測試、檢查點 `COMPLETE` 標記。

## 測試

- 新檔 `tests/research_rl/test_fix_core_trainers.py`：47 項（下列前後對照是最初的 40 項；後補 7 項為 `strict_rule_state`）。修正前的備份上 39 項失敗、1 項通過（「字串欄位仍可用」的對照）；修正後 40 項全過。
  失敗中有一部分是因為新介面尚不存在（例如沒有該關鍵字），不全是行為斷言。逐位重現的兩項在修正前只因缺 `resume_history` 失敗，參數雜湊本來就相同。
- 與 core／trainers 有關的 15 個既有檔案（不含兩行程測試）：修正前 427 通過、3 失敗；只疊上本次修改 427 通過、相同的 3 失敗。
- 實際目錄（含另外兩位的修改）全套：1234 通過，未跑兩行程測試；單獨跑時它與修正前一樣逾時。3 個捨入測試現在通過，是別的 worker 改了測試，不是本次修正。
- SFT、GRPO 最終參數雜湊與修正前相同；五個範例的 `final_metrics` 與 `steps` 和修正前完全相同，實際目錄的五個範例也都跑完。
- 環境沒有 ruff、mypy，未執行。

## 修改的檔案

`research_rl/core/`：`checkpoint.py`、`config.py`、`experiment.py`、`registry.py`。
`research_rl/trainers/`：`base.py`、`distillation_adapter.py`、`dpo_adapter.py`、`rl_common.py`。
`research_rl/utils/smoke.py`、`scripts/gpu/cuda_smoke_test.py`。
新增：`tests/research_rl/test_fix_core_trainers.py` 與本文件。

## 需要第三位 worker 配合

1. 範例加了 `--save-steps`，但同一目錄第二次執行會得到 `CheckpointError`（設計如此）。範例需要 `--resume`（`run.train(resume_from_checkpoint=True)`）與 `--overwrite`（`run.train(overwrite=True)`）。
2. `--save-model` 在 `train()` 之後才存，所以「沒有存下任何東西」的警告會先出現；存完後 `saved_artifacts` 會更正。
3. `examples/configs/*.yaml` 的「passed verbatim」已不精確：`seed`、`output_dir` 由框架決定。
4. `API.md`、`README.md`、`DEPLOY_GPU.md` 補上：四個 `train()` 選項、`CheckpointError`、新的 `record.json` 欄位與狀態、TRL 1.18 本身會拒絕 `nn.DataParallel`。
