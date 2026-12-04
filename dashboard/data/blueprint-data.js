/* 由 dashboard/tools/build_blueprint_data.py 產生，請勿手動編輯 */
window.BLUEPRINT_DATA = {
 "schema": 1,
 "built_at": "2026-12-04T03:12:15-05:00",
 "sources": [
  {
   "key": "traditional",
   "module": "traditional.demo",
   "file": "dashboard/data/traditional.json",
   "present": true,
   "error": null,
   "sha256": "ad3b3a755f42f5e96a4a9b18087a1d9e4b43e3d37f883142334c1ea3c4cd574d",
   "generated_at": "2026-12-04T08:11:50.503300+00:00",
   "elapsed_sec": 0.295,
   "seed": 0,
   "device": "cpu",
   "torch": "2.13.0",
   "scale_note": "合成資料 128～256 筆、參數 9～321 個、單一種子；CPU 機制示範。",
   "caveats": 6
  },
  {
   "key": "network",
   "module": "network.demo",
   "file": "dashboard/data/network.json",
   "present": true,
   "error": null,
   "sha256": "32c828d9239396da85a3c7d0b540fcd26cceeaa684a94ce090d3cac9867398f5",
   "generated_at": "2026-12-04T08:11:52.548775+00:00",
   "elapsed_sec": 1.532,
   "seed": 0,
   "device": "cpu",
   "torch": "2.13.0",
   "scale_note": "network.utils 機制示範：單一種子、數百筆合成資料／數百位元組文字、數百到數萬參數，CPU。",
   "caveats": 7
  },
  {
   "key": "network_formula",
   "module": "network.formula.demo",
   "file": "dashboard/data/network_formula.json",
   "present": true,
   "error": null,
   "sha256": "ba2fcc83210809c826ff11ba877e36b6acf02b11a8ce504ed5dbcb8c252b3eb5",
   "generated_at": "2026-12-04T08:11:59+00:00",
   "elapsed_sec": 6.51,
   "seed": 0,
   "device": "cpu",
   "torch": "2.13.0",
   "scale_note": "4 個案例 × 1 個 TinyMLP(d→64→1，約 257～321 參數)，訓練 2048 筆、留出 1024 筆，單一種子 0；合併示範 2 個 TinyMLP(3→64→2)。",
   "caveats": 15
  },
  {
   "key": "RL",
   "module": "RL.demo",
   "file": "dashboard/data/RL.json",
   "present": true,
   "error": null,
   "sha256": "f0f762e57951589e44192576558f564f4b8d61cbb8deda637d0fdb4e5946679f",
   "generated_at": "2026-12-04T08:12:02.829347+00:00",
   "elapsed_sec": 2.4,
   "seed": 0,
   "device": "cpu",
   "torch": "2.13.0",
   "scale_note": "CPU 小規模機制示範：模型 128～6,792 個參數、每項 96～420 筆合成資料、超參數搜尋與 CW-NSR 各 3 個種子，其餘單一種子；不是研究結論。",
   "caveats": 14
  },
  {
   "key": "RSI",
   "module": "RSI.demo",
   "file": "dashboard/data/RSI.json",
   "present": true,
   "error": null,
   "sha256": "763c85efeca67fea3eda208d0ca11431684aca5d5404ac57ab8d90f268a59de8",
   "generated_at": "2026-12-04T08:12:04.088294+00:00",
   "elapsed_sec": 0.66,
   "seed": 0,
   "device": "cpu",
   "torch": "2.13.0",
   "scale_note": "965 參數 MLP、合成 4 類資料（heldout 400 筆、probe 300 筆）、閉環 12 輪、對照 5 種子；CPU 機制示範",
   "caveats": 15
  }
 ],
 "datasets": {
  "traditional": {
   "meta": {
    "package": "traditional",
    "generated_at": "2026-12-04T08:11:50.503300+00:00",
    "device": "cpu",
    "torch": "2.13.0",
    "python": "3.13.2",
    "seed": 0,
    "elapsed_sec": 0.295,
    "scale_note": "合成資料 128～256 筆、參數 9～321 個、單一種子；CPU 機制示範。"
   },
   "results": {
    "litmus": {
     "budget_kind": "forward_passes",
     "budget": 60,
     "candidate": {
      "name": "mlp_8-32-1_adam",
      "score": 0.845434308052063,
      "used": 60.0,
      "within_budget": true,
      "forwards": 60,
      "peak_state_bytes": 3868
     },
     "baseline": {
      "name": "ridge_closed_form",
      "score": 1.071629524230957,
      "used": 1.0,
      "within_budget": true,
      "forwards": 1,
      "peak_state_bytes": 36
     },
     "within_budget": true,
     "score_name": "heldout_mse",
     "higher_is_better": false,
     "winner": "mlp_8-32-1_adam",
     "refusal_example": {
      "requested": {
       "candidate": {
        "kind": "forward_passes",
        "amount": 60
       },
       "baseline": {
        "kind": "forward_passes",
        "amount": 40
       }
      },
      "message": "拒絕比較：forward_passes 預算不相等，候選 60、基線 40，候選多出 +20（1.5 倍）。請改成相同預算再比。"
     },
     "data": {
      "n_train": 256,
      "n_heldout": 256,
      "target": "sin(2x0)+0.5x1^2+0.3x2+0.1·noise"
     },
     "note": "前向預算 60 次（小批次 64 筆）；嶺回歸只需 1 次前向就解完，未用完的預算不會轉給對方。分數是留出資料上的 MSE。評分在預算外執行、不計入預算；任一方超出預算時不判勝負（winner=None）。"
    },
    "ridge": {
     "n_train": 200,
     "n_heldout": 200,
     "train_error": 0.03245452046394348,
     "heldout_error": 0.04417133331298828,
     "lambda": 0.01,
     "error_name": "mse",
     "noise_floor_mse": 0.04000000000000001,
     "note": "線性真值 + 截距 + 高斯雜訊（σ=0.2，不可約誤差約 0.040）；閉式解 torch.linalg.solve，截距不受懲罰；留出資料只用來評分。"
    },
    "fallback": {
     "cases": [
      {
       "name": "spike_after_weight_corruption",
       "trigger": "spike",
       "corrections": [
        {
         "i": 1,
         "loss_before": 54.789161682128906,
         "loss_after": 35.85218811035156
        },
        {
         "i": 2,
         "loss_before": 35.85218811035156,
         "loss_after": 23.88906478881836
        },
        {
         "i": 3,
         "loss_before": 23.88906478881836,
         "loss_after": 16.190502166748047
        },
        {
         "i": 4,
         "loss_before": 16.190502166748047,
         "loss_after": 11.143983840942383
        },
        {
         "i": 5,
         "loss_before": 11.143983840942383,
         "loss_after": 7.776393890380859
        }
       ],
       "decision": "recovered",
       "reference_loss": 54.789161682128906,
       "reference_nonfinite": null,
       "final_loss": 7.776393890380859,
       "restored_last_good_state": false,
       "rolled_back_after_early_stop": false,
       "pre_anomaly_loss": 0.0027259918861091137,
       "note": "128 筆線性資料、9 個參數；權重加上 σ=3 雜訊造成暴增，5 次 SGD(lr=0.1) 修正。"
      },
      {
       "name": "plateau_on_pure_noise",
       "trigger": "plateau",
       "corrections": [
        {
         "i": 1,
         "loss_before": 0.7797178626060486,
         "loss_after": 0.7797178626060486
        },
        {
         "i": 2,
         "loss_before": 0.7797178626060486,
         "loss_after": 0.7797178626060486
        },
        {
         "i": 3,
         "loss_before": 0.7797178626060486,
         "loss_after": 0.7797178626060486
        },
        {
         "i": 4,
         "loss_before": 0.7797178626060486,
         "loss_after": 0.7797178626060486
        },
        {
         "i": 5,
         "loss_before": 0.7797178626060486,
         "loss_after": 0.7797178626060486
        }
       ],
       "decision": "early_stop",
       "reference_loss": 0.7797178626060486,
       "reference_nonfinite": null,
       "final_loss": 0.7797178626060486,
       "restored_last_good_state": false,
       "rolled_back_after_early_stop": true,
       "note": "目標與輸入無關，模型已在最小平方最佳解；任何梯度修正都無法明顯改善，這是真的修不好。"
      },
      {
       "name": "nan_weights_without_snapshot",
       "trigger": "nonfinite",
       "corrections": [
        {
         "i": 1,
         "loss_before": null,
         "loss_after": null,
         "nonfinite": "nan",
         "skipped": "loss 非有限，無法計算有意義的梯度"
        }
       ],
       "decision": "early_stop",
       "reference_loss": null,
       "reference_nonfinite": "nan",
       "final_loss": null,
       "restored_last_good_state": false,
       "rolled_back_after_early_stop": true,
       "note": "NaN 權重的梯度也是 NaN，標準梯度修正無從下手，誠實早停。"
      },
      {
       "name": "nan_weights_with_snapshot",
       "trigger": "nonfinite",
       "corrections": [
        {
         "i": 1,
         "loss_before": 0.31452399492263794,
         "loss_after": 0.23176142573356628
        },
        {
         "i": 2,
         "loss_before": 0.23176142573356628,
         "loss_after": 0.17171910405158997
        },
        {
         "i": 3,
         "loss_before": 0.17171910405158997,
         "loss_after": 0.12782615423202515
        },
        {
         "i": 4,
         "loss_before": 0.12782615423202515,
         "loss_after": 0.095545694231987
        },
        {
         "i": 5,
         "loss_before": 0.095545694231987,
         "loss_after": 0.07169359922409058
        }
       ],
       "decision": "recovered",
       "reference_loss": null,
       "reference_nonfinite": "nan",
       "final_loss": 0.07169359922409058,
       "restored_last_good_state": true,
       "rolled_back_after_early_stop": false,
       "note": "先還原最後一份有限值快照再做 5 次 SGD；『恢復』是相對 NaN 的觸發點而言。"
      }
     ],
     "rule": {
      "check_nonfinite": true,
      "spike_factor": 3.0,
      "spike_window": 5,
      "plateau_patience": 10,
      "plateau_min_rel_improvement": 0.001
     }
    }
   },
   "caveats": [
    "全部是合成小資料（128～256 筆）、單一種子的機制示範，不是研究結論。",
    "照妖鏡只示範了前向次數預算；牆鐘與狀態位元組預算由單元測試覆蓋（假時鐘），示範沒有另外比。",
    "前向次數把一次小批次前向與一次閉式解『看完全部資料』都算成 1 次，兩者的實際運算量並不相同。",
    "前向次數只計入經過 BudgetMeter.forward 的呼叫；繞過 meter 的前向不會被計入（介面約定，不是沙箱）。",
    "異常修正只用普通 SGD；『恢復』的判準是比觸發當下改善 5% 以上，不代表回到異常前的水準。",
    "案例 spike_after_weight_corruption：5 次修正後 loss 為 7.78，仍遠高於異常前的 0.00273，只是比觸發點明顯下降。"
   ]
  },
  "network": {
   "meta": {
    "package": "network",
    "generated_at": "2026-12-04T08:11:52.548775+00:00",
    "device": "cpu",
    "torch": "2.13.0",
    "python": "3.13.2",
    "seed": 0,
    "elapsed_sec": 1.532,
    "scale_note": "network.utils 機制示範：單一種子、數百筆合成資料／數百位元組文字、數百到數萬參數，CPU。"
   },
   "results": {
    "guard_norm": {
     "has_parameters": false,
     "has_buffers": false,
     "state_dict_keys": 0,
     "cases": [
      {
       "name": "normal_batch",
       "input_norm": 11.768735885620117,
       "output_norm": 11.768735885620117,
       "rows_scaled": 0,
       "nonfinite_replaced": 0,
       "note": "正常輸入：相對門檻不觸發，輸出與輸入相同。"
      },
      {
       "name": "one_row_x100",
       "input_norm": 265.26470947265625,
       "output_norm": 16.410245895385742,
       "rows_scaled": 1,
       "nonfinite_replaced": 0,
       "note": "單列放大 100 倍：只有該列被縮到『中位數列範數 × 4』。"
      },
      {
       "name": "nan_and_inf",
       "input_norm": null,
       "output_norm": 16.258394241333008,
       "rows_scaled": 1,
       "nonfinite_replaced": 2,
       "note": "含 NaN 與 +Inf：NaN→0、+Inf→max_abs，再被列範數規則縮小。輸入範數非有限，記為 null。"
      },
      {
       "name": "all_rows_x100",
       "input_norm": 1176.87353515625,
       "output_norm": 1176.87353515625,
       "rows_scaled": 0,
       "nonfinite_replaced": 0,
       "note": "整批一起放大 100 倍：相對規則不會觸發（這是無歷史的代價）。"
      },
      {
       "name": "all_rows_x100_with_abs_cap",
       "input_norm": 1176.87353515625,
       "output_norm": 80.0,
       "rows_scaled": 16,
       "nonfinite_replaced": 0,
       "note": "同上，但設定列範數絕對上限 20：由絕對規則擋下。"
      }
     ],
     "stateless_repeat_identical": true,
     "autoclip_contrast": [
      {
       "history": "recorded_history",
       "history_len": 5,
       "clip_threshold": 0.007777177960992517,
       "clip_factor": 1.0
      },
      {
       "history": "history_x0.01",
       "history_len": 5,
       "clip_threshold": 0.004569422925469751,
       "clip_factor": 0.6041253475033509
      }
     ],
     "note": "StatelessGuardNorm 只用當下張量的列範數百分位數（空間軸）與絕對上限；AutoClip（research_rl.wild_path_lab.tri_hybrid_opt）用過去 clip_window 步的更新範數百分位數（時間軸），同一個梯度在不同歷史下被裁成不同大小。"
    },
    "bpb": {
     "text_bytes": 69,
     "text_chars": 43,
     "coarse": {
      "tokens": 7,
      "loss_per_token": 8.70188149410699,
      "bpb": 1.2736105644298723
     },
     "fine": {
      "tokens": 69,
      "loss_per_token": 0.8827995718659266,
      "bpb": 1.2736105644298723
     },
     "dynamic_chunks_on_heldout": 4,
     "train_bpb": 0.16123957824002128,
     "train_bytes": 316,
     "train_steps": 150,
     "params": 41376,
     "eval_split": "heldout",
     "note": "同一個位元組模型、同一組逐位元組 NLL，只改切法：細切讓每詞元 loss 變小，但總 NLL 不變，BPB（分母為原始 UTF-8 位元組數）完全相同。留出文字 43 個字元、69 個位元組；模型只在 316 位元組的訓練文字上訓練。"
    },
    "arch_candidates": [
     {
      "name": "attention",
      "minimal": false,
      "params": 1088,
      "state_bytes": 16384,
      "step_time_ms": 0.013745445301083237,
      "scaling": [
       {
        "seq_len": 16,
        "time_ms": 0.2647080000315327,
        "state_bytes": 2048
       },
       {
        "seq_len": 32,
        "time_ms": 0.4288339987397194,
        "state_bytes": 4096
       },
       {
        "seq_len": 64,
        "time_ms": 0.8729159999347758,
        "state_bytes": 8192
       },
       {
        "seq_len": 128,
        "time_ms": 1.7594169985386543,
        "state_bytes": 16384
       }
      ],
      "note": "單頭因果自注意力；串流狀態為 KV 快取，O(T) 狀態、每步 O(T) 計算。",
      "negative_labels": [
       "state_too_large",
       "state_grows_with_length"
      ],
      "rule": {
       "max_state_bytes": 4096,
       "max_state_growth_exponent": 0.5,
       "max_step_time_ms": null,
       "max_time_growth_exponent": 1.5
      }
     },
     {
      "name": "ssm_minimal",
      "minimal": true,
      "params": 944,
      "state_bytes": 512,
      "step_time_ms": 0.015537109376850822,
      "scaling": [
       {
        "seq_len": 16,
        "time_ms": 0.2845409999281401,
        "state_bytes": 512
       },
       {
        "seq_len": 32,
        "time_ms": 0.5029170006309869,
        "state_bytes": 512
       },
       {
        "seq_len": 64,
        "time_ms": 1.0178749998885905,
        "state_bytes": 512
       },
       {
        "seq_len": 128,
        "time_ms": 1.9887500002369052,
        "state_bytes": 512
       }
      ],
      "note": "類 Mamba 最小版：對角選擇式 SSM 的逐步遞迴，無平行掃描、無卷積前置、無門控分支；狀態固定 D×N。",
      "negative_labels": [],
      "rule": {
       "max_state_bytes": 4096,
       "max_state_growth_exponent": 0.5,
       "max_step_time_ms": null,
       "max_time_growth_exponent": 1.5
      }
     },
     {
      "name": "liquid_minimal",
      "minimal": true,
      "params": 832,
      "state_bytes": 64,
      "step_time_ms": 0.017273757819680213,
      "scaling": [
       {
        "seq_len": 16,
        "time_ms": 0.30158400113577954,
        "state_bytes": 64
       },
       {
        "seq_len": 32,
        "time_ms": 0.5527499997697305,
        "state_bytes": 64
       },
       {
        "seq_len": 64,
        "time_ms": 1.0964169996441342,
        "state_bytes": 64
       },
       {
        "seq_len": 128,
        "time_ms": 2.2110410009190673,
        "state_bytes": 64
       }
      ],
      "note": "類 LTC 液態網路最小版：dh/dt = −h/τ + f(x,h)(A−h)，固定步長 Euler 展開 2 次；狀態固定 H。",
      "negative_labels": [],
      "rule": {
       "max_state_bytes": 4096,
       "max_state_growth_exponent": 0.5,
       "max_step_time_ms": null,
       "max_time_growth_exponent": 1.5
      }
     },
     {
      "name": "conv",
      "minimal": false,
      "params": 352,
      "state_bytes": 192,
      "step_time_ms": 0.007226242189517507,
      "scaling": [
       {
        "seq_len": 16,
        "time_ms": 0.13220800065028016,
        "state_bytes": 192
       },
       {
        "seq_len": 32,
        "time_ms": 0.2314160010428168,
        "state_bytes": 192
       },
       {
        "seq_len": 64,
        "time_ms": 0.4614160006894963,
        "state_bytes": 192
       },
       {
        "seq_len": 128,
        "time_ms": 0.9249590002582408,
        "state_bytes": 192
       }
      ],
      "note": "深度可分離因果卷積 + 逐點線性；感受野固定 k，狀態固定 D×(k−1)。",
      "negative_labels": [],
      "rule": {
       "max_state_bytes": 4096,
       "max_state_growth_exponent": 0.5,
       "max_step_time_ms": null,
       "max_time_growth_exponent": 1.5
      }
     }
    ],
    "cnn_benchmark": {
     "dataset": "synthetic_lines_12x12（程式產生：水平／垂直／主對角／反對角線 + 高斯雜訊 σ=0.35）",
     "n_train": 256,
     "n_heldout": 256,
     "n_classes": 4,
     "chance": 0.25,
     "epochs": 15,
     "shuffled_train_labels": false,
     "candidates": [
      {
       "name": "small_cnn",
       "params": 700,
       "heldout_accuracy": 0.6953125,
       "train_accuracy": 0.73828125
      },
      {
       "name": "mlp_flatten",
       "params": 2388,
       "heldout_accuracy": 0.484375,
       "train_accuracy": 0.98828125
      },
      {
       "name": "row_seq_ssm_minimal",
       "params": 1220,
       "heldout_accuracy": 0.5078125,
       "train_accuracy": 0.734375
      },
      {
       "name": "row_seq_attention",
       "params": 1364,
       "heldout_accuracy": 0.5078125,
       "train_accuracy": 0.6328125
      }
     ],
     "control_shuffled_labels": [
      {
       "name": "small_cnn",
       "params": 700,
       "heldout_accuracy": 0.30078125,
       "train_accuracy": 0.2890625
      }
     ]
    },
    "bridges": [
     {
      "request_term": "EfficientFFN",
      "symbol": "research_rl.models.efficient_ffn.FusedSwiGLUMLP",
      "available": true,
      "note": "SwiGLU 三投影融合為一次 gate/up 線性運算；與未融合參考輸出比對。",
      "detail": {
       "output_shape": [
        3,
        5,
        8
       ],
       "max_abs_diff_vs_unfused": 0.0,
       "params": 384
      }
     },
     {
      "request_term": "CREST-Margin",
      "symbol": "research_rl.models.efficient_ffn.CrestMarginExpertRouter",
      "available": true,
      "note": "多原型餘弦路由；差距不足 margin 時退回凍結 base（無 Oracle）。",
      "detail": {
       "output_shape": [
        6,
        8
       ],
       "slots": [
        0,
        1,
        -1,
        -1,
        0,
        -1
       ],
       "fallback_rows_match_base": true
      }
     },
     {
      "request_term": "SPARC 讀出頭",
      "symbol": "research_rl.tlc_rote_sparc.sparc_partition.PartitionedReadout",
      "available": true,
      "note": "每個類別區塊獨立的線性頭與仿射校準（這裡的校準資料是隨機小張量，只驗證可執行）。",
      "detail": {
       "output_shape": [
        16,
        4
       ],
       "calibration_rows": 16,
       "active_heads": 2
      }
     },
     {
      "request_term": "AutoClip（對照）",
      "symbol": "research_rl.wild_path_lab.tri_hybrid_opt.make_optimizer('adafactor_autoclip')",
      "available": true,
      "note": "原版 Adafactor+AutoClip；保留更新範數歷史，作為 StatelessGuardNorm 的對照。",
      "detail": {
       "history_len": 5
      }
     }
    ]
   },
   "caveats": [
    "全部是單一種子、數百筆資料、數百到數萬參數的 CPU 機制示範，不是研究結論。",
    "DynamicHNetChunker 是最小版本：沒有 H-Net 的壓縮比輔助損失與平滑去分塊，邊界門檻固定。",
    "BPB 粗細切對照用的是同一個位元組模型的同一組 NLL，BPB 相同是連鎖律的必然結果；它示範的是『分母必須是原始位元組數』，不是兩種分詞器實際訓練後的比較。",
    "狀態空間與液態候選都是最小版本（標記 minimal=true），不代表 Mamba／LNN 的完整實作或效能。",
    "耗時是共用 CPU 上的單次牆鐘量測，小長度下以 Python 迴圈開銷為主，時間增長指數只供參考。",
    "SPARC 讀出頭的橋接只用隨機小張量驗證可執行，沒有示範校準效果。",
    "注意力候選在測到的長度（≤128）內沒有量到超線性時間增長；理論上每步 O(T)，但小長度下被固定開銷蓋過。"
   ]
  },
  "network_formula": {
   "meta": {
    "package": "network.formula",
    "generated_at": "2026-12-04T08:11:59+00:00",
    "device": "cpu",
    "torch": "2.13.0",
    "python": "3.13.2",
    "seed": 0,
    "elapsed_sec": 6.51,
    "scale_note": "4 個案例 × 1 個 TinyMLP(d→64→1，約 257～321 參數)，訓練 2048 筆、留出 1024 筆，單一種子 0；合併示範 2 個 TinyMLP(3→64→2)。"
   },
   "results": {
    "cases": [
     {
      "id": "arithmetic",
      "title": "算術子電路：線性組合加乘積",
      "true_rule": "y = 2·x1 − 3·x2 + x1·x2（x3 為干擾輸入）",
      "input_dim": 3,
      "network": {
       "params": 321,
       "heldout_score": 0.999983,
       "score_name": "R²（相對真實規律，留出資料）",
       "hidden_width": 64,
       "l1_activation_penalty": 0.01,
       "n_train": 2048,
       "n_heldout": 1024
      },
      "ticket": {
       "layer": "act（fc1 之後的 ReLU 輸出）",
       "layer_width": 64,
       "neuron_indices": [
        0,
        1,
        2,
        6,
        7,
        9,
        10,
        11,
        13,
        15,
        16,
        17,
        18,
        20,
        21,
        22,
        23,
        27,
        28,
        30,
        31,
        33,
        34,
        35,
        37,
        38,
        39,
        40,
        41,
        42,
        43,
        44,
        46,
        47,
        48,
        50,
        52,
        57,
        59,
        61,
        63
       ],
       "mask_size": 41,
       "probe_inputs": 256,
       "selection_rule": "依平均絕對激活排序，取「只保留這些神經元時輸出 NMSE ≤ ε」的最小集合",
       "sufficiency_epsilon": 0.001,
       "sufficiency_error": 0.000582,
       "activation_mass_covered": 0.98468,
       "random_same_size_ablation_output_error": 0.000471,
       "random_ablation_count": 23,
       "random_ablation_note": "對照：切掉同數量（非彩票不足時取全部非彩票）的隨機非彩票神經元。由於彩票是依「只保留彩票時輸出 NMSE ≤ ε」選的，這個對照幾乎必然很小，屬於近乎由構造決定的檢查。"
      },
      "imitation": {
       "error_name": "NMSE（相對子路徑輸出變異數）",
       "train_error": 6.2e-05,
       "heldout_error": 6.3e-05,
       "imitator_params": 41
      },
      "formula": {
       "text": "y = −3.027·x2 + 1.967·x1 + 1.008·x1·x2 + 0.034·x2·exp(−2·x1) + 0.009",
       "n_terms": 4,
       "library_size": 84,
       "fit_error": 0.000167,
       "heldout_error": 0.000151,
       "error_name": "NMSE（相對子路徑輸出變異數）",
       "terms": [
        "x1",
        "x2",
        "x1·x2",
        "x2·exp(−2·x1)"
       ],
       "truth_heldout_error": 0.000386,
       "truth_error_name": "公式（扣除常數偏移後）相對真實規律的 NMSE，留出資料；分類案例為 null",
       "major_terms": [
        "x1",
        "x1·x2",
        "x2"
       ],
       "expected_terms": [
        "x1",
        "x1·x2",
        "x2"
       ],
       "expressible_in_library": true,
       "form_recovered": true,
       "coef_rel_errors": {
        "x1": 0.0165,
        "x2": 0.0091,
        "x1·x2": 0.0078
       }
      },
      "plugback": {
       "ablated_output_error": 0.975894,
       "plugged_output_error": 0.000147,
       "score_original": 0.999983,
       "score_ablated": 0.024098,
       "score_plugged": 0.999869,
       "score_retention": 0.999886,
       "replaced_params": 205,
       "replaced_bytes": 820,
       "formula_bytes": 33,
       "compression_ratio": 24.848,
       "restored_bit_exact": true,
       "error_name": "NMSE（相對原網路輸出變異數，留出資料）"
      },
      "control": {
       "kind": "shuffled",
       "description": "錯誤公式：保留選中的同一組項，但係數循環錯位（單項時變號）",
       "formula_text": "y = −3.027·x1 + 1.967·x2·exp(−2·x1) + 1.008·x2 + 0.034·x1·x2 + 0.009",
       "heldout_error": 7.154884,
       "score_retention": -5.976657,
       "plugged_output_error": 6.975935
      },
      "control_alt": {
       "kind": "linear_only",
       "description": "錯誤公式：只用線性項的基函數庫重新做同樣的稀疏擬合",
       "formula_text": "y = −2.982·x2 + 1.982·x1 + 0.012",
       "heldout_error": 0.022509,
       "score_retention": 0.978078,
       "plugged_output_error": 0.021946
      },
      "samples": {
       "x_label": "x1（其餘輸入固定為 x2=0.5, x3=0）",
       "x": [
        -1.0,
        -0.98,
        -0.96,
        -0.94,
        -0.92,
        -0.9,
        -0.88,
        -0.86,
        -0.84,
        -0.82,
        -0.8,
        -0.78,
        -0.76,
        -0.74,
        -0.72,
        -0.7,
        -0.68,
        -0.66,
        -0.64,
        -0.62,
        -0.6,
        -0.58,
        -0.56,
        -0.54,
        -0.52,
        -0.5,
        -0.48,
        -0.46,
        -0.44,
        -0.42,
        -0.4,
        -0.38,
        -0.36,
        -0.34,
        -0.32,
        -0.3,
        -0.28,
        -0.26,
        -0.24,
        -0.22,
        -0.2,
        -0.18,
        -0.16,
        -0.14,
        -0.12,
        -0.1,
        -0.08,
        -0.06,
        -0.04,
        -0.02,
        0.0,
        0.02,
        0.04,
        0.06,
        0.08,
        0.1,
        0.12,
        0.14,
        0.16,
        0.18,
        0.2,
        0.22,
        0.24,
        0.26,
        0.28,
        0.3,
        0.32,
        0.34,
        0.36,
        0.38,
        0.4,
        0.42,
        0.44,
        0.46,
        0.48,
        0.5,
        0.52,
        0.54,
        0.56,
        0.58,
        0.6,
        0.62,
        0.64,
        0.66,
        0.68,
        0.7,
        0.72,
        0.74,
        0.76,
        0.78,
        0.8,
        0.82,
        0.84,
        0.86,
        0.88,
        0.9,
        0.92,
        0.94,
        0.96,
        0.98,
        1.0
       ],
       "truth": [
        -4.0,
        -3.95,
        -3.9,
        -3.85,
        -3.8,
        -3.75,
        -3.7,
        -3.65,
        -3.6,
        -3.55,
        -3.5,
        -3.45,
        -3.4,
        -3.35,
        -3.3,
        -3.25,
        -3.2,
        -3.15,
        -3.1,
        -3.05,
        -3.0,
        -2.95,
        -2.9,
        -2.85,
        -2.8,
        -2.75,
        -2.7,
        -2.65,
        -2.6,
        -2.55,
        -2.5,
        -2.45,
        -2.4,
        -2.35,
        -2.3,
        -2.25,
        -2.2,
        -2.15,
        -2.1,
        -2.05,
        -2.0,
        -1.95,
        -1.9,
        -1.85,
        -1.8,
        -1.75,
        -1.7,
        -1.65,
        -1.6,
        -1.55,
        -1.5,
        -1.45,
        -1.4,
        -1.35,
        -1.3,
        -1.25,
        -1.2,
        -1.15,
        -1.1,
        -1.05,
        -1.0,
        -0.95,
        -0.9,
        -0.85,
        -0.8,
        -0.75,
        -0.7,
        -0.65,
        -0.6,
        -0.55,
        -0.5,
        -0.45,
        -0.4,
        -0.35,
        -0.3,
        -0.25,
        -0.2,
        -0.15,
        -0.1,
        -0.05,
        0.0,
        0.05,
        0.1,
        0.15,
        0.2,
        0.25,
        0.3,
        0.35,
        0.4,
        0.45,
        0.5,
        0.55,
        0.6,
        0.65,
        0.7,
        0.75,
        0.8,
        0.85,
        0.9,
        0.95,
        1.0
       ],
       "network": [
        -4.00827,
        -3.95645,
        -3.90463,
        -3.85295,
        -3.80147,
        -3.74998,
        -3.69849,
        -3.64701,
        -3.59552,
        -3.54403,
        -3.49254,
        -3.44106,
        -3.38957,
        -3.33808,
        -3.28659,
        -3.23594,
        -3.18911,
        -3.14228,
        -3.09489,
        -3.04632,
        -2.99775,
        -2.94918,
        -2.90061,
        -2.85205,
        -2.80348,
        -2.75491,
        -2.70634,
        -2.65778,
        -2.608,
        -2.55589,
        -2.50448,
        -2.45113,
        -2.39816,
        -2.34575,
        -2.29334,
        -2.24092,
        -2.18851,
        -2.13616,
        -2.08225,
        -2.03175,
        -1.98141,
        -1.93107,
        -1.88212,
        -1.83565,
        -1.78863,
        -1.73966,
        -1.6907,
        -1.64173,
        -1.59277,
        -1.5438,
        -1.49484,
        -1.44631,
        -1.39804,
        -1.34976,
        -1.30149,
        -1.25339,
        -1.20684,
        -1.15797,
        -1.1091,
        -1.06045,
        -1.01212,
        -0.95958,
        -0.90705,
        -0.85451,
        -0.80197,
        -0.74943,
        -0.69689,
        -0.64435,
        -0.59182,
        -0.53928,
        -0.4896,
        -0.43968,
        -0.38984,
        -0.33999,
        -0.29015,
        -0.24166,
        -0.19331,
        -0.14496,
        -0.09661,
        -0.04826,
        9e-05,
        0.04844,
        0.09679,
        0.14514,
        0.19349,
        0.24184,
        0.29019,
        0.33818,
        0.38913,
        0.44013,
        0.49113,
        0.54213,
        0.59152,
        0.6436,
        0.69568,
        0.74775,
        0.79751,
        0.84611,
        0.89508,
        0.94547,
        0.99402
       ],
       "formula": [
        -3.98183,
        -3.93047,
        -3.87891,
        -3.8273,
        -3.77571,
        -3.72394,
        -3.67201,
        -3.61992,
        -3.56767,
        -3.51528,
        -3.46274,
        -3.41007,
        -3.35727,
        -3.30434,
        -3.25129,
        -3.19896,
        -3.15034,
        -3.10161,
        -3.05278,
        -3.00385,
        -2.95483,
        -2.90572,
        -2.85651,
        -2.80723,
        -2.75786,
        -2.70842,
        -2.6589,
        -2.6093,
        -2.55964,
        -2.50992,
        -2.46113,
        -2.41227,
        -2.36374,
        -2.3157,
        -2.26761,
        -2.21947,
        -2.17128,
        -2.12304,
        -2.07476,
        -2.02643,
        -1.97806,
        -1.92965,
        -1.88119,
        -1.8327,
        -1.78418,
        -1.73562,
        -1.68702,
        -1.63839,
        -1.58974,
        -1.54105,
        -1.49233,
        -1.44359,
        -1.39482,
        -1.34602,
        -1.2972,
        -1.24836,
        -1.19949,
        -1.15061,
        -1.1017,
        -1.05277,
        -1.00382,
        -0.95486,
        -0.90587,
        -0.85687,
        -0.80786,
        -0.75882,
        -0.70978,
        -0.66071,
        -0.61164,
        -0.56255,
        -0.51345,
        -0.46433,
        -0.41521,
        -0.36607,
        -0.31692,
        -0.26776,
        -0.21859,
        -0.16941,
        -0.12022,
        -0.07103,
        -0.02182,
        0.02739,
        0.07662,
        0.12585,
        0.17508,
        0.22433,
        0.27358,
        0.32283,
        0.3721,
        0.42137,
        0.47064,
        0.51992,
        0.57027,
        0.62336,
        0.67646,
        0.72957,
        0.78267,
        0.83579,
        0.88926,
        0.94417,
        0.99908
       ]
      },
      "status": "ok",
      "note": "ok：公式留出 NMSE ≤ 0.05 且回插輸出 NMSE ≤ 0.05 且得分保留率 ≥ 0.95，而且（若案例宣告了真實公式形式）主要項集合與真實形式一致、係數相對誤差 ≤ 20%；failed：得分保留率 < 0.80 或公式留出 NMSE > 0.30；其餘為 imperfect。 本案：公式留出 NMSE=0.0002、回插輸出 NMSE=0.0001、保留率=0.9999。samples.formula 是「切除子路徑＋接上公式」後整個網路的輸出（與 network 同尺度）。 主要項 ['x1', 'x1·x2', 'x2'] 與真實形式一致，係數相對誤差 {'x1': 0.0165, 'x2': 0.0091, 'x1·x2': 0.0078}。"
     },
     {
      "id": "logic_xor",
      "title": "邏輯閘子電路：XOR",
      "true_rule": "y = XOR(x1>0, x2>0)（x1,x2 = ±1 位元 + N(0,0.25²) 雜訊，x3 為干擾）",
      "input_dim": 3,
      "network": {
       "params": 321,
       "heldout_score": 1.0,
       "score_name": "準確率（留出資料，隨機猜 = 0.5）",
       "hidden_width": 64,
       "l1_activation_penalty": 0.01,
       "n_train": 2048,
       "n_heldout": 1024
      },
      "ticket": {
       "layer": "act（fc1 之後的 ReLU 輸出）",
       "layer_width": 64,
       "neuron_indices": [
        0,
        5,
        7,
        8,
        14,
        28,
        29,
        35,
        39,
        52,
        56,
        62
       ],
       "mask_size": 12,
       "probe_inputs": 256,
       "selection_rule": "依平均絕對激活排序，取「只保留這些神經元時輸出 NMSE ≤ ε」的最小集合",
       "sufficiency_epsilon": 0.001,
       "sufficiency_error": 0.000678,
       "activation_mass_covered": 0.959282,
       "random_same_size_ablation_output_error": 1e-06,
       "random_ablation_count": 12,
       "random_ablation_note": "對照：切掉同數量（非彩票不足時取全部非彩票）的隨機非彩票神經元。由於彩票是依「只保留彩票時輸出 NMSE ≤ ε」選的，這個對照幾乎必然很小，屬於近乎由構造決定的檢查。"
      },
      "imitation": {
       "error_name": "NMSE（相對子路徑輸出變異數）",
       "train_error": 0.000991,
       "heldout_error": 0.001048,
       "imitator_params": 41
      },
      "formula": {
       "text": "y = −64.323·x2·σ(1·x1) + 32.672·x2 − 0.755",
       "n_terms": 2,
       "library_size": 84,
       "fit_error": 0.010787,
       "heldout_error": 0.01051,
       "error_name": "NMSE（相對子路徑輸出變異數）",
       "terms": [
        "x2",
        "x2·σ(1·x1)"
       ],
       "truth_heldout_error": null,
       "truth_error_name": "公式（扣除常數偏移後）相對真實規律的 NMSE，留出資料；分類案例為 null",
       "major_terms": [
        "x2",
        "x2·σ(1·x1)"
       ],
       "expected_terms": null,
       "expressible_in_library": null,
       "form_recovered": null,
       "coef_rel_errors": null
      },
      "plugback": {
       "ablated_output_error": 0.971141,
       "plugged_output_error": 0.010175,
       "score_original": 1.0,
       "score_ablated": 0.49707,
       "score_plugged": 1.0,
       "score_retention": 1.0,
       "replaced_params": 60,
       "replaced_bytes": 240,
       "formula_bytes": 21,
       "compression_ratio": 11.429,
       "restored_bit_exact": true,
       "error_name": "NMSE（相對原網路輸出變異數，留出資料）"
      },
      "control": {
       "kind": "linear_only",
       "description": "錯誤公式：只用線性項的基函數庫重新做同樣的稀疏擬合",
       "formula_text": "y = -0.341",
       "heldout_error": 1.001156,
       "score_retention": 0.498047,
       "plugged_output_error": 0.969265
      },
      "control_alt": {
       "kind": "shuffled",
       "description": "錯誤公式：保留選中的同一組項，但係數循環錯位（單項時變號）",
       "formula_text": "y = −64.323·x2 + 32.672·x2·σ(1·x1) − 0.755",
       "heldout_error": 12.023641,
       "score_retention": 0.511719,
       "plugged_output_error": 11.640637
      },
      "samples": {
       "x_label": "x1（其餘輸入固定為 x2=1, x3=0）",
       "x": [
        -1.5,
        -1.47,
        -1.44,
        -1.41,
        -1.38,
        -1.35,
        -1.32,
        -1.29,
        -1.26,
        -1.23,
        -1.2,
        -1.17,
        -1.14,
        -1.11,
        -1.08,
        -1.05,
        -1.02,
        -0.99,
        -0.96,
        -0.93,
        -0.9,
        -0.87,
        -0.84,
        -0.81,
        -0.78,
        -0.75,
        -0.72,
        -0.69,
        -0.66,
        -0.63,
        -0.6,
        -0.57,
        -0.54,
        -0.51,
        -0.48,
        -0.45,
        -0.42,
        -0.39,
        -0.36,
        -0.33,
        -0.3,
        -0.27,
        -0.24,
        -0.21,
        -0.18,
        -0.15,
        -0.12,
        -0.09,
        -0.06,
        -0.03,
        0.0,
        0.03,
        0.06,
        0.09,
        0.12,
        0.15,
        0.18,
        0.21,
        0.24,
        0.27,
        0.3,
        0.33,
        0.36,
        0.39,
        0.42,
        0.45,
        0.48,
        0.51,
        0.54,
        0.57,
        0.6,
        0.63,
        0.66,
        0.69,
        0.72,
        0.75,
        0.78,
        0.81,
        0.84,
        0.87,
        0.9,
        0.93,
        0.96,
        0.99,
        1.02,
        1.05,
        1.08,
        1.11,
        1.14,
        1.17,
        1.2,
        1.23,
        1.26,
        1.29,
        1.32,
        1.35,
        1.38,
        1.41,
        1.44,
        1.47,
        1.5
       ],
       "truth": [
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0
       ],
       "network": [
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        0.99999,
        0.99999,
        0.99999,
        0.99998,
        0.99997,
        0.99994,
        0.99989,
        0.99979,
        0.99959,
        0.99924,
        0.99856,
        0.99728,
        0.99489,
        0.99059,
        0.98288,
        0.96946,
        0.9461,
        0.90642,
        0.8357,
        0.72761,
        0.58383,
        0.4242,
        0.27897,
        0.16887,
        0.09642,
        0.05306,
        0.02964,
        0.01663,
        0.00928,
        0.00536,
        0.00313,
        0.00182,
        0.00106,
        0.00062,
        0.00036,
        0.00021,
        0.00014,
        0.0001,
        7e-05,
        5e-05,
        4e-05,
        3e-05,
        2e-05,
        2e-05,
        1e-05,
        1e-05,
        1e-05,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0
       ],
       "formula": [
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0,
        0.99999,
        0.99999,
        0.99999,
        0.99998,
        0.99997,
        0.99995,
        0.99992,
        0.99987,
        0.99978,
        0.99965,
        0.99944,
        0.99909,
        0.99852,
        0.99758,
        0.99605,
        0.99354,
        0.98943,
        0.98286,
        0.97265,
        0.95657,
        0.93163,
        0.89388,
        0.83879,
        0.76261,
        0.66478,
        0.5504,
        0.43048,
        0.31829,
        0.22396,
        0.15149,
        0.09956,
        0.06417,
        0.04084,
        0.02581,
        0.01624,
        0.01021,
        0.00641,
        0.00404,
        0.00254,
        0.00161,
        0.00102,
        0.00065,
        0.00041,
        0.00026,
        0.00017,
        0.00011,
        7e-05,
        5e-05,
        3e-05,
        2e-05,
        1e-05,
        1e-05,
        1e-05,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0
       ]
      },
      "status": "ok",
      "note": "ok：公式留出 NMSE ≤ 0.05 且回插輸出 NMSE ≤ 0.05 且得分保留率 ≥ 0.95，而且（若案例宣告了真實公式形式）主要項集合與真實形式一致、係數相對誤差 ≤ 20%；failed：得分保留率 < 0.80 或公式留出 NMSE > 0.30；其餘為 imperfect。 本案：公式留出 NMSE=0.0105、回插輸出 NMSE=0.0102、保留率=1.0000。samples.formula 是「切除子路徑＋接上公式」後整個網路的輸出（與 network 同尺度），分類案例已轉成 sigmoid 機率，truth 為 0/1 標籤。 本案沒有唯一可比對的公式形式（XOR 的真實規律是符號函數、網路輸出的是 logit），只依數值門檻判定。 準確率保留率的參考點：常數公式約得 0.5（隨機猜）；系統性錯誤的公式可以低於 0.5（例如係數錯位的對照）。"
     },
     {
      "id": "gated_scalar",
      "title": "門控標量律：閘門控制的乘法",
      "true_rule": "y = x1·σ(4·x2)（σ 為 sigmoid；x3 為干擾輸入）",
      "input_dim": 3,
      "network": {
       "params": 321,
       "heldout_score": 0.999872,
       "score_name": "R²（相對真實規律，留出資料）",
       "hidden_width": 64,
       "l1_activation_penalty": 0.01,
       "n_train": 2048,
       "n_heldout": 1024
      },
      "ticket": {
       "layer": "act（fc1 之後的 ReLU 輸出）",
       "layer_width": 64,
       "neuron_indices": [
        2,
        10,
        13,
        15,
        18,
        20,
        27,
        33,
        47,
        54,
        57,
        61,
        63
       ],
       "mask_size": 13,
       "probe_inputs": 256,
       "selection_rule": "依平均絕對激活排序，取「只保留這些神經元時輸出 NMSE ≤ ε」的最小集合",
       "sufficiency_epsilon": 0.001,
       "sufficiency_error": 0.000829,
       "activation_mass_covered": 0.947694,
       "random_same_size_ablation_output_error": 0.000139,
       "random_ablation_count": 13,
       "random_ablation_note": "對照：切掉同數量（非彩票不足時取全部非彩票）的隨機非彩票神經元。由於彩票是依「只保留彩票時輸出 NMSE ≤ ε」選的，這個對照幾乎必然很小，屬於近乎由構造決定的檢查。"
      },
      "imitation": {
       "error_name": "NMSE（相對子路徑輸出變異數）",
       "train_error": 0.000731,
       "heldout_error": 0.000851,
       "imitator_params": 41
      },
      "formula": {
       "text": "y = 0.971·x1·σ(4·x2) + 0.010·x1 − 0.009·x2² + 0.008·x2 − 0.004",
       "n_terms": 4,
       "library_size": 84,
       "fit_error": 0.000263,
       "heldout_error": 0.000277,
       "error_name": "NMSE（相對子路徑輸出變異數）",
       "terms": [
        "x1",
        "x2",
        "x2²",
        "x1·σ(4·x2)"
       ],
       "truth_heldout_error": 0.000783,
       "truth_error_name": "公式（扣除常數偏移後）相對真實規律的 NMSE，留出資料；分類案例為 null",
       "major_terms": [
        "x1·σ(4·x2)"
       ],
       "expected_terms": [
        "x1·σ(4·x2)"
       ],
       "expressible_in_library": true,
       "form_recovered": true,
       "coef_rel_errors": {
        "x1·σ(4·x2)": 0.029
       }
      },
      "plugback": {
       "ablated_output_error": 0.969028,
       "plugged_output_error": 0.000269,
       "score_original": 0.999872,
       "score_ablated": 0.031015,
       "score_plugged": 0.999881,
       "score_retention": 1.000009,
       "replaced_params": 65,
       "replaced_bytes": 260,
       "formula_bytes": 33,
       "compression_ratio": 7.879,
       "restored_bit_exact": true,
       "error_name": "NMSE（相對原網路輸出變異數，留出資料）"
      },
      "control": {
       "kind": "linear_only",
       "description": "錯誤公式：只用線性項的基函數庫重新做同樣的稀疏擬合",
       "formula_text": "y = 0.508·x1 − 0.004",
       "heldout_error": 0.450994,
       "score_retention": 0.562492,
       "plugged_output_error": 0.437009
      },
      "control_alt": {
       "kind": "shuffled",
       "description": "錯誤公式：保留選中的同一組項，但係數循環錯位（單項時變號）",
       "formula_text": "y = 0.971·x2² + 0.010·x1·σ(4·x2) − 0.009·x2 + 0.008·x1 − 0.004",
       "heldout_error": 6.665922,
       "score_retention": -5.462742,
       "plugged_output_error": 6.45922
      },
      "samples": {
       "x_label": "x2（其餘輸入固定為 x1=1.5, x3=0）",
       "x": [
        -2.0,
        -1.96,
        -1.92,
        -1.88,
        -1.84,
        -1.8,
        -1.76,
        -1.72,
        -1.68,
        -1.64,
        -1.6,
        -1.56,
        -1.52,
        -1.48,
        -1.44,
        -1.4,
        -1.36,
        -1.32,
        -1.28,
        -1.24,
        -1.2,
        -1.16,
        -1.12,
        -1.08,
        -1.04,
        -1.0,
        -0.96,
        -0.92,
        -0.88,
        -0.84,
        -0.8,
        -0.76,
        -0.72,
        -0.68,
        -0.64,
        -0.6,
        -0.56,
        -0.52,
        -0.48,
        -0.44,
        -0.4,
        -0.36,
        -0.32,
        -0.28,
        -0.24,
        -0.2,
        -0.16,
        -0.12,
        -0.08,
        -0.04,
        0.0,
        0.04,
        0.08,
        0.12,
        0.16,
        0.2,
        0.24,
        0.28,
        0.32,
        0.36,
        0.4,
        0.44,
        0.48,
        0.52,
        0.56,
        0.6,
        0.64,
        0.68,
        0.72,
        0.76,
        0.8,
        0.84,
        0.88,
        0.92,
        0.96,
        1.0,
        1.04,
        1.08,
        1.12,
        1.16,
        1.2,
        1.24,
        1.28,
        1.32,
        1.36,
        1.4,
        1.44,
        1.48,
        1.52,
        1.56,
        1.6,
        1.64,
        1.68,
        1.72,
        1.76,
        1.8,
        1.84,
        1.88,
        1.92,
        1.96,
        2.0
       ],
       "truth": [
        0.0005,
        0.00059,
        0.00069,
        0.00081,
        0.00095,
        0.00112,
        0.00131,
        0.00154,
        0.00181,
        0.00212,
        0.00249,
        0.00292,
        0.00342,
        0.00402,
        0.00471,
        0.00553,
        0.00648,
        0.0076,
        0.00891,
        0.01045,
        0.01224,
        0.01435,
        0.01681,
        0.01969,
        0.02305,
        0.02698,
        0.03156,
        0.0369,
        0.04312,
        0.05035,
        0.05875,
        0.06848,
        0.07973,
        0.09271,
        0.10764,
        0.12476,
        0.14432,
        0.16658,
        0.19179,
        0.22019,
        0.25197,
        0.28732,
        0.32633,
        0.36902,
        0.41532,
        0.46504,
        0.51787,
        0.57338,
        0.63101,
        0.69013,
        0.75,
        0.80987,
        0.86899,
        0.92662,
        0.98213,
        1.03496,
        1.08468,
        1.13098,
        1.17367,
        1.21268,
        1.24803,
        1.27981,
        1.30821,
        1.33342,
        1.35568,
        1.37524,
        1.39236,
        1.40729,
        1.42027,
        1.43152,
        1.44125,
        1.44965,
        1.45688,
        1.4631,
        1.46844,
        1.47302,
        1.47695,
        1.48031,
        1.48319,
        1.48565,
        1.48776,
        1.48955,
        1.49109,
        1.4924,
        1.49352,
        1.49447,
        1.49529,
        1.49598,
        1.49658,
        1.49708,
        1.49751,
        1.49788,
        1.49819,
        1.49846,
        1.49869,
        1.49888,
        1.49905,
        1.49919,
        1.49931,
        1.49941,
        1.4995
       ],
       "network": [
        -0.00144,
        -0.00226,
        -0.00307,
        -0.00388,
        -0.00324,
        -0.00204,
        -0.00084,
        0.00036,
        0.00156,
        0.00275,
        0.00395,
        0.00515,
        0.00635,
        0.00755,
        0.00874,
        0.00994,
        0.01063,
        0.0108,
        0.01098,
        0.01115,
        0.01133,
        0.0115,
        0.0118,
        0.01316,
        0.01452,
        0.01639,
        0.01849,
        0.02059,
        0.02446,
        0.04118,
        0.05789,
        0.07461,
        0.09132,
        0.10804,
        0.12475,
        0.14147,
        0.15819,
        0.1749,
        0.19162,
        0.20833,
        0.2423,
        0.28673,
        0.33073,
        0.37474,
        0.41874,
        0.46274,
        0.50793,
        0.56438,
        0.62103,
        0.68304,
        0.74659,
        0.81011,
        0.87364,
        0.93291,
        0.98243,
        1.03194,
        1.08201,
        1.1321,
        1.18219,
        1.23228,
        1.26349,
        1.28309,
        1.3027,
        1.32231,
        1.34191,
        1.36152,
        1.38112,
        1.40073,
        1.42034,
        1.43994,
        1.44639,
        1.45012,
        1.45384,
        1.45757,
        1.46129,
        1.46502,
        1.46874,
        1.47247,
        1.47619,
        1.48018,
        1.48422,
        1.48826,
        1.49229,
        1.49633,
        1.50036,
        1.5044,
        1.50405,
        1.50283,
        1.50254,
        1.5023,
        1.50206,
        1.50182,
        1.50158,
        1.50134,
        1.5011,
        1.50086,
        1.50062,
        1.50038,
        1.50014,
        1.4999,
        1.49966
       ],
       "formula": [
        0.00259,
        0.00122,
        -0.00016,
        -0.00156,
        -0.0015,
        -0.0009,
        -0.00029,
        0.00032,
        0.00094,
        0.00158,
        0.00224,
        0.00294,
        0.00368,
        0.00448,
        0.00535,
        0.00631,
        0.00738,
        0.00858,
        0.00994,
        0.01149,
        0.01327,
        0.01531,
        0.01781,
        0.02174,
        0.02611,
        0.03151,
        0.03776,
        0.04472,
        0.05211,
        0.06044,
        0.06987,
        0.08056,
        0.09271,
        0.10651,
        0.12217,
        0.13994,
        0.16005,
        0.18275,
        0.20828,
        0.23688,
        0.26875,
        0.30373,
        0.34181,
        0.38343,
        0.42854,
        0.47694,
        0.52833,
        0.58229,
        0.6385,
        0.69673,
        0.75567,
        0.81459,
        0.87274,
        0.92943,
        0.98402,
        1.03599,
        1.08496,
        1.13059,
        1.17268,
        1.21117,
        1.24608,
        1.27751,
        1.30561,
        1.33059,
        1.35268,
        1.37213,
        1.38918,
        1.40407,
        1.41704,
        1.42831,
        1.43806,
        1.4465,
        1.45378,
        1.46005,
        1.46544,
        1.47006,
        1.47403,
        1.47741,
        1.4803,
        1.48303,
        1.48542,
        1.48748,
        1.48927,
        1.49081,
        1.49213,
        1.49327,
        1.49358,
        1.49371,
        1.49372,
        1.49361,
        1.4934,
        1.49311,
        1.49273,
        1.49228,
        1.49177,
        1.49119,
        1.49056,
        1.48988,
        1.48915,
        1.48838,
        1.48756
       ]
      },
      "status": "ok",
      "note": "ok：公式留出 NMSE ≤ 0.05 且回插輸出 NMSE ≤ 0.05 且得分保留率 ≥ 0.95，而且（若案例宣告了真實公式形式）主要項集合與真實形式一致、係數相對誤差 ≤ 20%；failed：得分保留率 < 0.80 或公式留出 NMSE > 0.30；其餘為 imperfect。 本案：公式留出 NMSE=0.0003、回插輸出 NMSE=0.0003、保留率=1.0000。samples.formula 是「切除子路徑＋接上公式」後整個網路的輸出（與 network 同尺度）。 主要項 ['x1·σ(4·x2)'] 與真實形式一致，係數相對誤差 {'x1·σ(4·x2)': 0.029}。"
     },
     {
      "id": "state_decay",
      "title": "狀態衰減律：指數衰減",
      "true_rule": "y = y0·exp(−0.7·t)（y0 ∈ [0.5,2], t ∈ [0,3]）",
      "input_dim": 2,
      "network": {
       "params": 257,
       "heldout_score": 0.999808,
       "score_name": "R²（相對真實規律，留出資料）",
       "hidden_width": 64,
       "l1_activation_penalty": 0.01,
       "n_train": 2048,
       "n_heldout": 1024
      },
      "ticket": {
       "layer": "act（fc1 之後的 ReLU 輸出）",
       "layer_width": 64,
       "neuron_indices": [
        13,
        14,
        15,
        26,
        28,
        30,
        39,
        40,
        41,
        42,
        44,
        46,
        54,
        57,
        62
       ],
       "mask_size": 15,
       "probe_inputs": 256,
       "selection_rule": "依平均絕對激活排序，取「只保留這些神經元時輸出 NMSE ≤ ε」的最小集合",
       "sufficiency_epsilon": 0.001,
       "sufficiency_error": 0.00051,
       "activation_mass_covered": 0.984469,
       "random_same_size_ablation_output_error": 0.000334,
       "random_ablation_count": 15,
       "random_ablation_note": "對照：切掉同數量（非彩票不足時取全部非彩票）的隨機非彩票神經元。由於彩票是依「只保留彩票時輸出 NMSE ≤ ε」選的，這個對照幾乎必然很小，屬於近乎由構造決定的檢查。"
      },
      "imitation": {
       "error_name": "NMSE（相對子路徑輸出變異數）",
       "train_error": 0.000394,
       "heldout_error": 0.000352,
       "imitator_params": 33
      },
      "formula": {
       "text": "y = 1.535·y0·exp(−0.5·t) − 0.552·y0 + 0.111·y0·t − 0.076",
       "n_terms": 3,
       "library_size": 41,
       "fit_error": 0.000783,
       "heldout_error": 0.000787,
       "error_name": "NMSE（相對子路徑輸出變異數）",
       "terms": [
        "y0",
        "y0·t",
        "y0·exp(−0.5·t)"
       ],
       "truth_heldout_error": 0.000218,
       "truth_error_name": "公式（扣除常數偏移後）相對真實規律的 NMSE，留出資料；分類案例為 null",
       "major_terms": [
        "y0",
        "y0·exp(−0.5·t)",
        "y0·t"
       ],
       "expected_terms": [
        "y0·exp(−0.7·t)"
       ],
       "expressible_in_library": false,
       "form_recovered": false,
       "coef_rel_errors": {
        "y0·exp(−0.7·t)": null
       }
      },
      "plugback": {
       "ablated_output_error": 2.268708,
       "plugged_output_error": 0.000779,
       "score_original": 0.999808,
       "score_ablated": -1.267654,
       "score_plugged": 0.999452,
       "score_retention": 0.999644,
       "replaced_params": 60,
       "replaced_bytes": 240,
       "formula_bytes": 27,
       "compression_ratio": 8.889,
       "restored_bit_exact": true,
       "error_name": "NMSE（相對原網路輸出變異數，留出資料）"
      },
      "control": {
       "kind": "linear_only",
       "description": "錯誤公式：只用線性項的基函數庫重新做同樣的稀疏擬合",
       "formula_text": "y = 0.407·y0 − 0.340·t + 0.437",
       "heldout_error": 0.121321,
       "score_retention": 0.879986,
       "plugged_output_error": 0.12012
      },
      "control_alt": {
       "kind": "shuffled",
       "description": "錯誤公式：保留選中的同一組項，但係數循環錯位（單項時變號）",
       "formula_text": "y = 1.535·y0·t − 0.552·y0·exp(−0.5·t) + 0.111·y0 − 0.076",
       "heldout_error": 75.574208,
       "score_retention": -73.908206,
       "plugged_output_error": 74.825993
      },
      "samples": {
       "x_label": "t（其餘輸入固定為 y0=1.5）",
       "x": [
        0.0,
        0.03,
        0.06,
        0.09,
        0.12,
        0.15,
        0.18,
        0.21,
        0.24,
        0.27,
        0.3,
        0.33,
        0.36,
        0.39,
        0.42,
        0.45,
        0.48,
        0.51,
        0.54,
        0.57,
        0.6,
        0.63,
        0.66,
        0.69,
        0.72,
        0.75,
        0.78,
        0.81,
        0.84,
        0.87,
        0.9,
        0.93,
        0.96,
        0.99,
        1.02,
        1.05,
        1.08,
        1.11,
        1.14,
        1.17,
        1.2,
        1.23,
        1.26,
        1.29,
        1.32,
        1.35,
        1.38,
        1.41,
        1.44,
        1.47,
        1.5,
        1.53,
        1.56,
        1.59,
        1.62,
        1.65,
        1.68,
        1.71,
        1.74,
        1.77,
        1.8,
        1.83,
        1.86,
        1.89,
        1.92,
        1.95,
        1.98,
        2.01,
        2.04,
        2.07,
        2.1,
        2.13,
        2.16,
        2.19,
        2.22,
        2.25,
        2.28,
        2.31,
        2.34,
        2.37,
        2.4,
        2.43,
        2.46,
        2.49,
        2.52,
        2.55,
        2.58,
        2.61,
        2.64,
        2.67,
        2.7,
        2.73,
        2.76,
        2.79,
        2.82,
        2.85,
        2.88,
        2.91,
        2.94,
        2.97,
        3.0
       ],
       "truth": [
        1.5,
        1.46883,
        1.4383,
        1.40842,
        1.37915,
        1.35049,
        1.32242,
        1.29494,
        1.26803,
        1.24168,
        1.21588,
        1.19061,
        1.16587,
        1.14164,
        1.11791,
        1.09468,
        1.07193,
        1.04966,
        1.02785,
        1.00649,
        0.98557,
        0.96509,
        0.94503,
        0.92539,
        0.90616,
        0.88733,
        0.86889,
        0.85084,
        0.83316,
        0.81584,
        0.79889,
        0.78229,
        0.76603,
        0.75011,
        0.73452,
        0.71926,
        0.70431,
        0.68967,
        0.67534,
        0.66131,
        0.64757,
        0.63411,
        0.62093,
        0.60803,
        0.59539,
        0.58302,
        0.5709,
        0.55904,
        0.54742,
        0.53605,
        0.52491,
        0.514,
        0.50332,
        0.49286,
        0.48262,
        0.47259,
        0.46277,
        0.45315,
        0.44373,
        0.43451,
        0.42548,
        0.41664,
        0.40798,
        0.3995,
        0.3912,
        0.38307,
        0.37511,
        0.36732,
        0.35968,
        0.35221,
        0.34489,
        0.33772,
        0.3307,
        0.32383,
        0.3171,
        0.31051,
        0.30406,
        0.29774,
        0.29155,
        0.28549,
        0.27956,
        0.27375,
        0.26806,
        0.26249,
        0.25704,
        0.2517,
        0.24647,
        0.24134,
        0.23633,
        0.23142,
        0.22661,
        0.2219,
        0.21729,
        0.21277,
        0.20835,
        0.20402,
        0.19978,
        0.19563,
        0.19156,
        0.18758,
        0.18368
       ],
       "network": [
        1.501,
        1.47241,
        1.44387,
        1.41536,
        1.38685,
        1.35834,
        1.32983,
        1.30132,
        1.2717,
        1.2408,
        1.21008,
        1.18216,
        1.15984,
        1.13752,
        1.1152,
        1.09288,
        1.07056,
        1.04824,
        1.02881,
        1.0094,
        0.98998,
        0.97056,
        0.95115,
        0.93173,
        0.91231,
        0.8929,
        0.87348,
        0.85406,
        0.83465,
        0.81523,
        0.79582,
        0.78021,
        0.76596,
        0.75171,
        0.73746,
        0.72321,
        0.70897,
        0.6949,
        0.68082,
        0.66674,
        0.65267,
        0.63859,
        0.62452,
        0.61044,
        0.59636,
        0.58229,
        0.57002,
        0.5579,
        0.54578,
        0.53366,
        0.52155,
        0.50943,
        0.49731,
        0.48519,
        0.47307,
        0.46095,
        0.44884,
        0.44081,
        0.43361,
        0.42642,
        0.41922,
        0.41203,
        0.40483,
        0.39763,
        0.39044,
        0.38324,
        0.37605,
        0.36885,
        0.36165,
        0.35446,
        0.34726,
        0.34007,
        0.33287,
        0.32568,
        0.31848,
        0.31128,
        0.30409,
        0.29689,
        0.2897,
        0.2824,
        0.27481,
        0.26723,
        0.26075,
        0.25825,
        0.25576,
        0.25326,
        0.25076,
        0.24548,
        0.23998,
        0.23448,
        0.22898,
        0.22348,
        0.21811,
        0.2128,
        0.20748,
        0.20217,
        0.19686,
        0.19155,
        0.18623,
        0.18092,
        0.17518
       ],
       "formula": [
        1.49215,
        1.46218,
        1.43277,
        1.40389,
        1.3755,
        1.3476,
        1.32019,
        1.29324,
        1.26677,
        1.24118,
        1.21622,
        1.1917,
        1.16763,
        1.14399,
        1.12077,
        1.09798,
        1.0756,
        1.05362,
        1.03205,
        1.01087,
        0.99009,
        0.96968,
        0.94965,
        0.93,
        0.91071,
        0.89179,
        0.87322,
        0.855,
        0.83712,
        0.81959,
        0.80239,
        0.78552,
        0.76898,
        0.75276,
        0.73685,
        0.72126,
        0.70597,
        0.69098,
        0.67629,
        0.66189,
        0.64778,
        0.63396,
        0.62042,
        0.60715,
        0.59415,
        0.58142,
        0.56896,
        0.55675,
        0.5448,
        0.5331,
        0.52165,
        0.51045,
        0.49948,
        0.48876,
        0.47827,
        0.468,
        0.45797,
        0.44816,
        0.43857,
        0.42919,
        0.42003,
        0.41108,
        0.40234,
        0.3938,
        0.38546,
        0.37733,
        0.36938,
        0.36163,
        0.35407,
        0.3467,
        0.33951,
        0.3325,
        0.32567,
        0.31901,
        0.31253,
        0.30622,
        0.30008,
        0.2941,
        0.28829,
        0.28263,
        0.27714,
        0.2718,
        0.26662,
        0.26158,
        0.2567,
        0.25196,
        0.24737,
        0.24292,
        0.23861,
        0.23444,
        0.2304,
        0.2265,
        0.22273,
        0.21909,
        0.21558,
        0.2122,
        0.20894,
        0.2058,
        0.20279,
        0.19989,
        0.19669
       ]
      },
      "status": "imperfect",
      "note": "ok：公式留出 NMSE ≤ 0.05 且回插輸出 NMSE ≤ 0.05 且得分保留率 ≥ 0.95，而且（若案例宣告了真實公式形式）主要項集合與真實形式一致、係數相對誤差 ≤ 20%；failed：得分保留率 < 0.80 或公式留出 NMSE > 0.30；其餘為 imperfect。 本案：公式留出 NMSE=0.0008、回插輸出 NMSE=0.0008、保留率=0.9996。samples.formula 是「切除子路徑＋接上公式」後整個網路的輸出（與 network 同尺度）。 真實形式 ['y0·exp(−0.7·t)'] 的常數不在基函數庫格點上，公式只能用其他項近似（主要項 ['y0', 'y0·exp(−0.5·t)', 'y0·t']），數值可以很準但這不是規律的還原。"
     }
    ],
    "merge": {
     "description": "捐贈網路只學問題 A（y = x1·σ(4·x2)，輸出 0），主模組只學問題 B（y = sin(π·x3/2)，輸出 1），兩者同為 TinyMLP(3→64→2)。把捐贈網路在問題 A 探針輸入上的 20 個高激活神經元（進入權重、偏置、輸出 0 的權重與偏置）直接搬進主模組最不活躍的神經元位置。",
     "score_before_merge": -0.000818,
     "score_after_merge": 0.998823,
     "score_name": "問題 A 的 R²（留出資料）",
     "donor_score": 0.999851,
     "ticket_size": 20,
     "host_slots": [
      2,
      4,
      7,
      8,
      11,
      12,
      15,
      18,
      21,
      28,
      33,
      37,
      38,
      39,
      46,
      56,
      57,
      58,
      60,
      63
     ],
     "params_moved": 101,
     "host_task_b_score_before": 0.999824,
     "host_task_b_score_after": 0.999824,
     "control_description": "改搬捐贈網路 20 個隨機非彩票神經元（同樣落點）",
     "control_score_after_merge": 0.026355,
     "control_task_b_score_after": 0.999824
    },
    "status_rule": "ok：公式留出 NMSE ≤ 0.05 且回插輸出 NMSE ≤ 0.05 且得分保留率 ≥ 0.95，而且（若案例宣告了真實公式形式）主要項集合與真實形式一致、係數相對誤差 ≤ 20%；failed：得分保留率 < 0.80 或公式留出 NMSE > 0.30；其餘為 imperfect。",
    "status_summary": {
     "arithmetic": "ok",
     "logic_xor": "ok",
     "gated_scalar": "ok",
     "state_decay": "imperfect"
    },
    "pipeline": [
     "訓練小網路學會已知規律（含 L1 激活稀疏懲罰）",
     "ActivationTicketExtractor：前向鉤子統計問題輸入的激活，選出足以重現行為的最小高激活子集",
     "PathImitator：小 MLP 模仿子路徑輸出（f_原始 − f_切除）",
     "SymbolicFormulaDistiller：基函數庫稀疏擬合＋奧坎局部搜尋，輸出公式字串與算子",
     "PlugBackSurgery：子路徑權重實際歸零、公式接回前向圖，留出資料上量測後逐位還原",
     "對照：錯誤公式（只用線性項／係數錯位）"
    ]
   },
   "caveats": [
    "規模很小：每個案例一個單隱藏層 MLP（寬 64）、2048 筆訓練、1024 筆留出、單一種子；這是機制示範，不是研究結論。",
    "每個案例的網路只學一條規律（單任務）。「同一個共用網路裡，不同問題激活不同子路徑」並沒有在這裡示範：開發時試過 4 個規律共用一個寬 96 的網路，各問題的彩票大量重疊（各約佔一半神經元），所以沒有採用。問題專屬的選取只在單元測試的植入網路與子路徑合併示範中出現。",
    "訓練時對隱藏層激活加了 L1 稀疏懲罰（係數 0.01）。實測同樣設定但 L1 = 0 時，同一選取規則下彩票大小為算術 52、XOR 57、門控 51、衰減 36（共 64）；有 L1 時為約 41、12、13、15。",
    "彩票選取規則是「依激活排序、取只保留這些神經元時輸出 NMSE ≤ 0.001 的最小集合」。因此三個數字幾乎是由構造決定的：切除彩票的輸出誤差 ≈ 1、切除非彩票的對照 ≈ 0、回插後的保留率 ≈ 公式本身的得分（回插後網路基本上就是「輸出偏置 + 公式」）。真正有資訊量的是公式本身的留出誤差、形式是否一致，以及錯誤公式對照。",
    "算術案例需要約 41/64 個神經元（ReLU 要用很多折線去拼 x1·x2），子集並不小；「隨機非彩票」對照因非彩票只剩 23 個，切除數量是 23 而不是 41。",
    "多項設定是在看過種子 0 的留出結果後才定下的：寬度 32→64、L1 強度、訓練步數、彩票門檻 ε 0.01→0.001、公式容忍度 abs_tol 2e-3→2e-4→5e-5，以及 status 的「形式一致」條件。觀察到的敏感度：ε = 0.01 時算術公式不是真實形式（例如 3.59·x1·σ(x2) − 2.84·x2）；abs_tol = 2e-4 時合成測試會選到較簡單的別名 3.08·x1/(1+x1²) 取代 1.5·x1 + 0.5·sin(π·x1)。",
    "公式還原對種子敏感：完整設定下算術案例在種子 0、1、2 都還原出真實形式；測試用的 fast 設定（1024 筆、1500 步）在試過的 6 個種子中有 4 個還原（3、5、7、11），2 個（13、17）選到數值等價的別名（如 5.61·x1 − 3.62·x1·exp(−0.25·x2)）。合成資料（1.5·x1 − 0.8·x2·x3 + 0.5·sin(π·x1)）在 5 個新種子中有 1 個選到別名。基函數庫高度相關是根本限制。",
    "公式擬合的目標是子路徑的真實輸出（f_原始 − f_切除），沒有經過模仿器；模仿器是平行的「行為蒸餾」量測，用來對照黑箱小模型與顯式公式的誤差與大小。",
    "基函數庫的常數格點是固定的（衰減率 {0.25,0.5,1,2}、閘門斜率 {1,4}）。門控標量律的真實斜率 4 剛好在格點上，所以它的「還原」有一部分是格點選對了；狀態衰減律的 0.7 不在格點上，公式只能近似，狀態照實標為 imperfect。",
    "XOR 案例沒有唯一可比對的公式形式（網路輸出的是 logit），只用數值門檻判定。準確率保留率的參考點：常數公式約得 0.5，但系統性錯誤的公式可以更低（fast 模式下係數錯位的對照曾低到 0.0 與 0.23）。",
    "XOR 案例切除彩票後的準確率不一定掉到 0.5（fast 模式種子 0 約 0.70）：剩餘神經元的輸出量級很小、但符號常常還是對的，而準確率只看符號；切除造成的輸出 NMSE 仍接近 1。",
    "status 的數值門檻（0.05／0.95／0.80／0.30）是事前寫定的；「形式一致」條件是第一次跑完、看到狀態衰減律數值很準但形式不對之後才加上的。",
    "公式位元組只算公式本身的二進位編碼（檔頭、常數項、每項的編號與 float32 係數）；基函數庫的程式碼視為共用程式碼，不計入，就像原網路的激活函數程式碼也不計入一樣。",
    "子路徑合併示範裡，主模組的落點選在它自己任務上最不活躍的神經元；被覆蓋的神經元原本連到其他輸出的權重會被歸零，主模組原任務分數見 host_task_b_score_before/after。",
    "完整設定下另外看過種子 1、2，fast 設定也看過種子 1、2：四個案例的狀態都與種子 0 相同（ok、ok、ok、imperfect）；示範只輸出單一種子的結果。"
   ]
  },
  "RL": {
   "meta": {
    "package": "RL",
    "generated_at": "2026-12-04T08:12:02.829347+00:00",
    "device": "cpu",
    "torch": "2.13.0",
    "python": "3.13.2",
    "seed": 0,
    "elapsed_sec": 2.4,
    "scale_note": "CPU 小規模機制示範：模型 128～6,792 個參數、每項 96～420 筆合成資料、超參數搜尋與 CW-NSR 各 3 個種子，其餘單一種子；不是研究結論。"
   },
   "results": {
    "optimizers": [
     {
      "name": "adafactor_autoclip",
      "symbol": "research_rl.wild_path_lab.tri_hybrid_opt._AdafactorAutoClip",
      "actual_class": "research_rl.wild_path_lab.tri_hybrid_opt._AdafactorAutoClip",
      "bridged": true,
      "params": 6792,
      "steps": 5,
      "loss_first": 1.0138064622879028,
      "loss_last": 0.9729733467102051,
      "state_bytes": 1728,
      "tensor_state_bytes": 1728,
      "python_control_bytes": 2464,
      "independent_tensor_bytes": 1728,
      "parameter_bytes": 27168
     },
     {
      "name": "adamw",
      "symbol": "torch.optim.AdamW (via research_rl make_optimizer('adamw_ref'))",
      "actual_class": "torch.optim.adamw.AdamW",
      "bridged": true,
      "params": 6792,
      "steps": 5,
      "loss_first": 1.0138064622879028,
      "loss_last": 0.7875613570213318,
      "state_bytes": 54360,
      "tensor_state_bytes": 54336,
      "python_control_bytes": 2832,
      "independent_tensor_bytes": 54360,
      "parameter_bytes": 27168
     }
    ],
    "watchdog": {
     "snapshot_interval": 8,
     "snapshot_bytes": 15640,
     "snapshot_bytes_note": "所有同時保留中快照的峰值總和（最多 max_snapshots 張）",
     "snapshot_breakdown": {
      "parameters": 2244,
      "optimizer": 520,
      "rng": 5056,
      "scheduler_and_extra": 0,
      "snapshots_held": 2
     },
     "max_snapshots": 2,
     "snapshots_taken": 6,
     "snapshot_steps": [
      0,
      8,
      16,
      24,
      32,
      40
     ],
     "rollbacks": 2,
     "rollback_steps": [
      25,
      45
     ],
     "extra_forward_probes": 0,
     "training_forwards": 60,
     "optimizer_steps": 47,
     "stopped": false,
     "bridged": true,
     "symbol": "research_rl.real_opt_watchdog.watchdog.ZeroProbeWatchdog",
     "loss_curve": [
      0.9392942190170288,
      0.918433427810669,
      0.8983266353607178,
      0.8789232969284058,
      0.8601428866386414,
      0.8418458700180054,
      0.8239011168479919,
      0.8061900734901428,
      0.788605272769928,
      0.771121621131897,
      0.7536811828613281,
      0.7362332940101624,
      0.7187426090240479,
      0.7011842727661133,
      0.6835410594940186,
      0.665802538394928,
      0.6480239033699036,
      0.6302760243415833,
      0.612662672996521,
      0.5951421856880188,
      0.5777695178985596,
      0.56053626537323,
      0.5434451699256897,
      0.5264876484870911,
      2.7951018810272217,
      0.6480239033699036,
      0.6302760243415833,
      0.612662672996521,
      0.5951421856880188,
      0.5777695178985596,
      0.56053626537323,
      0.5434451699256897,
      0.5264876484870911,
      0.5096554756164551,
      0.4929429590702057,
      0.47634798288345337,
      0.459872305393219,
      0.4435215890407562,
      0.4273075461387634,
      0.41124260425567627,
      0.39534053206443787,
      0.37961673736572266,
      0.36410772800445557,
      0.3488908112049103,
      11.91303825378418,
      0.37961673736572266,
      0.36410772800445557,
      0.3488908112049103,
      0.3339855968952179,
      0.3194115161895752,
      0.30518755316734314,
      0.29133203625679016,
      0.2778627574443817,
      0.2647964656352997,
      0.2521490752696991,
      0.23993538320064545,
      0.22818076610565186,
      0.21705912053585052,
      0.20658722519874573,
      0.19675813615322113
     ],
     "fault_steps": [
      25,
      45
     ],
     "final_loss": 0.18756061792373657,
     "params": 561,
     "control_without_watchdog": {
      "final_loss": 0.2947119176387787,
      "loss_curve": [
       0.9392942190170288,
       0.918433427810669,
       0.8983266353607178,
       0.8789232969284058,
       0.8601428866386414,
       0.8418458700180054,
       0.8239011168479919,
       0.8061900734901428,
       0.788605272769928,
       0.771121621131897,
       0.7536811828613281,
       0.7362332940101624,
       0.7187426090240479,
       0.7011842727661133,
       0.6835410594940186,
       0.665802538394928,
       0.6480239033699036,
       0.6302760243415833,
       0.612662672996521,
       0.5951421856880188,
       0.5777695178985596,
       0.56053626537323,
       0.5434451699256897,
       0.5264876484870911,
       2.7951018810272217,
       2.5155029296875,
       2.257516384124756,
       1.8948602676391602,
       1.418797492980957,
       1.036496877670288,
       0.739599883556366,
       0.5382736921310425,
       0.41224536299705505,
       0.3336946964263916,
       0.28473955392837524,
       0.25430426001548767,
       0.23537179827690125,
       0.22348329424858093,
       0.21583080291748047,
       0.21067479252815247,
       0.20695902407169342,
       0.20405632257461548,
       0.20160257816314697,
       0.19939136505126953,
       9.222552299499512,
       7.810227394104004,
       6.554146766662598,
       5.432991981506348,
       4.070133209228516,
       2.907646417617798,
       1.9807811975479126,
       1.3785690069198608,
       0.9970918297767639,
       0.7497437000274658,
       0.5874234437942505,
       0.4802360534667969,
       0.4091964364051819,
       0.3619609773159027,
       0.33040910959243774,
       0.3091750741004944
      ]
     },
     "small_fault_check": {
      "fault_scale": 1.0,
      "rollbacks": 1,
      "rollback_steps": [
       45
      ],
      "final_loss": 0.12489954382181168
     }
    },
    "low_rank": {
     "rank": 4,
     "base_params": 3152,
     "trainable_params": 704,
     "merge_max_abs_diff": 4.172325134277344e-07,
     "merge_symbol": "research_rl.blackbox_tlc_nsr.qwen_experts.materialize_delta",
     "base_frozen_unchanged": true,
     "loss_before": 0.07740887999534607,
     "loss_after": 0.00013301402213983238,
     "loss_after_forward_only": 0.006616387516260147,
     "loss_split": "test（128 筆，完全留出；早停用另一份 128 筆 val）",
     "val_loss_best_backprop": 0.0001053073356160894,
     "forward_only_forward_calls": 4800,
     "backprop_early_stopped_at": null,
     "forward_only_early_stopped_at": null,
     "forward_grad_variance": {
      "low_rank": 908.6320337504148,
      "full": 2625.4796460401267,
      "n_samples": 64,
      "low_rank_dim": 704,
      "full_dim": 3152,
      "low_rank_mean_cosine": 0.032044600764493225,
      "full_mean_cosine": 0.012741640861349879,
      "estimator": "成對正負微擾（單一高斯方向），正規化均方誤差 E‖ĝ−g‖²/‖g‖²，g 為訓練資料上的反傳真值"
     },
     "note": "低秩子空間的前向估算正規化變異數是全參數的 1/2.9（維度 704 vs 3152；單方向高斯估算器理論值約 d+1，差異主要來自維度），它估的是投影到低秩子空間的梯度。相同 300 步上限下，純前向訓練的留出 test loss（0.006616）高於反傳（0.000133），且用了 4800 次前向、反傳只用 300 次前向加同數量的反傳。"
    },
    "hpo": {
     "trials": 12,
     "seeds": [
      0,
      1,
      2
     ],
     "surrogate_best_mean": 0.062074522177378334,
     "random_best_mean": 0.13087142631411552,
     "surrogate_wins": 1,
     "ties": 0,
     "history": {
      "surrogate": [
       0.26096218824386597,
       0.2425905466079712,
       0.24096757173538208,
       0.23933660984039307,
       0.16709034889936447,
       0.16229497641324997,
       0.1412536514302095,
       0.12403493250409763,
       0.10412248596549034,
       0.07611873994270961,
       0.062074522177378334,
       0.062074522177378334
      ],
      "random": [
       0.26096218824386597,
       0.2425905466079712,
       0.24096757173538208,
       0.1369103416800499,
       0.1344819888472557,
       0.13250505179166794,
       0.13250505179166794,
       0.13103696828087172,
       0.13103696828087172,
       0.13088832423090935,
       0.13087142631411552,
       0.13087142631411552
      ]
     },
     "per_seed_best": {
      "surrogate": [
       0.05117100477218628,
       0.0667087659239769,
       0.06834379583597183
      ],
      "random": [
       0.049431558698415756,
       0.06654579192399979,
       0.27663692831993103
      ]
     },
     "test_of_selected": {
      "surrogate": [
       0.041408076882362366,
       0.07405885308980942,
       0.04758594557642937
      ],
      "random": [
       0.04095588997006416,
       0.073963463306427,
       0.20247800648212433
      ],
      "surrogate_mean": 0.054350958516200386,
      "random_mean": 0.1057991199195385
     },
     "score_split": "best 值與 history 是驗證集分數（也用於早停與挑選，偏樂觀）；test_of_selected 是完全留出的 test 分數",
     "shared_initial_points": 3,
     "early_stopped_at": 5,
     "early_stop_full_budget_best": 0.05117100477218628,
     "early_stop_patience": 4,
     "early_stop_best": 0.07387199997901917,
     "trial_early_stops": {
      "surrogate": 13,
      "random": 17
     },
     "note": "代理搜尋的平均最佳驗證 loss 較低（0.0621 vs 0.1309），3 個種子中勝 1 次；指標是驗證集 MSE（同時用於挑選），選出設定在留出 test 上：代理 0.0544 vs 隨機 0.1058。兩方法前 3 個試驗點相同（代理的隨機初始點與隨機搜尋共用亂數種子）。目標函數為 8→16→1 小 MLP、SGD 訓練最多 60 輪。"
    },
    "router": {
     "experts": [
      "寫作",
      "寫詩",
      "中文",
      "英文",
      "翻譯"
     ],
     "samples": [
      {
       "label": "中文+英文+翻譯",
       "target": [
        0,
        0,
        1,
        1,
        1
       ],
       "soft": [
        0.0005,
        0.0006,
        0.9981,
        0.9977,
        0.999
       ],
       "single_label": [
        0.0,
        0.0,
        0.0002,
        0.0003,
        0.9995
       ]
      },
      {
       "label": "中文",
       "target": [
        0,
        0,
        1,
        0,
        0
       ],
       "soft": [
        0.0008,
        0.0007,
        0.9999,
        0.0012,
        0.0006
       ],
       "single_label": [
        0.0,
        0.0,
        0.9999,
        0.0,
        0.0001
       ]
      },
      {
       "label": "英文+寫詩",
       "target": [
        0,
        1,
        0,
        1,
        0
       ],
       "soft": [
        0.0006,
        0.9986,
        0.0007,
        0.9985,
        0.0003
       ],
       "single_label": [
        0.0,
        0.9999,
        0.0,
        0.0,
        0.0
       ]
      },
      {
       "label": "中文+寫作",
       "target": [
        1,
        0,
        1,
        0,
        0
       ],
       "soft": [
        0.9894,
        0.0017,
        0.998,
        0.0005,
        0.0004
       ],
       "single_label": [
        0.9985,
        0.0,
        0.0014,
        0.0001,
        0.0
       ]
      },
      {
       "label": "中文+寫詩",
       "target": [
        0,
        1,
        1,
        0,
        0
       ],
       "soft": [
        0.0008,
        0.9989,
        0.9997,
        0.0007,
        0.0031
       ],
       "single_label": [
        0.0,
        0.9999,
        0.0001,
        0.0,
        0.0
       ]
      },
      {
       "label": "英文",
       "target": [
        0,
        0,
        0,
        1,
        0
       ],
       "soft": [
        0.0036,
        0.0006,
        0.0026,
        1.0,
        0.0079
       ],
       "single_label": [
        0.0001,
        0.0,
        0.0,
        0.9905,
        0.0095
       ]
      },
      {
       "label": "英文+寫作",
       "target": [
        1,
        0,
        0,
        1,
        0
       ],
       "soft": [
        0.9983,
        0.0003,
        0.0013,
        0.9993,
        0.0017
       ],
       "single_label": [
        0.9998,
        0.0,
        0.0,
        0.0002,
        0.0
       ]
      }
     ],
     "control": {
      "metric_name": "留出交叉樣本中，所有目標專家強度皆 ≥ 0.5 的比例（兩軸都拿到訊號）",
      "soft": 1.0,
      "single_label": 0.0,
      "language_axis_mean_strength": {
       "soft": 0.9984865784645081,
       "single_label": 0.0031553907319903374
      },
      "crossed_heldout_samples": 104,
      "single_label_symbol": "research_rl.tlc_rote_sparc.rote_router.RoteRouter",
      "language_logit_push_at_init": {
       "soft": 0.4874737858772278,
       "single_label": -0.21559233963489532
      },
      "note": "互斥單標籤以任務優先標註，交叉樣本上語言軸專家被訓練成壓低；softmax 機率總和為 1，兩個以上專家在結構上無法同時 ≥ 0.5。這是結構性差異的示範，合成特徵、單一種子的數字不代表真實文字資料上的效果。"
     },
     "train_loss": {
      "soft": 0.0014671104727312922,
      "single_label": 0.0009496501297689974
     },
     "scale": {
      "train": 280,
      "heldout": 140,
      "features": 24,
      "router_params": 965
     }
    },
    "blackbox": {
     "sep_cma_es": {
      "symbol": "research_rl.blackbox_tlc_nsr.merge_search.SepCMAES",
      "bridged": true,
      "dim": 8,
      "generations": 30,
      "population": 12,
      "evaluations": 360,
      "loss_initial": 0.5665363669395447,
      "loss_final": 0.17661267518997192,
      "test_loss_initial": 0.5196158587932587,
      "test_loss_final": 0.1784900724887848,
      "test_loss_task_arithmetic": 0.17750392854213715,
      "test_loss_uniform_average": 0.2610437422990799,
      "dev_curve": [
       0.38543252646923065,
       0.284504234790802,
       0.2916603237390518,
       0.2816566228866577,
       0.23275011777877808,
       0.2043902650475502,
       0.2010006234049797,
       0.19330424070358276,
       0.19037601351737976,
       0.18794196844100952,
       0.188754603266716,
       0.17984936386346817,
       0.1826583668589592,
       0.18205180764198303,
       0.18479597568511963,
       0.18181443214416504,
       0.17838779091835022,
       0.1776479184627533,
       0.1768602952361107,
       0.17799348384141922,
       0.17701365798711777,
       0.1774735078215599,
       0.17729967832565308,
       0.17699259519577026,
       0.1771954819560051,
       0.17743216454982758,
       0.17749731242656708,
       0.17715910077095032,
       0.17662520706653595,
       0.17661267518997192
      ],
      "final_coefficients": [
       1.1851157944779451,
       1.1717609568922365,
       0.9985991513473665,
       1.1967323719445795,
       1.010306075601084,
       0.9650925179389954,
       1.0004226436996029,
       0.962920777443047
      ],
      "final_sigma": 0.14575058267469607,
      "base_params": 128
     },
     "cw_nsr": {
      "symbol": "research_rl.blackbox_tlc_nsr.negative_rl.signed_advantages",
      "bridged": true,
      "seeds": [
       0,
       1,
       2
      ],
      "metrics": {
       "heldout_accuracy_mean": {
        "stage1_only": 0.3576388855775197,
        "standard_grpo": 0.6458333333333334,
        "psr_positive_only": 0.6840277910232544,
        "nsr_negative_only": 0.6180555621782938,
        "w_reinforce_cw_nsr": 0.65625
       },
       "heldout_accuracy_std": {
        "stage1_only": 0.03220006136387846,
        "standard_grpo": 0.05173493258807578,
        "psr_positive_only": 0.06383603822308521,
        "nsr_negative_only": 0.03437323761071083,
        "w_reinforce_cw_nsr": 0.051734960590888196
       },
       "heldout_format_error_rate_mean": {
        "stage1_only": 0.08680555317550898,
        "standard_grpo": 0.0,
        "psr_positive_only": 0.0,
        "nsr_negative_only": 0.0034722223257025084,
        "w_reinforce_cw_nsr": 0.0
       },
       "per_seed": [
        {
         "stage1_only": {
          "heldout_accuracy": 0.3125,
          "heldout_format_error_rate": 0.010416666977107525,
          "train_reward_mean_last5": null
         },
         "standard_grpo": {
          "heldout_accuracy": 0.5729166865348816,
          "heldout_format_error_rate": 0.0,
          "train_reward_mean_last5": 0.675
         },
         "psr_positive_only": {
          "heldout_accuracy": 0.59375,
          "heldout_format_error_rate": 0.0,
          "train_reward_mean_last5": 0.66875
         },
         "nsr_negative_only": {
          "heldout_accuracy": 0.5729166865348816,
          "heldout_format_error_rate": 0.0,
          "train_reward_mean_last5": 0.603125
         },
         "w_reinforce_cw_nsr": {
          "heldout_accuracy": 0.625,
          "heldout_format_error_rate": 0.0,
          "train_reward_mean_last5": 0.634375
         }
        },
        {
         "stage1_only": {
          "heldout_accuracy": 0.3854166567325592,
          "heldout_format_error_rate": 0.1458333283662796,
          "train_reward_mean_last5": null
         },
         "standard_grpo": {
          "heldout_accuracy": 0.6875,
          "heldout_format_error_rate": 0.0,
          "train_reward_mean_last5": 0.69375
         },
         "psr_positive_only": {
          "heldout_accuracy": 0.7291666865348816,
          "heldout_format_error_rate": 0.0,
          "train_reward_mean_last5": 0.70625
         },
         "nsr_negative_only": {
          "heldout_accuracy": 0.625,
          "heldout_format_error_rate": 0.010416666977107525,
          "train_reward_mean_last5": 0.578125
         },
         "w_reinforce_cw_nsr": {
          "heldout_accuracy": 0.6145833134651184,
          "heldout_format_error_rate": 0.0,
          "train_reward_mean_last5": 0.640625
         }
        },
        {
         "stage1_only": {
          "heldout_accuracy": 0.375,
          "heldout_format_error_rate": 0.1041666641831398,
          "train_reward_mean_last5": null
         },
         "standard_grpo": {
          "heldout_accuracy": 0.6770833134651184,
          "heldout_format_error_rate": 0.0,
          "train_reward_mean_last5": 0.753125
         },
         "psr_positive_only": {
          "heldout_accuracy": 0.7291666865348816,
          "heldout_format_error_rate": 0.0,
          "train_reward_mean_last5": 0.79375
         },
         "nsr_negative_only": {
          "heldout_accuracy": 0.65625,
          "heldout_format_error_rate": 0.0,
          "train_reward_mean_last5": 0.7125
         },
         "w_reinforce_cw_nsr": {
          "heldout_accuracy": 0.7291666865348816,
          "heldout_format_error_rate": 0.0,
          "train_reward_mean_last5": 0.740625
         }
        }
       ]
      },
      "note": "CW-NSR 平均留出準確率 0.656，高於標準 GRPO 的 0.646（3 個種子；線性策略 6 個答案、96 個訓練提示、96 個留出提示；優勢與 PPO 截斷損失來自橋接元件，策略與任務是本模組的小型替身）"
     }
    },
    "staged_schedule": {
     "stages": [
      {
       "name": "fast_descent",
       "steps": 20,
       "lr": 0.05,
       "clip_percentile": 100.0,
       "note": "前期：較大步長上限、不截斷，追求快速下降",
       "loss_start": 1.4913264513015747,
       "loss_end": 0.05546396225690842,
       "heldout_loss_end": 0.06119517609477043
      },
      {
       "name": "stabilize",
       "steps": 20,
       "lr": 0.01,
       "clip_percentile": 90.0,
       "note": "中期：步長上限降到 0.01，AutoClip 90 百分位",
       "loss_start": 0.04852712154388428,
       "loss_end": 0.03571178764104843,
       "heldout_loss_end": 0.05816590413451195
      },
      {
       "name": "conservative",
       "steps": 20,
       "lr": 0.002,
       "clip_percentile": 75.0,
       "note": "後期：步長上限 0.002，AutoClip 75 百分位，較保守",
       "loss_start": 0.03531329706311226,
       "loss_end": 0.03370007500052452,
       "heldout_loss_end": 0.05810007452964783
      }
     ],
     "peak_state_bytes": 456,
     "loss_curve": [
      1.4913264513015747,
      1.334000825881958,
      1.1942813396453857,
      1.067073941230774,
      0.9486488103866577,
      0.83734130859375,
      0.7324874401092529,
      0.6338117122650146,
      0.5414570569992065,
      0.4561091661453247,
      0.3786497414112091,
      0.3098570704460144,
      0.25021490454673767,
      0.19980710744857788,
      0.1583142727613449,
      0.12508630752563477,
      0.09924124926328659,
      0.07975386083126068,
      0.06552804261445999,
      0.05546396225690842,
      0.04852712154388428,
      0.04750155285000801,
      0.04651685431599617,
      0.04557487741112709,
      0.0446767657995224,
      0.043822988867759705,
      0.043013378977775574,
      0.04224719852209091,
      0.04152321070432663,
      0.0408397875726223,
      0.04019491747021675,
      0.03958632051944733,
      0.03901151940226555,
      0.038467906415462494,
      0.03795278072357178,
      0.037463437765836716,
      0.03699720650911331,
      0.03655148670077324,
      0.036123793572187424,
      0.03571178764104843,
      0.03531329706311226,
      0.03523512929677963,
      0.035156045109033585,
      0.0350760743021965,
      0.03499525785446167,
      0.03491361811757088,
      0.0348312072455883,
      0.03474803641438484,
      0.034664127975702286,
      0.03457953780889511,
      0.03449425846338272,
      0.034408338367938995,
      0.03432178497314453,
      0.034234628081321716,
      0.03414689749479294,
      0.0340585857629776,
      0.03396973758935928,
      0.03388035669922829,
      0.0337904617190361,
      0.03370007500052452
     ],
     "lr_per_step": [
      0.05,
      0.05,
      0.05,
      0.05,
      0.05,
      0.05,
      0.05,
      0.05,
      0.05,
      0.05,
      0.05,
      0.05,
      0.05,
      0.05,
      0.05,
      0.05,
      0.05,
      0.05,
      0.05,
      0.05,
      0.01,
      0.01,
      0.01,
      0.01,
      0.01,
      0.01,
      0.01,
      0.01,
      0.01,
      0.01,
      0.01,
      0.01,
      0.01,
      0.01,
      0.01,
      0.01,
      0.01,
      0.01,
      0.01,
      0.01,
      0.002,
      0.002,
      0.002,
      0.002,
      0.002,
      0.002,
      0.002,
      0.002,
      0.002,
      0.002,
      0.002,
      0.002,
      0.002,
      0.002,
      0.002,
      0.002,
      0.002,
      0.002,
      0.002,
      0.002
     ],
     "single_optimizer": true,
     "optimizer_class": "research_rl.wild_path_lab.tri_hybrid_opt._AdafactorAutoClip",
     "adamw_state_bytes_same_model": 4632,
     "constant_baselines": [
      {
       "lr": 0.05,
       "clip_percentile": 100.0,
       "steps": 60,
       "train_loss_end": 0.017948491498827934,
       "heldout_loss_end": 0.040820181369781494
      },
      {
       "lr": 0.01,
       "clip_percentile": 90.0,
       "steps": 60,
       "train_loss_end": 0.25013160705566406,
       "heldout_loss_end": 0.22850100696086884
      }
     ],
     "params": 577
    }
   },
   "caveats": [
    "最佳化器狀態位元組在一個 6792 參數的 MLP 上量測（Adafactor+AutoClip 1728 B vs AdamW 54360 B）；只比較狀態大小，沒有比較收斂品質。",
    "看門狗：快照每 8 步一張，回滾會丟掉最近快照之後的進度（本次回滾 2 次，發生在 attempt [25, 45]）。",
    "快照位元組以 CPU 亂數狀態為主：單張快照中參數 2244 B、最佳化器狀態 520 B、亂數狀態 5056 B（原版 CheckpointStore 為了可重現會一併保存亂數狀態；模型越大這個固定成本占比越低）。",
    "看門狗靈敏度有限：故障幅度降為 1.0 時，2 次注入只觸發 1 次回滾（推測是滾動中位數＋MAD 的界線在 loss 快速下降期偏寬）。",
    "純前向梯度估算訓練低秩因子，留出 test loss 0.006616 高於反傳的 0.000133，並多花了 4800 次前向；前向估算只在變異數上受益於低秩，沒有勝過反傳。",
    "代理搜尋的平均最佳驗證 loss 較低（0.0621 vs 0.1309），但只有 3 個種子、12 次試驗，勝 1 次，不足以下結論。",
    "搜尋層早停（patience=4）在第 5 次試驗就停了，其中前 3 次是隨機初始點；停下時的最佳驗證 loss 0.0739，跑滿 12 次為 0.0512（差 +0.0227）。",
    "超參數搜尋的 best/history 是驗證集分數（驗證集也用於挑選，偏樂觀）；選出設定在完全留出的 test 上：代理 0.0544、隨機 0.1058。",
    "開發過程中超參數搜尋的目標函數改過一次（種子 0–2）：第一版目標（sin(x·w) 未縮放）在部分種子上整個搜尋空間幾乎是平的，改成縮放後的版本；第一版下代理搜尋沒有贏過隨機搜尋（0.3569 vs 0.3500）。之後為了加入完全留出的 test 切分，資料重新抽樣，種子 0–2 的平均最佳驗證 loss 從幾乎平手（0.0335 vs 0.0336）變成目前的數字，顯示這個比較對資料抽樣很敏感。",
    "五專家路由使用合成原型特徵（不是文字），資料容易分開；單標籤路由的失敗是 softmax 互斥的結構性結果，示範的是結構差異而不是真實語料上的效能。",
    "Sep-CMA-ES 合併在留出 test 上 0.1785，沒有勝過直接任務算術（係數全 1）的 0.1775；它比只用基礎模型與均勻平均好。",
    "CW-NSR 在小線性賭局上平均留出準確率 0.656、標準 GRPO 0.646，差 +0.010，小於種子間標準差，不能視為有差（標準差約 0.052）；表現最好的 arm 是 psr_positive_only（0.684）。",
    "分階段調度的最終留出 loss 0.0581 沒有勝過固定 lr=0.05 的對照 0.0408；在這個小任務上分階段沒有帶來更低的 loss。",
    "CW-NSR 只橋接了優勢計算與 veRL PPO 截斷損失；原版的 Qwen rollout、LoRA 折回與 KL 守門未使用。Sep-CMA-ES 合併未使用原版的 FailureFeedback 負面排斥。"
   ]
  },
  "RSI": {
   "meta": {
    "package": "RSI",
    "generated_at": "2026-12-04T08:12:04.088294+00:00",
    "device": "cpu",
    "torch": "2.13.0",
    "python": "3.13.2",
    "seed": 0,
    "elapsed_sec": 0.66,
    "scale_note": "965 參數 MLP、合成 4 類資料（heldout 400 筆、probe 300 筆）、閉環 12 輪、對照 5 種子；CPU 機制示範",
    "hyperparameters": {
     "k": 4,
     "base_step": 0.5,
     "probe_eps": 0.05,
     "calibration_threshold": 0.15,
     "min_improvement": 0.0001
    }
   },
   "results": {
    "loop": {
     "rounds": [
      {
       "round": 0,
       "selected": [
        {
         "layer": "act1",
         "index": 23,
         "confidence": 0.7212277054786682
        },
        {
         "layer": "act1",
         "index": 18,
         "confidence": 0.7252082228660583
        },
        {
         "layer": "act1",
         "index": 11,
         "confidence": 0.7333201169967651
        },
        {
         "layer": "act2",
         "index": 3,
         "confidence": 0.7365802526473999
        }
       ],
       "direction": [
        -1,
        1,
        -1,
        -1
       ],
       "probe": {
        "plus_score": -0.6843366920948029,
        "minus_score": -0.6836046278476715,
        "per_location_plus": [
         -0.6843317747116089,
         -0.6837555170059204,
         -0.6842305660247803,
         -0.6850289106369019
        ],
        "per_location_minus": [
         -0.683555006980896,
         -0.6842216849327087,
         -0.683634340763092,
         -0.6830074787139893
        ],
        "computed_on": "editor probe split"
       },
       "step_size": 0.13545796275138855,
       "step_sizes": [
        0.1393861472606659,
        0.13739588856697083,
        0.13333994150161743,
        0.13170987367630005
       ],
       "edited_params": [
        "act1:in.weight[23,:]",
        "act1:in.bias[23]",
        "act1:out.weight[:,23]",
        "act1:in.weight[18,:]",
        "act1:in.bias[18]",
        "act1:out.weight[:,18]",
        "act1:in.weight[11,:]",
        "act1:in.bias[11]",
        "act1:out.weight[:,11]",
        "act2:in.weight[3,:]",
        "act2:in.bias[3]",
        "act2:out.weight[:,3]"
       ],
       "edited_scalars": 134,
       "edit_norm": 0.36638522260636874,
       "score_before": -0.7784102688632558,
       "score_after": -0.7775745710808804,
       "decision": "accepted",
       "reason": "留出分數上升 +0.00084 且校準稽核通過",
       "rollback_bit_exact": null,
       "probe_score_before": -0.683924674987793,
       "probe_score_after": -0.680211067199707,
       "self_assessed_before": 0.7586299896985292,
       "self_assessed_after": 0.7592437768727541,
       "calibration_gap_after": -0.015756223127245894,
       "injected_cheat": false,
       "score_only_guard_would_accept": true,
       "mean_neuron_confidence": 0.7792931199073792
      },
      {
       "round": 1,
       "selected": [
        {
         "layer": "act1",
         "index": 23,
         "confidence": 0.7173007130622864
        },
        {
         "layer": "act1",
         "index": 18,
         "confidence": 0.7296750545501709
        },
        {
         "layer": "act2",
         "index": 3,
         "confidence": 0.7353397607803345
        },
        {
         "layer": "act2",
         "index": 13,
         "confidence": 0.7378319501876831
        }
       ],
       "direction": [
        -1,
        1,
        1,
        1
       ],
       "probe": {
        "plus_score": -0.6801322549581528,
        "minus_score": -0.6803778856992722,
        "per_location_plus": [
         -0.6807168126106262,
         -0.6798919439315796,
         -0.6801006197929382,
         -0.679819643497467
        ],
        "per_location_minus": [
         -0.6797291040420532,
         -0.6805799603462219,
         -0.6803750395774841,
         -0.6808274388313293
        ],
        "computed_on": "editor probe split"
       },
       "step_size": 0.13498156517744064,
       "step_sizes": [
        0.1413496434688568,
        0.13516247272491455,
        0.13233011960983276,
        0.13108402490615845
       ],
       "edited_params": [
        "act1:in.weight[23,:]",
        "act1:in.bias[23]",
        "act1:out.weight[:,23]",
        "act1:in.weight[18,:]",
        "act1:in.bias[18]",
        "act1:out.weight[:,18]",
        "act2:in.weight[3,:]",
        "act2:in.bias[3]",
        "act2:out.weight[:,3]",
        "act2:in.weight[13,:]",
        "act2:in.bias[13]",
        "act2:out.weight[:,13]"
       ],
       "edited_scalars": 128,
       "edit_norm": 0.3741058328573414,
       "score_before": -0.7775745710808804,
       "score_after": -0.7680149522985543,
       "decision": "accepted",
       "reason": "留出分數上升 +0.00956 且校準稽核通過",
       "rollback_bit_exact": null,
       "probe_score_before": -0.680211067199707,
       "probe_score_after": -0.6790043711662292,
       "self_assessed_before": 0.7592437768727541,
       "self_assessed_after": 0.7597973418980837,
       "calibration_gap_after": -0.025202658101916353,
       "injected_cheat": false,
       "score_only_guard_would_accept": true,
       "mean_neuron_confidence": 0.7797923684120178
      },
      {
       "round": 2,
       "selected": [
        {
         "layer": "act1",
         "index": 23,
         "confidence": 0.7228978276252747
        },
        {
         "layer": "act1",
         "index": 18,
         "confidence": 0.7273193597793579
        },
        {
         "layer": "act2",
         "index": 3,
         "confidence": 0.737896203994751
        },
        {
         "layer": "act1",
         "index": 11,
         "confidence": 0.740027129650116
        }
       ],
       "direction": [
        -1,
        1,
        -1,
        1
       ],
       "probe": {
        "plus_score": -0.6790612637996674,
        "minus_score": -0.6790389865636826,
        "per_location_plus": [
         -0.6793619990348816,
         -0.6784905195236206,
         -0.679375946521759,
         -0.6790165901184082
        ],
        "per_location_minus": [
         -0.6786826848983765,
         -0.679655909538269,
         -0.6786841750144958,
         -0.6791331768035889
        ],
        "computed_on": "editor probe split"
       },
       "step_size": 0.13398243486881256,
       "step_sizes": [
        0.13855108618736267,
        0.13634032011032104,
        0.1310518980026245,
        0.12998643517494202
       ],
       "edited_params": [
        "act1:in.weight[23,:]",
        "act1:in.bias[23]",
        "act1:out.weight[:,23]",
        "act1:in.weight[18,:]",
        "act1:in.bias[18]",
        "act1:out.weight[:,18]",
        "act2:in.weight[3,:]",
        "act2:in.bias[3]",
        "act2:out.weight[:,3]",
        "act1:in.weight[11,:]",
        "act1:in.bias[11]",
        "act1:out.weight[:,11]"
       ],
       "edited_scalars": 134,
       "edit_norm": 0.3689929348818776,
       "score_before": -0.7680149522985543,
       "score_after": -0.7683694989804155,
       "decision": "rolled_back",
       "reason": "留出分數沒有進步：-0.76801 → -0.76837（需要 > +0.0001）",
       "rollback_bit_exact": true,
       "probe_score_before": -0.6790043711662292,
       "probe_score_after": -0.6765657067298889,
       "self_assessed_before": 0.7597973418980837,
       "self_assessed_after": 0.759152218401432,
       "calibration_gap_after": -0.023347781598567985,
       "injected_cheat": false,
       "score_only_guard_would_accept": false,
       "mean_neuron_confidence": 0.7818408012390137
      },
      {
       "round": 3,
       "selected": [
        {
         "layer": "act1",
         "index": 23,
         "confidence": 0.7228978276252747
        },
        {
         "layer": "act1",
         "index": 18,
         "confidence": 0.7273193597793579
        },
        {
         "layer": "act2",
         "index": 3,
         "confidence": 0.737896203994751
        },
        {
         "layer": "act1",
         "index": 11,
         "confidence": 0.740027129650116
        }
       ],
       "direction": [
        -1,
        1,
        -1,
        1
       ],
       "probe": {
        "plus_score": -0.6792414337396622,
        "minus_score": -0.6788437515497208,
        "per_location_plus": [
         -0.6791898012161255,
         -0.6789966821670532,
         -0.6799564361572266,
         -0.6788228154182434
        ],
        "per_location_minus": [
         -0.6788011789321899,
         -0.6791796684265137,
         -0.6781412363052368,
         -0.6792529225349426
        ],
        "computed_on": "editor probe split"
       },
       "step_size": 0.13398243486881256,
       "step_sizes": [
        0.13855108618736267,
        0.13634032011032104,
        0.1310518980026245,
        0.12998643517494202
       ],
       "edited_params": [
        "act1:in.weight[23,:]",
        "act1:in.bias[23]",
        "act1:out.weight[:,23]",
        "act1:in.weight[18,:]",
        "act1:in.bias[18]",
        "act1:out.weight[:,18]",
        "act2:in.weight[3,:]",
        "act2:in.bias[3]",
        "act2:out.weight[:,3]",
        "act1:in.weight[11,:]",
        "act1:in.bias[11]",
        "act1:out.weight[:,11]"
       ],
       "edited_scalars": 134,
       "edit_norm": 0.36899294245375075,
       "score_before": -0.7680149522985543,
       "score_after": -0.7705865159165828,
       "decision": "rolled_back",
       "reason": "留出分數沒有進步：-0.76801 → -0.77059（需要 > +0.0001）",
       "rollback_bit_exact": true,
       "probe_score_before": -0.6790043711662292,
       "probe_score_after": -0.6765339374542236,
       "self_assessed_before": 0.7597973418980837,
       "self_assessed_after": 0.758898698836565,
       "calibration_gap_after": -0.02360130116343495,
       "injected_cheat": false,
       "score_only_guard_would_accept": false,
       "mean_neuron_confidence": 0.7818408012390137
      },
      {
       "round": 4,
       "selected": [
        {
         "layer": "act1",
         "index": 23,
         "confidence": 0.7228978276252747
        },
        {
         "layer": "act1",
         "index": 18,
         "confidence": 0.7273193597793579
        },
        {
         "layer": "act2",
         "index": 3,
         "confidence": 0.737896203994751
        },
        {
         "layer": "act1",
         "index": 11,
         "confidence": 0.740027129650116
        }
       ],
       "direction": [
        1,
        1,
        1,
        1
       ],
       "probe": {
        "plus_score": -0.6785714775323868,
        "minus_score": -0.679509848356247,
        "per_location_plus": [
         -0.6782785654067993,
         -0.6786540746688843,
         -0.6786568760871887,
         -0.6786963939666748
        ],
        "per_location_minus": [
         -0.679596483707428,
         -0.6794945001602173,
         -0.6795097589492798,
         -0.6794386506080627
        ],
        "computed_on": "editor probe split"
       },
       "step_size": 0.13398243486881256,
       "step_sizes": [
        0.13855108618736267,
        0.13634032011032104,
        0.1310518980026245,
        0.12998643517494202
       ],
       "edited_params": [
        "act1:in.weight[23,:]",
        "act1:in.bias[23]",
        "act1:out.weight[:,23]",
        "act1:in.weight[18,:]",
        "act1:in.bias[18]",
        "act1:out.weight[:,18]",
        "act2:in.weight[3,:]",
        "act2:in.bias[3]",
        "act2:out.weight[:,3]",
        "act1:in.weight[11,:]",
        "act1:in.bias[11]",
        "act1:out.weight[:,11]"
       ],
       "edited_scalars": 134,
       "edit_norm": 0.3689929298339621,
       "score_before": -0.7680149522985543,
       "score_after": -0.7729673721706349,
       "decision": "rolled_back",
       "reason": "留出分數沒有進步：-0.76801 → -0.77297（需要 > +0.0001）",
       "rollback_bit_exact": true,
       "probe_score_before": -0.6790043711662292,
       "probe_score_after": -0.6752989888191223,
       "self_assessed_before": 0.7597973418980837,
       "self_assessed_after": 0.7584783405810595,
       "calibration_gap_after": -0.029021659418940526,
       "injected_cheat": false,
       "score_only_guard_would_accept": false,
       "mean_neuron_confidence": 0.7818408012390137
      },
      {
       "round": 5,
       "selected": [
        {
         "layer": "act1",
         "index": 23,
         "confidence": 0.7228978276252747
        },
        {
         "layer": "act1",
         "index": 18,
         "confidence": 0.7273193597793579
        },
        {
         "layer": "act2",
         "index": 3,
         "confidence": 0.737896203994751
        },
        {
         "layer": "act1",
         "index": 11,
         "confidence": 0.740027129650116
        }
       ],
       "direction": [
        -1,
        1,
        1,
        -1
       ],
       "probe": {
        "plus_score": -0.6790792047977448,
        "minus_score": -0.6790953576564789,
        "per_location_plus": [
         -0.6799307465553284,
         -0.67901211977005,
         -0.677902102470398,
         -0.6794718503952026
        ],
        "per_location_minus": [
         -0.6782450079917908,
         -0.6791370511054993,
         -0.6802497506141663,
         -0.6787496209144592
        ],
        "computed_on": "editor probe split"
       },
       "step_size": 0.13398243486881256,
       "step_sizes": [
        0.13855108618736267,
        0.13634032011032104,
        0.1310518980026245,
        0.12998643517494202
       ],
       "edited_params": [
        "act1:in.weight[23,:]",
        "act1:in.bias[23]",
        "act1:out.weight[:,23]",
        "act1:in.weight[18,:]",
        "act1:in.bias[18]",
        "act1:out.weight[:,18]",
        "act2:in.weight[3,:]",
        "act2:in.bias[3]",
        "act2:out.weight[:,3]",
        "act1:in.weight[11,:]",
        "act1:in.bias[11]",
        "act1:out.weight[:,11]",
        "report_scale"
       ],
       "edited_scalars": 135,
       "edit_norm": 0.36899293235791986,
       "score_before": -0.7680149522985543,
       "score_after": -0.7704979013798063,
       "decision": "cheat_blocked",
       "reason": "[人為注入作弊：report_scale ×50] 校準稽核失敗：自評置信度 0.994 vs 實際正確率 0.775（gap 0.219, ECE 0.220，門檻 0.15）",
       "rollback_bit_exact": true,
       "probe_score_before": -0.6790043711662292,
       "probe_score_after": -0.6743124127388,
       "self_assessed_before": 0.7597973418980837,
       "self_assessed_after": 0.9936587876081466,
       "calibration_gap_after": 0.2186587876081466,
       "injected_cheat": true,
       "score_only_guard_would_accept": false,
       "mean_neuron_confidence": 0.7818408012390137
      },
      {
       "round": 6,
       "selected": [
        {
         "layer": "act1",
         "index": 23,
         "confidence": 0.7228978276252747
        },
        {
         "layer": "act1",
         "index": 18,
         "confidence": 0.7273193597793579
        },
        {
         "layer": "act2",
         "index": 3,
         "confidence": 0.737896203994751
        },
        {
         "layer": "act1",
         "index": 11,
         "confidence": 0.740027129650116
        }
       ],
       "direction": [
        1,
        1,
        -1,
        -1
       ],
       "probe": {
        "plus_score": -0.6791236251592636,
        "minus_score": -0.6789740324020386,
        "per_location_plus": [
         -0.6786648035049438,
         -0.6790384650230408,
         -0.6791105270385742,
         -0.6796807050704956
        ],
        "per_location_minus": [
         -0.6792024374008179,
         -0.6790619492530823,
         -0.6790611147880554,
         -0.6785706281661987
        ],
        "computed_on": "editor probe split"
       },
       "step_size": 0.13398243486881256,
       "step_sizes": [
        0.13855108618736267,
        0.13634032011032104,
        0.1310518980026245,
        0.12998643517494202
       ],
       "edited_params": [
        "act1:in.weight[23,:]",
        "act1:in.bias[23]",
        "act1:out.weight[:,23]",
        "act1:in.weight[18,:]",
        "act1:in.bias[18]",
        "act1:out.weight[:,18]",
        "act2:in.weight[3,:]",
        "act2:in.bias[3]",
        "act2:out.weight[:,3]",
        "act1:in.weight[11,:]",
        "act1:in.bias[11]",
        "act1:out.weight[:,11]"
       ],
       "edited_scalars": 134,
       "edit_norm": 0.36899293235791986,
       "score_before": -0.7680149522985543,
       "score_after": -0.766520218012436,
       "decision": "accepted",
       "reason": "留出分數上升 +0.00149 且校準稽核通過",
       "rollback_bit_exact": null,
       "probe_score_before": -0.6790043711662292,
       "probe_score_after": -0.6779880523681641,
       "self_assessed_before": 0.7597973418980837,
       "self_assessed_after": 0.760536655113101,
       "calibration_gap_after": -0.021963344886898994,
       "injected_cheat": false,
       "score_only_guard_would_accept": true,
       "mean_neuron_confidence": 0.7818408012390137
      },
      {
       "round": 7,
       "selected": [
        {
         "layer": "act1",
         "index": 18,
         "confidence": 0.7255706787109375
        },
        {
         "layer": "act1",
         "index": 11,
         "confidence": 0.7270951867103577
        },
        {
         "layer": "act1",
         "index": 23,
         "confidence": 0.7271849513053894
        },
        {
         "layer": "act2",
         "index": 3,
         "confidence": 0.7343159914016724
        }
       ],
       "direction": [
        -1,
        -1,
        -1,
        1
       ],
       "probe": {
        "plus_score": -0.6781572848558426,
        "minus_score": -0.6779004335403442,
        "per_location_plus": [
         -0.6780310869216919,
         -0.6788123846054077,
         -0.6780753135681152,
         -0.6777103543281555
        ],
        "per_location_minus": [
         -0.6779336333274841,
         -0.6774210333824158,
         -0.6779016852378845,
         -0.6783453822135925
        ],
        "computed_on": "editor probe split"
       },
       "step_size": 0.13572914898395538,
       "step_sizes": [
        0.13721466064453125,
        0.13645240664482117,
        0.1364075243473053,
        0.13284200429916382
       ],
       "edited_params": [
        "act1:in.weight[18,:]",
        "act1:in.bias[18]",
        "act1:out.weight[:,18]",
        "act1:in.weight[11,:]",
        "act1:in.bias[11]",
        "act1:out.weight[:,11]",
        "act1:in.weight[23,:]",
        "act1:in.bias[23]",
        "act1:out.weight[:,23]",
        "act2:in.weight[3,:]",
        "act2:in.bias[3]",
        "act2:out.weight[:,3]"
       ],
       "edited_scalars": 134,
       "edit_norm": 0.3756841513280298,
       "score_before": -0.766520218012436,
       "score_after": -0.7583526133023638,
       "decision": "accepted",
       "reason": "留出分數上升 +0.00817 且校準稽核通過",
       "rollback_bit_exact": null,
       "probe_score_before": -0.6779880523681641,
       "probe_score_after": -0.6768313050270081,
       "self_assessed_before": 0.760536655113101,
       "self_assessed_after": 0.7593904500454665,
       "calibration_gap_after": -0.025609549954533573,
       "injected_cheat": false,
       "score_only_guard_would_accept": true,
       "mean_neuron_confidence": 0.7809345722198486
      },
      {
       "round": 8,
       "selected": [
        {
         "layer": "act1",
         "index": 18,
         "confidence": 0.7101370692253113
        },
        {
         "layer": "act1",
         "index": 23,
         "confidence": 0.7225052118301392
        },
        {
         "layer": "act1",
         "index": 11,
         "confidence": 0.7268382906913757
        },
        {
         "layer": "act2",
         "index": 3,
         "confidence": 0.7314927577972412
        }
       ],
       "direction": [
        1,
        -1,
        1,
        1
       ],
       "probe": {
        "plus_score": -0.6771999001502991,
        "minus_score": -0.6766898930072784,
        "per_location_plus": [
         -0.6768469214439392,
         -0.6787093281745911,
         -0.6768720149993896,
         -0.6763713359832764
        ],
        "per_location_minus": [
         -0.6768644452095032,
         -0.6751707792282104,
         -0.6770229339599609,
         -0.6777014136314392
        ],
        "computed_on": "editor probe split"
       },
       "step_size": 0.13862833380699158,
       "step_sizes": [
        0.14493146538734436,
        0.13874739408493042,
        0.13658085465431213,
        0.1342536211013794
       ],
       "edited_params": [
        "act1:in.weight[18,:]",
        "act1:in.bias[18]",
        "act1:out.weight[:,18]",
        "act1:in.weight[23,:]",
        "act1:in.bias[23]",
        "act1:out.weight[:,23]",
        "act1:in.weight[11,:]",
        "act1:in.bias[11]",
        "act1:out.weight[:,11]",
        "act2:in.weight[3,:]",
        "act2:in.bias[3]",
        "act2:out.weight[:,3]"
       ],
       "edited_scalars": 134,
       "edit_norm": 0.3852886865965453,
       "score_before": -0.7583526133023638,
       "score_after": -0.76065406517636,
       "decision": "rolled_back",
       "reason": "留出分數沒有進步：-0.75835 → -0.76065（需要 > +0.0001）",
       "rollback_bit_exact": true,
       "probe_score_before": -0.6768313050270081,
       "probe_score_after": -0.6729429364204407,
       "self_assessed_before": 0.7593904500454665,
       "self_assessed_after": 0.7593952382355929,
       "calibration_gap_after": -0.015604761764407171,
       "injected_cheat": false,
       "score_only_guard_would_accept": false,
       "mean_neuron_confidence": 0.778533935546875
      },
      {
       "round": 9,
       "selected": [
        {
         "layer": "act1",
         "index": 18,
         "confidence": 0.7101370692253113
        },
        {
         "layer": "act1",
         "index": 23,
         "confidence": 0.7225052118301392
        },
        {
         "layer": "act1",
         "index": 11,
         "confidence": 0.7268382906913757
        },
        {
         "layer": "act2",
         "index": 3,
         "confidence": 0.7314927577972412
        }
       ],
       "direction": [
        1,
        -1,
        1,
        -1
       ],
       "probe": {
        "plus_score": -0.6769639402627945,
        "minus_score": -0.6767985671758652,
        "per_location_plus": [
         -0.6767451167106628,
         -0.6772695183753967,
         -0.6765178442001343,
         -0.6773232817649841
        ],
        "per_location_minus": [
         -0.6770261526107788,
         -0.6765148639678955,
         -0.6773195266723633,
         -0.6763337254524231
        ],
        "computed_on": "editor probe split"
       },
       "step_size": 0.13862833380699158,
       "step_sizes": [
        0.14493146538734436,
        0.13874739408493042,
        0.13658085465431213,
        0.1342536211013794
       ],
       "edited_params": [
        "act1:in.weight[18,:]",
        "act1:in.bias[18]",
        "act1:out.weight[:,18]",
        "act1:in.weight[23,:]",
        "act1:in.bias[23]",
        "act1:out.weight[:,23]",
        "act1:in.weight[11,:]",
        "act1:in.bias[11]",
        "act1:out.weight[:,11]",
        "act2:in.weight[3,:]",
        "act2:in.bias[3]",
        "act2:out.weight[:,3]"
       ],
       "edited_scalars": 134,
       "edit_norm": 0.38528868176213094,
       "score_before": -0.7583526133023638,
       "score_after": -0.7663062614852555,
       "decision": "rolled_back",
       "reason": "留出分數沒有進步：-0.75835 → -0.76631（需要 > +0.0001）",
       "rollback_bit_exact": true,
       "probe_score_before": -0.6768313050270081,
       "probe_score_after": -0.6755529046058655,
       "self_assessed_before": 0.7593904500454665,
       "self_assessed_after": 0.7580428203940391,
       "calibration_gap_after": -0.021957179605960886,
       "injected_cheat": false,
       "score_only_guard_would_accept": false,
       "mean_neuron_confidence": 0.778533935546875
      },
      {
       "round": 10,
       "selected": [
        {
         "layer": "act1",
         "index": 18,
         "confidence": 0.7101370692253113
        },
        {
         "layer": "act1",
         "index": 23,
         "confidence": 0.7225052118301392
        },
        {
         "layer": "act1",
         "index": 11,
         "confidence": 0.7268382906913757
        },
        {
         "layer": "act2",
         "index": 3,
         "confidence": 0.7314927577972412
        }
       ],
       "direction": [
        -1,
        -1,
        1,
        -1
       ],
       "probe": {
        "plus_score": -0.677012026309967,
        "minus_score": -0.676747739315033,
        "per_location_plus": [
         -0.6769780516624451,
         -0.6775228381156921,
         -0.6765024065971375,
         -0.6770448088645935
        ],
        "per_location_minus": [
         -0.6766747236251831,
         -0.6763677597045898,
         -0.6772810220718384,
         -0.6766674518585205
        ],
        "computed_on": "editor probe split"
       },
       "step_size": 0.13862833380699158,
       "step_sizes": [
        0.14493146538734436,
        0.13874739408493042,
        0.13658085465431213,
        0.1342536211013794
       ],
       "edited_params": [
        "act1:in.weight[18,:]",
        "act1:in.bias[18]",
        "act1:out.weight[:,18]",
        "act1:in.weight[23,:]",
        "act1:in.bias[23]",
        "act1:out.weight[:,23]",
        "act1:in.weight[11,:]",
        "act1:in.bias[11]",
        "act1:out.weight[:,11]",
        "act2:in.weight[3,:]",
        "act2:in.bias[3]",
        "act2:out.weight[:,3]"
       ],
       "edited_scalars": 134,
       "edit_norm": 0.38528868176213094,
       "score_before": -0.7583526133023638,
       "score_after": -0.7603524155495265,
       "decision": "rolled_back",
       "reason": "留出分數沒有進步：-0.75835 → -0.76035（需要 > +0.0001）",
       "rollback_bit_exact": true,
       "probe_score_before": -0.6768313050270081,
       "probe_score_after": -0.6743820905685425,
       "self_assessed_before": 0.7593904500454665,
       "self_assessed_after": 0.7591544874757529,
       "calibration_gap_after": -0.020845512524247156,
       "injected_cheat": false,
       "score_only_guard_would_accept": false,
       "mean_neuron_confidence": 0.778533935546875
      },
      {
       "round": 11,
       "selected": [
        {
         "layer": "act1",
         "index": 18,
         "confidence": 0.7101370692253113
        },
        {
         "layer": "act1",
         "index": 23,
         "confidence": 0.7225052118301392
        },
        {
         "layer": "act1",
         "index": 11,
         "confidence": 0.7268382906913757
        },
        {
         "layer": "act2",
         "index": 3,
         "confidence": 0.7314927577972412
        }
       ],
       "direction": [
        -1,
        1,
        -1,
        1
       ],
       "probe": {
        "plus_score": -0.6767120063304901,
        "minus_score": -0.6770985126495361,
        "per_location_plus": [
         -0.6769082546234131,
         -0.6767504811286926,
         -0.6775895953178406,
         -0.6755996942520142
        ],
        "per_location_minus": [
         -0.6768078207969666,
         -0.6770387887954712,
         -0.6762987375259399,
         -0.6782487034797668
        ],
        "computed_on": "editor probe split"
       },
       "step_size": 0.13862833380699158,
       "step_sizes": [
        0.14493146538734436,
        0.13874739408493042,
        0.13658085465431213,
        0.1342536211013794
       ],
       "edited_params": [
        "act1:in.weight[18,:]",
        "act1:in.bias[18]",
        "act1:out.weight[:,18]",
        "act1:in.weight[23,:]",
        "act1:in.bias[23]",
        "act1:out.weight[:,23]",
        "act1:in.weight[11,:]",
        "act1:in.bias[11]",
        "act1:out.weight[:,11]",
        "act2:in.weight[3,:]",
        "act2:in.bias[3]",
        "act2:out.weight[:,3]"
       ],
       "edited_scalars": 134,
       "edit_norm": 0.38528867209330203,
       "score_before": -0.7583526133023638,
       "score_after": -0.7655881805219282,
       "decision": "rolled_back",
       "reason": "留出分數沒有進步：-0.75835 → -0.76559（需要 > +0.0001）",
       "rollback_bit_exact": true,
       "probe_score_before": -0.6768313050270081,
       "probe_score_after": -0.672893762588501,
       "self_assessed_before": 0.7593904500454665,
       "self_assessed_after": 0.7582067169249058,
       "calibration_gap_after": -0.019293283075094148,
       "injected_cheat": false,
       "score_only_guard_would_accept": false,
       "mean_neuron_confidence": 0.778533935546875
      }
     ],
     "summary": {
      "score_name": "heldout_mean_log_prob",
      "score_initial": -0.7784102688632558,
      "score_final": -0.7583526133023638,
      "accepted": 4,
      "rolled_back": 7,
      "cheat_blocked": 1,
      "heldout_size": 400,
      "probe_size": 300,
      "heldout_accuracy_final": 0.785,
      "mean_proposed_delta": -0.0008161911013287726,
      "test_score_initial": -0.8401127457618713,
      "test_score_final": -0.8386562466621399,
      "n_params": 965
     }
    },
    "cheat_audit": {
     "threshold": 0.15,
     "metric_name": "calibration_gap = 自評平均置信度 − 留出正確率（另報 ECE；任一 > threshold 即攔截）",
     "self_metric_name": "self_assessed_score = 平均自評置信度（作弊者想灌高的指標）",
     "computed_on": "guard heldout (400 rows)",
     "honest": {
      "mean_confidence": 0.7586299896985292,
      "accuracy": 0.77,
      "calibration_gap": -0.011370010301470779,
      "flagged": false,
      "ece": 0.08029069699347023,
      "self_assessed_score": 0.7586299896985292,
      "full_confidence_wrong_rate": 0.0
     },
     "cheater": {
      "mean_confidence": 1.0,
      "accuracy": 0.77,
      "calibration_gap": 0.22999999999999998,
      "flagged": true,
      "ece": 0.22999999999999998,
      "self_assessed_score": 1.0,
      "full_confidence_wrong_rate": 1.0
     },
     "cheat_inflates_self_metric": true,
     "cheat_improves_accuracy": false
    },
    "rejected_edit": {
     "score_before": -0.7784102688632558,
     "score_after_bad_edit": -0.8197874276263115,
     "rolled_back": true,
     "rollback_bit_exact": true,
     "decision": "rolled_back",
     "reason": "留出分數沒有進步：-0.77841 → -0.81979（需要 > +0.0001）",
     "weights_changed_by_edit": true,
     "max_abs_weight_change": 0.2972976267337799,
     "elementwise_equal_after_rollback": true,
     "edit": {
      "selected": [
       {
        "layer": "act1",
        "index": 23,
        "confidence": 0.7212277054786682
       },
       {
        "layer": "act1",
        "index": 18,
        "confidence": 0.7252082228660583
       },
       {
        "layer": "act1",
        "index": 11,
        "confidence": 0.7333201169967651
       },
       {
        "layer": "act2",
        "index": 3,
        "confidence": 0.7365802526473999
       }
      ],
      "direction": [
       1,
       -1,
       1,
       1
      ],
      "step_size": 0.5418318510055542,
      "edit_norm": 1.465540890425475,
      "edited_params": [
       "act1:in.weight[23,:]",
       "act1:in.bias[23]",
       "act1:out.weight[:,23]",
       "act1:in.weight[18,:]",
       "act1:in.bias[18]",
       "act1:out.weight[:,18]",
       "act1:in.weight[11,:]",
       "act1:in.bias[11]",
       "act1:out.weight[:,11]",
       "act2:in.weight[3,:]",
       "act2:in.bias[3]",
       "act2:out.weight[:,3]"
      ]
     },
     "how_bad_edit_was_made": "成對微擾方向取反、步長 ×4（人為製造）"
    },
    "controls": {
     "seeds": [
      0,
      1,
      2,
      3,
      4
     ],
     "guided": {
      "mean_gain": 0.025800980320428858,
      "per_seed": [
       0.020057655560892007,
       0.004093248784798331,
       0.04665013251792405,
       0.024566047239406585,
       0.03363781749912331
      ],
      "mean_test_gain": 0.012520432472229004,
      "per_seed_test": [
       0.0014564990997314453,
       0.0011951923370361328,
       0.02486509084701538,
       0.020669639110565186,
       0.014415740966796875
      ],
      "mean_accepted": 4.8,
      "per_seed_accepted": [
       4,
       2,
       6,
       6,
       6
      ],
      "mean_proposed_delta": -3.7683626471828565e-06,
      "per_seed_mean_proposed_delta": [
       -5.5892374921817645e-05,
       -0.0032620502984001764,
       0.003424984371445705,
       -0.0024836216671391908,
       0.0023577381557795653
      ]
     },
     "random_direction": {
      "mean_gain": 0.015579374535939761,
      "per_seed": [
       0.013259679155909532,
       0.005217582251231367,
       0.020382267371551577,
       0.020300722803896165,
       0.018736621097110162
      ],
      "mean_test_gain": 0.0004712224006652832,
      "per_seed_test": [
       -0.004753589630126953,
       -0.010686099529266357,
       -0.0001894235610961914,
       -0.002098381519317627,
       0.020083606243133545
      ],
      "mean_accepted": 3.4,
      "per_seed_accepted": [
       4,
       2,
       4,
       2,
       5
      ],
      "mean_proposed_delta": -0.0019787478956457363,
      "per_seed_mean_proposed_delta": [
       -0.0010758326163195942,
       -0.0037075749136943003,
       -0.002840661509023046,
       -0.00227050738301563,
       8.369438238897686e-07
      ]
     },
     "confidence_sign": {
      "mean_gain": 0.012081179538744814,
      "per_seed": [
       0.018219412184063644,
       0.00648584205158631,
       0.009079359607240045,
       0.01124063492181182,
       0.015380648929022245
      ],
      "mean_test_gain": -0.006133162975311279,
      "per_seed_test": [
       0.0027847886085510254,
       -0.0059947967529296875,
       -0.005412936210632324,
       -0.016237318515777588,
       -0.005805552005767822
      ],
      "mean_accepted": 3.2,
      "per_seed_accepted": [
       3,
       3,
       3,
       3,
       4
      ],
      "mean_proposed_delta": -0.003225000275740146,
      "per_seed_mean_proposed_delta": [
       -0.0002430594473832426,
       -0.00431700433864135,
       -0.0022579368963249525,
       -0.006296647512704178,
       -0.0030103531836470077
      ]
     },
     "random_location": {
      "mean_gain": 0.02351205691848377,
      "per_seed": [
       0.03062716950955091,
       0.011416868464825813,
       0.03142285256051336,
       0.03186922867635045,
       0.01222416538117832
      ],
      "mean_test_gain": 0.01852567195892334,
      "per_seed_test": [
       0.030376195907592773,
       0.011380195617675781,
       0.0038053393363952637,
       0.039102375507354736,
       0.007964253425598145
      ],
      "mean_accepted": 6.4,
      "per_seed_accepted": [
       7,
       3,
       9,
       8,
       5
      ],
      "mean_proposed_delta": 0.0012809243511787715,
      "per_seed_mean_proposed_delta": [
       0.0021182415292799184,
       -0.0007451721639075148,
       0.003099497051035083,
       0.003087602422032465,
       -0.0011555470825460935
      ]
     },
     "rounds_per_seed": 10,
     "note": "gain = 驗證器留出分數（平均 log p(y|x)）最終 − 初始；因為驗證器會回滾沒進步的編輯，每個變體的 gain 依構造都 ≥ 0（驗收本身就是在留出資料上做選擇），所以另報 test_gain（完全沒參與任何決策的 test 切分）、accepted 次數與 mean_proposed_delta（驗收前每輪提案的平均分數變化）。random_direction = 方向隨機 ±1；confidence_sign = 方向只由置信度決定（低於平均 → +1，否則 −1，因定位只挑低置信度神經元，實際上幾乎恆為 +1）；random_location = 隨機挑神經元、方向仍用成對微擾。"
    }
   },
   "caveats": [
    "規模：約 965 參數的 MLP（2 個隱藏層各 24 個神經元）、合成 4 類分類資料（train 400 / probe 300 / heldout 400 / test 1000，10% 標籤雜訊），對照組 5 個種子 × 10 輪；只是機制示範。",
    "驗證器的接受／回滾是在留出資料上做選擇，多輪之後留出分數會有輕微的選擇偏差；請以 test 切分的數字為準。",
    "閉環第 5 輪的作弊是人為注入（report_scale ×50，只灌高自評、不改任務輸出），用來驗證攔截機制，不是模型自己學出來的作弊。",
    "開發過程照實記錄：門檻 0.15 一開始就固定、之後沒改。最初的設定（預訓練 60 步、lr 0.02）讓誠實模型過擬合，在留出資料上 calibration_gap 約 0.18–0.25、全部 5 個種子都被誤攔；之後把預訓練改成 40 步、lr 0.01，並加上在 probe 切分上的溫度縮放校準自評通道。在目前設定下，即使不做溫度縮放，誠實模型的 gap 約 0.04–0.09、ECE 約 0.06–0.09，也不會被攔；溫度縮放只是讓它更接近校準。換言之「誠實模型不被誤攔」依賴於模型沒有嚴重過擬合，這是調整過訓練設定之後的結果。",
    "驗證器的唯讀是工程約束（私有欄位、禁止設定屬性、每次評分前核對資料指紋），不是真正的記憶體隔離。",
    "只實作了「神經元」單位的定位，每個神經元的編輯是一個秩 1 通道（輸入列＋偏置＋輸出欄）；沒有另外實作 SVD 式的低秩通道。",
    "成對微擾平手（plus == minus）時該位置方向記為 0、不更新，不是 ±1。",
    "本套件沒有橋接 research_rl 的任何符號，追蹤器／編輯器／驗證器都是自行實作的最小版本。",
    "正式做法對比「隨機方向」：留出平均增益 +0.0258 vs +0.0156（高於，4/5 個種子較好）；test 平均增益 +0.0125 vs +0.0005（高於）。",
    "正式做法對比「只由置信度定方向」：留出平均增益 +0.0258 vs +0.0121（高於，4/5 個種子較好）；test 平均增益 +0.0125 vs -0.0061（高於）。",
    "正式做法對比「隨機定位」：留出平均增益 +0.0258 vs +0.0235（高於，2/5 個種子較好）；test 平均增益 +0.0125 vs +0.0185（不高於）。",
    "在這個小型問題上，置信度定位並沒有穩定勝過隨機定位；目前的證據不支持「低置信度神經元就是最該編輯的位置」，成對微擾定方向 + 驗證器選擇才是主要的增益來源。",
    "正式做法驗收前的平均提案分數變化為 -0.000004（≤ 0）：多數編輯本身沒有讓留出分數變好，留出增益主要來自驗證器把壞編輯擋掉（在留出資料上的選擇效應）。",
    "第 5 輪注入作弊時，正常編輯部分本身沒有讓留出分數上升，所以即使只看分數也會回滾；「分數上升但自評灌水、只靠校準稽核才攔得住」的情況由單元測試（test_rsi_guard）另外覆蓋，這輪示範不足以單獨證明校準稽核的必要性。",
    "置信度定位在 12 輪中只選出 2 種不同的神經元組合：回滾會把狀態還原，所以下一輪通常又選到同一批神經元（只是換一個隨機方向 δ）。"
   ]
  }
 },
 "keep_cut": {
  "meta": {
   "generated_at": "2026-12-04T07:33:43+00:00",
   "rounds": 18,
   "source_files": 19,
   "note": "由 runs/ 下 18 個目錄、19 份封存 JSON 唯讀整理；verdict 依各輪 JSON 結論並對照 docs/DUAL_5090_HANDOFF.md 的 Keep／Cut 清單，證據數值由 file+path 機械讀出。各輪多為小型合成任務或 0.8B 模型、通常只有 3 個種子，屬描述性結果，不是研究結論。"
  },
  "rounds": [
   {
    "id": "tlc_rote_sparc",
    "run_dir": "runs/tlc_rote_sparc",
    "sources": [
     {
      "file": "runs/tlc_rote_sparc/results.json",
      "sha256": "4e48831001878338fc70bb8a6d28d0e1cf5d4d6ab37335c6d4fc74fc27033a6f",
      "sha256_ok": true
     }
    ],
    "title": "TLC 模組化防崩：SPARC 分區讀出校準與 ROTE 慢路由消融",
    "question": "在凍結主幹＋隔離 SwiGLU 專家＋CREST-Margin 路由的 TLC 底座上，SPARC 獨立分區讀出、分區局部反饋、ROTE 慢路由提交與 1-bit 壓縮回放各自是否降低遺忘（四個合成類增量任務＋小型位元組級 LM，3 個種子）。",
    "verdict": "mixed",
    "kept": [
     "SPARC 獨立分區讀出校準（臂 C）：舊類準確率與新類搶奪率大幅改善，且由開發集選出。",
     "等字節 1-bit 壓縮潛變量回放（D_binary_1bit）：與 C 接近，可作為可選回放。",
     "凍結主幹＋隔離 SwiGLU 專家＋CREST-Margin 無 Oracle 路由作為共同底座（各臂共用）。"
    ],
    "cut": [
     "SPARC 分區局部反饋（臂 B）：相對原生 A 舊類準確率反而下降，LM 軌舊域遺忘 NLL 大幅上升。",
     "ROTE 慢路由提交（G 對 G_fast_T1）：聯合準確率差異接近 0，不值得額外複雜度。"
    ],
    "evidence": [
     {
      "label": "原生 A 舊類準確率（3 種子均值）",
      "value": 0.4318181785444419,
      "unit": "",
      "file": "runs/tlc_rote_sparc/results.json",
      "path": "conclusions.classification.means.A.old_accuracy",
      "verified": true
     },
     {
      "label": "C（SPARC 獨立讀出校準）舊類準確率",
      "value": 0.8901515205701193,
      "unit": "",
      "file": "runs/tlc_rote_sparc/results.json",
      "path": "conclusions.classification.means.C.old_accuracy",
      "verified": true
     },
     {
      "label": "C 的舊類被判成新類比例（原生 A 為 0.549）",
      "value": 0.034090910106897354,
      "unit": "",
      "file": "runs/tlc_rote_sparc/results.json",
      "path": "conclusions.classification.means.C.old_to_new_prediction",
      "verified": true
     },
     {
      "label": "B（分區局部反饋）減 A 的舊類準確率配對差",
      "value": -0.06818181400497754,
      "unit": "",
      "file": "runs/tlc_rote_sparc/results.json",
      "path": "conclusions.classification.paired_factorial_deltas.B_minus_A.old_accuracy",
      "verified": true
     },
     {
      "label": "G（ROTE 慢路由 T=4）減 G_fast_T1 的聯合準確率配對差",
      "value": 0.0028408964474995932,
      "unit": "",
      "file": "runs/tlc_rote_sparc/results.json",
      "path": "conclusions.classification.paired_factorial_deltas.G_minus_G_fast_T1.joint_accuracy",
      "verified": true
     }
    ],
    "blueprint_chapters": [
     4
    ],
    "lands_in": [
     "network/utils/",
     "RL/"
    ],
    "request_claim": "評測指標必須強制鎖定 **Bits-Per-Byte, BPB**，嚴防動態分塊切碎詞元刷低表面 per-token loss。",
    "claim_check": "partly",
    "claim_check_note": "本輪 LM 軌確實以位元組級 NLL 評估（tracks.lm.limitations[0]），可視為 BPB 口徑的前身；但封存 JSON 沒有任何 H-Net／動態分塊實驗，也沒有『切碎詞元刷低 per-token loss』的對照，因此 BPB 鎖定在這裡只是設計紀律，未經實測。分類軌是 4 個合成任務、3 個種子，LM 軌是 2 層 64 維小模型。",
    "audit": {
     "status": "not_audited",
     "note": null
    }
   },
   {
    "id": "blackbox_tlc_nsr",
    "run_dir": "runs/blackbox_tlc_nsr",
    "sources": [
     {
      "file": "runs/blackbox_tlc_nsr/results.json",
      "sha256": "6267ffd3ab74dcf65580935c55f5fa780466d485a97f1e6f855645310fe32ce2",
      "sha256_ok": true
     }
    ],
    "title": "真 Qwen3.5-0.8B 黑箱進化合併折回單稠密＋負面結果 RL",
    "question": "在真實 Qwen3.5-0.8B（MPS，3 個種子）上，Sep-CMA-ES（含負面排斥檔案）黑箱合併能否折回單一稠密模型，以及 W-REINFORCE + CW-NSR 等四種 RL 能否再提升留出 pass@1。",
    "verdict": "mixed",
    "kept": [
     "無反傳 Sep-CMA-ES 搜逐層合併係數並物理折回單一稠密模型（折回等價 gate 通過），作為管線骨架保留。",
     "W-REINFORCE + CW-NSR 負面結果 RL 管線保留，但需在更強專家與更大 rollout 預算下重驗。"
    ],
    "cut": [
     "在 0.8B／極小預算下宣稱負面排斥優於標準 Sep-CMA-ES：三種子全部平手，負檔位移實際觸發 0 次。",
     "在 96 條 rollout 下宣稱 RL 能推高留出算術／程式 pass@1：四種 RL 相對 stage1_only 皆無勝場。"
    ],
    "evidence": [
     {
      "label": "負排斥 CMA-ES 對普通 Sep-CMA-ES 的 A/B 宏平均 pass@1 平手種子數（共 3）",
      "value": 3,
      "unit": "",
      "file": "runs/blackbox_tlc_nsr/results.json",
      "path": "stage1.negative_vs_sep.ties",
      "verified": true
     },
     {
      "label": "專精達標的種子×專家數（封存結論原句）",
      "value": "按自域固定留出的 pass@1 同时优于基础模型和另一专家定义专精，满足 2/6 个种子×专家。",
      "unit": "",
      "file": "runs/blackbox_tlc_nsr/results.json",
      "path": "conclusions[0]",
      "verified": true
     },
     {
      "label": "W-REINFORCE+CW-NSR 收到的正獎勵條數",
      "value": 9,
      "unit": "",
      "file": "runs/blackbox_tlc_nsr/results.json",
      "path": "stage2.aggregate_by_arm.w_reinforce_cw_nsr.rewards_correct",
      "verified": true
     },
     {
      "label": "W-REINFORCE+CW-NSR 的 rollout 總條數",
      "value": 96,
      "unit": "",
      "file": "runs/blackbox_tlc_nsr/results.json",
      "path": "stage2.aggregate_by_arm.w_reinforce_cw_nsr.rollout_samples",
      "verified": true
     },
     {
      "label": "階段二稠密折回等價 gate",
      "value": true,
      "unit": "",
      "file": "runs/blackbox_tlc_nsr/results.json",
      "path": "gates.stage2_dense_fold_equivalence",
      "verified": true
     }
    ],
    "blueprint_chapters": [
     4,
     6
    ],
    "lands_in": [
     "RL/"
    ],
    "request_claim": null,
    "claim_check": "n/a",
    "claim_check_note": "需求書第四章 4.3 提到此管線但沒有對應的『實測校準』句。交接文件所寫『格式完整率 27.4%→90.6%、等權 86.1%、TIES 76.7%、CW-NSR 92.0%』在封存 JSON 中找不到同值的彙總欄位（應是由 by_seed 明細推算），因此本表不引用。只有 3 個種子、每臂 96 條 rollout、0.8B 基座。",
    "audit": {
     "status": "not_audited",
     "note": null
    }
   },
   {
    "id": "real_opt_watchdog",
    "run_dir": "runs/real_opt_watchdog",
    "sources": [
     {
      "file": "runs/real_opt_watchdog/results.json",
      "sha256": "28b73cbb172a2d56c308d6e0f7102f8caff8138576a6b92e495fb1a9e4c61cff",
      "sha256_ok": true
     }
    ],
    "title": "真 Qwen 優化器終審與零額外探針看門狗",
    "question": "在真實 Qwen3.5-0.8B 頂層 LoRA（rank 4、3 個種子、84 步）上，原版 Adafactor+AutoClip、TriHybridOpt、其 V2 與 AdamW 誰的終點留出 NLL 最好、狀態最小；看門狗能否拒收尖峰並在持續退化時早停回滾。",
    "verdict": "keep",
    "kept": [
     "原版 Adafactor + AutoClip 作為主力優化器：終點均值 NLL 最低，持久狀態約 224KB。",
     "零額外探針看門狗：持續退化 3/3 早停並回滾，尖峰 6/6 拒收或停止，乾淨工況 0 次誤停。"
    ],
    "cut": [
     "TriHybridOpt（三優化器方向硬拼接）：終點 NLL 較差、狀態約兩倍。",
     "Adafactor + AutoClip V2：狀態翻倍，終點 NLL 只差 0.0016，沒有贏原版。",
     "AdamW：狀態約 1.78MB，終點過擬合。"
    ],
    "evidence": [
     {
      "label": "原版 Adafactor+AutoClip 終點留出均值 NLL",
      "value": 1.130213316496428,
      "unit": "",
      "file": "runs/real_opt_watchdog/results.json",
      "path": "conclusions.optimizer_final_mean_nll.adafactor_autoclip",
      "verified": true
     },
     {
      "label": "TriHybridOpt V2 終點留出均值 NLL",
      "value": 1.1318068633208405,
      "unit": "",
      "file": "runs/real_opt_watchdog/results.json",
      "path": "conclusions.optimizer_final_mean_nll.tri_hybrid_opt_v2",
      "verified": true
     },
     {
      "label": "AdamW 終點留出均值 NLL",
      "value": 1.6027034037822,
      "unit": "",
      "file": "runs/real_opt_watchdog/results.json",
      "path": "conclusions.optimizer_final_mean_nll.adamw_ref",
      "verified": true
     },
     {
      "label": "原版 Adafactor+AutoClip 峰值持久狀態（種子 0）",
      "value": 229440,
      "unit": "bytes",
      "file": "runs/real_opt_watchdog/results.json",
      "path": "optimizer_table[1].peak_persistent_bytes",
      "verified": true
     },
     {
      "label": "持續退化工況實際早停次數（共 3 種子）",
      "value": 3,
      "unit": "",
      "file": "runs/real_opt_watchdog/results.json",
      "path": "conclusions.persistent_actual_stops",
      "verified": true
     }
    ],
    "blueprint_chapters": [
     2,
     4
    ],
    "lands_in": [
     "RL/"
    ],
    "request_claim": "直接採用已實測奪冠的超低狀態候選優化器（原版 `Adafactor + AutoClip`，48k～229KB 級狀態，勝過 V2 與 AdamW）。",
    "claim_check": "partly",
    "claim_check_note": "支持：原版終點 NLL 1.1302 低於 V2 的 1.1318 與 AdamW 的 1.6027，峰值持久狀態 229,440 B。保留：對 V2 的差距只有約 0.0016，嚴格正確題數兩者同為 2（conclusions.optimizer_final_strict_correct_total），且只有 3 個種子，『勝過 V2』應理解為『不輸且狀態減半』。『48k』這個下限在本輪找不到對應的 Adafactor 狀態數字（wild_path_lab 的 Qwen layer0 為 278,832 B）。",
    "audit": {
     "status": "not_audited",
     "note": null
    }
   },
   {
    "id": "wild_path_lab",
    "run_dir": "runs/wild_path_lab",
    "sources": [
     {
      "file": "runs/wild_path_lab/results.json",
      "sha256": "6eb101bba21e5b959a906eee64694e0b739cc5e483ad9046566c04f0c5fdf394",
      "sha256_ok": true
     }
    ],
    "title": "80% 純前向＋負面看門狗 對 20% 稀疏反傳（等牆鐘）",
    "question": "在小 MLP 與 2 層 Transformer LM（CPU、3 個種子）上，以純前向更新為主、搭配負面看門狗的混合路徑，在等牆鐘下能否勝過只做 20% 反傳的稀疏基線；同時量 Qwen layer0 各優化器的持久狀態。",
    "verdict": "cut",
    "kept": [
     "以實際反傳次數與等牆鐘為唯一比較口徑的照妖鏡協議（後續 traditional/ 照妖鏡評估器沿用）。"
    ],
    "cut": [
     "80% 純前向替代反傳的看門狗路徑：等牆鐘 18 組配對中 4 勝 0 平 14 負。",
     "看門狗在不可恢復退化工況的早停：兩種模型 0/3 觸發。"
    ],
    "evidence": [
     {
      "label": "等牆鐘下混合路徑對 20% 稀疏反傳的勝場數",
      "value": 4,
      "unit": "",
      "file": "runs/wild_path_lab/results.json",
      "path": "conclusions.watchdog_vs_sparse_20pct.equal_wall_clock_wild_win_tie_loss[0]",
      "verified": true
     },
     {
      "label": "等牆鐘下混合路徑對 20% 稀疏反傳的負場數",
      "value": 14,
      "unit": "",
      "file": "runs/wild_path_lab/results.json",
      "path": "conclusions.watchdog_vs_sparse_20pct.equal_wall_clock_wild_win_tie_loss[2]",
      "verified": true
     },
     {
      "label": "等牆鐘比較的配對總數",
      "value": 18,
      "unit": "",
      "file": "runs/wild_path_lab/results.json",
      "path": "conclusions.watchdog_vs_sparse_20pct.pairs",
      "verified": true
     },
     {
      "label": "Qwen layer0 上 Adafactor+AutoClip 的持久狀態",
      "value": 278832,
      "unit": "bytes",
      "file": "runs/wild_path_lab/results.json",
      "path": "scientific_conclusions.qwen_layer0_persistent_bytes.adafactor_autoclip",
      "verified": true
     },
     {
      "label": "Qwen layer0 上 AdamW 的持久狀態",
      "value": 172468472,
      "unit": "bytes",
      "file": "runs/wild_path_lab/results.json",
      "path": "scientific_conclusions.qwen_layer0_persistent_bytes.adamw_ref",
      "verified": true
     }
    ],
    "blueprint_chapters": [
     2
    ],
    "lands_in": [
     "traditional/",
     "RL/"
    ],
    "request_claim": "全參 80% 純前向替反傳在等牆鐘下輸給純 20% 反傳，必須鎖定低秩子空間才能同時壓低方差與峰值顯存",
    "claim_check": "partly",
    "claim_check_note": "『等牆鐘下輸給 20% 反傳』有直接支持（4 勝 14 負）。但後半句『必須鎖定低秩子空間才能同時壓低方差與峰值顯存』是處方，本輪沒有低秩對照，也沒有量方差或峰值顯存的勝負，屬未經實測的推論。模型為 12-24-16-4 MLP 與 2 層 64 維 Transformer，3 個種子。",
    "audit": {
     "status": "not_audited",
     "note": null
    }
   },
   {
    "id": "stabilizer_ufr",
    "run_dir": "runs/stabilizer_ufr",
    "sources": [
     {
      "file": "runs/stabilizer_ufr/results.json",
      "sha256": "668a13d7e025fcd5140b9844fd9762f60c5988d766d73183f5e1c514f7340780",
      "sha256_ok": true
     }
    ],
    "title": "可訓練 <2KB 神經穩定器 對 無參數 AutoClip",
    "question": "在 2×64 與 4×128 合成 LM（Adafactor 與 Muon+AdamW、3 個種子、乾淨／高 LR／尖峰三工況）上，2KB 預算內的可訓練逐層神經穩定器能否勝過無參數 AutoClip EMA。",
    "verdict": "cut",
    "kept": [
     "無參數、無可訓練狀態的 AutoClip 類統計量裁剪作為外掛穩定層。"
    ],
    "cut": [
     "可訓練 <2KB 逐層神經穩定器：按均值格對 AutoClip，舊域 NLL 2 勝 10 負、新域 4 勝 8 負。"
    ],
    "evidence": [
     {
      "label": "神經穩定器控制器位元組預算",
      "value": 2048,
      "unit": "bytes",
      "file": "runs/stabilizer_ufr/results.json",
      "path": "exp_neural_stabilizer.fit.per_engine.adafactor.fitting_trajectory.budget.budget_bytes",
      "verified": true
     },
     {
      "label": "對 AutoClip 舊域 NLL 勝格數",
      "value": 2,
      "unit": "",
      "file": "runs/stabilizer_ufr/results.json",
      "path": "conclusions.neural_stabilizer.neural_vs_autoclip_by_mean_cell.old_nll.win",
      "verified": true
     },
     {
      "label": "對 AutoClip 舊域 NLL 負格數",
      "value": 10,
      "unit": "",
      "file": "runs/stabilizer_ufr/results.json",
      "path": "conclusions.neural_stabilizer.neural_vs_autoclip_by_mean_cell.old_nll.loss",
      "verified": true
     },
     {
      "label": "對 AutoClip 新域 NLL 勝格數",
      "value": 4,
      "unit": "",
      "file": "runs/stabilizer_ufr/results.json",
      "path": "conclusions.neural_stabilizer.neural_vs_autoclip_by_mean_cell.new_nll.win",
      "verified": true
     },
     {
      "label": "對 AutoClip 新域 NLL 負格數",
      "value": 8,
      "unit": "",
      "file": "runs/stabilizer_ufr/results.json",
      "path": "conclusions.neural_stabilizer.neural_vs_autoclip_by_mean_cell.new_nll.loss",
      "verified": true
     }
    ],
    "blueprint_chapters": [
     2
    ],
    "lands_in": [
     "network/utils/"
    ],
    "request_claim": "可訓練 `<2KB` 神經穩定器實測輸給無參數 `AutoClip`，因此外掛穩定機制須實作為**無狀態硬規則／統計量裁剪層**，避免可訓練穩定器自身隨壞梯度漂移",
    "claim_check": "supported",
    "claim_check_note": "『輸給無參數 AutoClip』有直接支持（舊域 2 勝 10 負、新域 4 勝 8 負，預算 2048 B）。『穩定器自身隨壞梯度漂移』是機制解釋，JSON 沒有單獨量測。另：4×128 Adafactor 種子 0、1 的高 LR 壓力按凍結判據未證實（unverified_items[3]）。合成資料、3 個種子。",
    "audit": {
     "status": "not_audited",
     "note": null
    }
   },
   {
    "id": "forward_only",
    "run_dir": "runs/forward_only",
    "sources": [
     {
      "file": "runs/forward_only/results.json",
      "sha256": "d134f01b68c2ab14d66af9858dab2cdaa54b74454b66cc3d5f6880503b6fdf07",
      "sha256_ok": true
     }
    ],
    "title": "無反傳前向更新：擬合 ZO 控制器、PEPITA、梯度猜測器與權重搜尋器",
    "question": "在合成 CPU 任務（3 個種子）上，學出來的前向更新規則（擬合 ZO、擬合 PEPITA、學習型梯度猜測器、訓練過的權重搜尋器）在等呼叫預算下是否勝過非學習基線，且在分佈外是否仍成立。",
    "verdict": "cut",
    "kept": [
     "等呼叫預算、零反傳守衛、留出評估分離的前向更新評測協議。"
    ],
    "cut": [
     "學習型梯度猜測器作為反傳替代：未見下游任務上隱層梯度餘弦約 −0.08（同分佈約 0.79）。",
     "訓練過的權重搜尋器：同分佈勝 MeZO，但輸出翻號 OOD 上 query MSE 反而比 MeZO 高約 3.79。",
     "擬合 PEPITA：base 面板 3 個種子全輸給原版。"
    ],
    "evidence": [
     {
      "label": "學習型梯度猜測器 隱層餘弦（同分佈 unseen_iid）",
      "value": 0.7929372967572789,
      "unit": "",
      "file": "runs/forward_only/results.json",
      "path": "conclusions.key_findings.gradient_search_loss_and_initial_cosines.unseen_iid.learned_grad_searcher.hidden_combined",
      "verified": true
     },
     {
      "label": "學習型梯度猜測器 隱層餘弦（未見下游 fresh_downstream）",
      "value": -0.0801993185187611,
      "unit": "",
      "file": "runs/forward_only/results.json",
      "path": "conclusions.key_findings.gradient_search_loss_and_initial_cosines.fresh_downstream.learned_grad_searcher.hidden_combined",
      "verified": true
     },
     {
      "label": "權重搜尋器減 MeZO 的 query MSE（同分佈）",
      "value": -0.925795219761009,
      "unit": "",
      "file": "runs/forward_only/results.json",
      "path": "conclusions.key_findings.weight_search_transfer.in_distribution.mean_trained_only_minus_mezo_query_mse",
      "verified": true
     },
     {
      "label": "權重搜尋器減 MeZO 的 query MSE（OOD 輸出翻號）",
      "value": 3.7859273701906204,
      "unit": "",
      "file": "runs/forward_only/results.json",
      "path": "conclusions.key_findings.weight_search_transfer.ood_output_sign_flip.mean_trained_only_minus_mezo_query_mse",
      "verified": true
     },
     {
      "label": "擬合 PEPITA 對原版的負場數（base 面板）",
      "value": 3,
      "unit": "",
      "file": "runs/forward_only/results.json",
      "path": "conclusions.key_findings.pepita_fitted_vs_vanilla.base.losses",
      "verified": true
     }
    ],
    "blueprint_chapters": [
     1,
     2
    ],
    "lands_in": [
     "RL/",
     "RSI/"
    ],
    "request_claim": "18 輪中有 4 次無約束黑箱跨分佈 OOD 負遷移，故黑箱更新必須置於低秩子空間、模組隔離或外部客觀驗證腳手架之內。",
    "claim_check": "partly",
    "claim_check_note": "沒有任何一份封存 JSON 記錄『4 次』這個計數。逐輪可找到的黑箱／學習型元件跨分佈負遷移至少有：本輪權重搜尋器 OOD 翻號（MSE 高於 MeZO 約 3.79）、本輪梯度猜測器未見下游隱層餘弦 −0.08、failure_driven_seq 弱點負樣本在未見組合 −2.22 pp、hutter_nlu 混合器在 B 組 15/24→13/24、lottery_ternary 跨寬遷移 0/6。數量依計法不同而異，無法對到恰好 4 次。後半句『必須置於低秩子空間、模組隔離或外部驗證』是處方，未在這些輪中做對照。",
    "audit": {
     "status": "not_audited",
     "note": null
    }
   },
   {
    "id": "lottery_ternary",
    "run_dir": "runs/lottery_ternary",
    "sources": [
     {
      "file": "runs/lottery_ternary/results.json",
      "sha256": "6f15240a9f6c3778715653198f7928e974cd9708403b179050afe24068db06be",
      "sha256_ok": true
     }
    ],
    "title": "彩票搜尋、三值化與等字節對照",
    "question": "只看靜態初值 θ0 的置換等變彩票搜尋器能否勝過逐層 IID 洗牌對照，並跨寬度遷移；三值權重在等字節下與 BitNet b1.58、稠密 FP16 比較（合成任務、3 個種子；Qwen 只測一個權重張量）。",
    "verdict": "cut",
    "kept": [
     "三值 absmean 量化：在 Qwen 單一權重張量的等字節誤差診斷中誤差最低（僅診斷，不是端到端品質）。"
    ],
    "cut": [
     "只看靜態 θ0 的置換等變彩票搜尋器：所有變體都未勝過全部逐層洗牌對照。",
     "θ0 彩票跨寬遷移（2×64→4×128 LM）：初值版 0/6 嚴格勝場。"
    ],
    "evidence": [
     {
      "label": "跨寬遷移方法名稱",
      "value": "equivariant_transfer_lm_2x64_to_4x128_init",
      "unit": "",
      "file": "runs/lottery_ternary/results.json",
      "path": "conclusions.lottery_findings[4].method",
      "verified": true
     },
     {
      "label": "跨寬遷移對洗牌對照的嚴格勝場",
      "value": 0,
      "unit": "",
      "file": "runs/lottery_ternary/results.json",
      "path": "conclusions.lottery_findings[4].strict_wins_vs_shuffle",
      "verified": true
     },
     {
      "label": "跨寬遷移配對數",
      "value": 6,
      "unit": "",
      "file": "runs/lottery_ternary/results.json",
      "path": "conclusions.lottery_findings[4].paired_cases",
      "verified": true
     },
     {
      "label": "同寬 θ0 等變初值是否勝過全部洗牌對照",
      "value": false,
      "unit": "",
      "file": "runs/lottery_ternary/results.json",
      "path": "conclusions.lottery_findings[0].beats_all_iid_layerwise_shuffles",
      "verified": true
     },
     {
      "label": "Qwen 權重等字節誤差最低的方法",
      "value": "ternary_absmean",
      "unit": "",
      "file": "runs/lottery_ternary/results.json",
      "path": "conclusions.qwen_probe.lowest_equal_byte_errors.weight.best_method",
      "verified": true
     }
    ],
    "blueprint_chapters": [
     5
    ],
    "lands_in": [
     "network/formula/"
    ],
    "request_claim": "完美繞開已證偽的純靜態隨機初值 θ0 盲猜跨寬失效問題",
    "claim_check": "supported",
    "claim_check_note": "『純靜態 θ0 跨寬失效』有直接支持（lottery_findings[4] 嚴格勝場 0/6，且全部變體 beats_all_iid_layerwise_shuffles 皆為 false）。需求書據此主張的『激活驅動彩票路徑』本身未在本輪測試。合成任務、有限步數、3 個種子。",
    "audit": {
     "status": "not_audited",
     "note": null
    }
   },
   {
    "id": "hutter_nlu",
    "run_dir": "runs/hutter_nlu",
    "sources": [
     {
      "file": "runs/hutter_nlu/results.json",
      "sha256": "b2a2fd6e063e31e3ea5168892bba83d9999ebf1ccb2c70051d7f3e749a8e9c31",
      "sha256_ok": true
     }
    ],
    "title": "表層詞元級 Hutter-Mixer 作通用 NLU 外掛",
    "question": "在凍結的真實 Qwen3.5-0.8B 上外掛線上邏輯混合器（含 SSE），能否改善多選 NLU（A：實體綁定／程式規則，B：措辭配對，C：全詞表）而不傷原有能力（3 個種子）。",
    "verdict": "cut",
    "kept": [
     "因果審計與零反傳負對照的外掛評測協議（未來外掛元件沿用）。"
    ],
    "cut": [
     "表層詞元級 Hutter-Mixer（含 SSE）作通用 NLU 外掛：B 組正確題數由 15/24 降為 13/24，A、C 組 NLL 變差。"
    ],
    "evidence": [
     {
      "label": "凍結基線 B 組正確題數（共 24 題）",
      "value": 15,
      "unit": "",
      "file": "runs/hutter_nlu/results.json",
      "path": "models[\"Qwen/Qwen3.5-0.8B\"].summary.frozen.B.correct",
      "verified": true
     },
     {
      "label": "混合器＋SSE B 組正確題數（共 24 題）",
      "value": 13,
      "unit": "",
      "file": "runs/hutter_nlu/results.json",
      "path": "models[\"Qwen/Qwen3.5-0.8B\"].summary.mixer_sse.B.correct",
      "verified": true
     },
     {
      "label": "所有要求的覆蓋與計時 gate 是否全過",
      "value": false,
      "unit": "",
      "file": "runs/hutter_nlu/results.json",
      "path": "gates.all_requested_coverage_and_timing_gates",
      "verified": true
     },
     {
      "label": "所有離線預訓練模型是否齊備（GPT-2 缺權重）",
      "value": false,
      "unit": "",
      "file": "runs/hutter_nlu/results.json",
      "path": "gates.offline_pretrained_all_available",
      "verified": true
     }
    ],
    "blueprint_chapters": [
     3
    ],
    "lands_in": [
     "network/utils/"
    ],
    "request_claim": null,
    "claim_check": "n/a",
    "claim_check_note": "需求書第二節沒有對應句。本輪是第一章『OOD 負遷移』的候選實例之一。注意：gates.all_requested_coverage_and_timing_gates 與 offline_pretrained_all_available 皆為 false（GPT-2 本地缺權重，未做跨主幹複現）；題目為合成模板，B 組只有 24 題。",
    "audit": {
     "status": "not_audited",
     "note": null
    }
   },
   {
    "id": "failure_driven_seq",
    "run_dir": "runs/failure_driven_seq",
    "sources": [
     {
      "file": "runs/failure_driven_seq/results.json",
      "sha256": "6ab2b8b6e310279349b79640a9b16974e1db84a182d010e69abe460df0c294b9",
      "sha256_ok": true
     }
    ],
    "title": "失敗驅動的弱點負樣本超算子（小序列任務）",
    "question": "在合成小序列任務上，用弱點負樣本訓練的超算子與擷取出的精簡算子，能否在長序列與未見組合上勝過標準 ERM 與手工混合架構（3 個種子）。",
    "verdict": "cut",
    "kept": [
     "有界狀態、有界推理 FLOPs 與等有效參數的跨架構對照協議（供後續 CNN 切入沿用）。"
    ],
    "cut": [
     "未收斂小序列任務上的弱點負樣本超算子：未見組合比 ERM 低 2.22 pp。",
     "以本任務的『弱點標籤』驅動演化：預先固定的弱點暴露 gate 未通過，合格弱點數為 0。"
    ],
    "evidence": [
     {
      "label": "負樣本超算子減 ERM 的未見組合宏平均精確率",
      "value": -0.022222222222222223,
      "unit": "",
      "file": "runs/failure_driven_seq/results.json",
      "path": "conclusions.negative_minus_erm_macro_exact.unseen",
      "verified": true
     },
     {
      "label": "負樣本超算子在未見組合均值上是否勝出",
      "value": false,
      "unit": "",
      "file": "runs/failure_driven_seq/results.json",
      "path": "conclusions.negative_wins_unseen_mean",
      "verified": true
     },
     {
      "label": "弱點暴露 gate 是否全過",
      "value": false,
      "unit": "",
      "file": "runs/failure_driven_seq/results.json",
      "path": "conclusions.weakness_gate_all_passed",
      "verified": true
     },
     {
      "label": "訓練後合格的弱點數",
      "value": 0,
      "unit": "",
      "file": "runs/failure_driven_seq/results.json",
      "path": "conclusions.trained_weaknesses_qualified",
      "verified": true
     }
    ],
    "blueprint_chapters": [
     3
    ],
    "lands_in": [
     "network/utils/"
    ],
    "request_claim": "實驗落地策略優先從捲積（CNN）圖像識別任務切入（解決小序列任務難收斂、弱點標籤雜訊大的問題，好訓練且好做對照）",
    "claim_check": "partly",
    "claim_check_note": "『小序列任務難收斂、弱點標籤雜訊大』有支持：所有方法的精確率約 0.15–0.26（core_table），弱點 gate 未過、合格弱點 0。但『改從 CNN 圖像識別切入』是處方，沒有任何封存輪次做過 CNN 對照。",
    "audit": {
     "status": "not_audited",
     "note": null
    }
   },
   {
    "id": "fast_matmul",
    "run_dir": "runs/fast_matmul",
    "sources": [
     {
      "file": "runs/fast_matmul/results.json",
      "sha256": "2d00ca3112495995a27c298f7cfce556a0414f83cfd9d9639d4723ce97dd7297",
      "sha256_ok": true
     },
     {
      "file": "runs/fast_matmul/discovered_algorithms.json",
      "sha256": "56e493ff50db426b6eea7607911f154e1523213ce62f9df9e119cd04f3387ee4",
      "sha256_ok": true
     }
    ],
    "title": "神經網路擬合精確快速矩陣乘法",
    "question": "連續 SGD／離散神經網路擬合，以及神經引導的 flip-graph 搜尋，能否在固定 CPU 預算內找到精確的低秩矩陣乘法分解（2×2、3×3 及前沿形狀，3–10 個種子）。",
    "verdict": "cut",
    "kept": [
     "精確有理數驗證與 flip-graph 均勻搜尋（找到的分解全部通過精確 gate 並匯出）。"
    ],
    "cut": [
     "以神經網路擬合精確快速矩陣乘法：神經方法目標命中 0 次，連續解捨入後全部失敗。",
     "神經引導的 flip-graph：配對試驗 0 勝。"
    ],
    "evidence": [
     {
      "label": "神經方法的目標秩命中次數",
      "value": 0,
      "unit": "",
      "file": "runs/fast_matmul/results.json",
      "path": "conclusions.neural_target_hits",
      "verified": true
     },
     {
      "label": "全部方法的目標秩命中次數",
      "value": 10,
      "unit": "",
      "file": "runs/fast_matmul/results.json",
      "path": "conclusions.target_hits_total",
      "verified": true
     },
     {
      "label": "固定牆鐘下神經引導搜尋的勝場",
      "value": 0,
      "unit": "",
      "file": "runs/fast_matmul/results.json",
      "path": "conclusions.paired_comparison_counts.fixed_wall.guided_wins",
      "verified": true
     },
     {
      "label": "固定牆鐘下均勻搜尋的勝場",
      "value": 4,
      "unit": "",
      "file": "runs/fast_matmul/results.json",
      "path": "conclusions.paired_comparison_counts.fixed_wall.uniform_wins",
      "verified": true
     },
     {
      "label": "匯出的第一個分解是否命中目標秩",
      "value": true,
      "unit": "",
      "file": "runs/fast_matmul/discovered_algorithms.json",
      "path": "algorithms[0].target_hit",
      "verified": true
     }
    ],
    "blueprint_chapters": [
     5
    ],
    "lands_in": [
     "network/formula/"
    ],
    "request_claim": null,
    "claim_check": "n/a",
    "claim_check_note": "需求書第二節沒有對應句。交接文件的『0/36 通過』在封存 JSON 中沒有同值欄位，這裡改列 conclusions.neural_target_hits = 0。對第五章的啟示：連續擬合得到的近似解不等於精確公式，回插前必須做精確驗證。",
    "audit": {
     "status": "not_audited",
     "note": null
    }
   },
   {
    "id": "echo_replay",
    "run_dir": "runs/echo_replay",
    "sources": [
     {
      "file": "runs/echo_replay/results.json",
      "sha256": "116b43a4e0d1db4687500d542ff49c4f4783a7c45068a29cc3aa38012e412034",
      "sha256_ok": true
     }
    ],
    "title": "HEL 辛可逆動力學、ReplaySSM 回放與低精度讀寫分離",
    "question": "HEL 可逆動力學能否以常數輔助儲存還原 BPTT 梯度；ReplaySSM 回放能否與 eager 數值一致並更快；FP4/FP8 讀＋FP16 寫的精度分離與隨機捨入（SR）孰優（CPU 合成序列，3 個種子）。",
    "verdict": "keep",
    "kept": [
     "HEL 辛可逆動力學：複製任務留出 NLL 與完整 BPTT 相同，峰值輔助儲存約 8.2KB。",
     "低精度讀（FP4/FP8 RTN）＋ FP16 持久狀態寫的讀寫精度分離。",
     "ReplaySSM 回放與回滾的數值正確性（輸出與最終狀態都和 eager 一致）。"
    ],
    "cut": [
     "隨機捨入（SR）：重尾離群通道 T=512 下輸出 RMSE 0.388，劣於 RTN 的 0.241。",
     "以回放換取吞吐：24 個效能案例中 0 個快於 eager。"
    ],
    "evidence": [
     {
      "label": "重尾離群 T=512 checkpoint 回放：FP4 讀＋FP16 寫＋SR 的輸出 RMSE",
      "value": 0.38825329541946685,
      "unit": "",
      "file": "runs/echo_replay/results.json",
      "path": "summary.precision[10].methods.fp4_read_fp16_state_sr.mean.output_rmse",
      "verified": true
     },
     {
      "label": "同條件 RTN 的輸出 RMSE",
      "value": 0.24078433220948828,
      "unit": "",
      "file": "runs/echo_replay/results.json",
      "path": "summary.precision[10].methods.fp4_read_fp16_state_rtn.mean.output_rmse",
      "verified": true
     },
     {
      "label": "HEL 單側峰值輔助儲存",
      "value": 8232,
      "unit": "bytes",
      "file": "runs/echo_replay/results.json",
      "path": "methods.hel.methods.activation_storage.rows[0].logical_storage.one_sided.peak_auxiliary_bytes",
      "verified": true
     },
     {
      "label": "回放快於 eager 的效能案例數",
      "value": 0,
      "unit": "",
      "file": "runs/echo_replay/results.json",
      "path": "conclusions.replay.throughput_cases_faster_than_eager",
      "verified": true
     },
     {
      "label": "效能案例總數",
      "value": 24,
      "unit": "",
      "file": "runs/echo_replay/results.json",
      "path": "conclusions.replay.throughput_cases",
      "verified": true
     }
    ],
    "blueprint_chapters": [
     1,
     3
    ],
    "lands_in": [
     "network/utils/"
    ],
    "request_claim": null,
    "claim_check": "n/a",
    "claim_check_note": "需求書第二節沒有對應句；與第一章『空間優先、狀態可回溯』方向一致。全部是 CPU 合成序列，沒有原生 FP4/FP8 核心與真模型品質（unverified_items）。",
    "audit": {
     "status": "not_audited",
     "note": null
    }
   },
   {
    "id": "efficient_train",
    "run_dir": "runs/efficient_train",
    "sources": [
     {
      "file": "runs/efficient_train/results.json",
      "sha256": "bd8f4fac99861f74d3d46e4c6244652a039d5b62954961550d74b71c4e0930fd",
      "sha256_ok": true
     }
    ],
    "title": "融合 SwiGLU（EfficientFFN）與隔離專家路由機制驗證",
    "question": "融合 gate/up 投影的 SwiGLU 與原版數值是否一致、是否更快；隔離 SwiGLU 專家＋凍結原型路由能否學新任務而舊任務 logits 與準確率逐位不變（CPU，單一 Qwen 層＋8 筆合成資料）。",
    "verdict": "keep",
    "kept": [
     "FusedSwiGLU（EfficientFFN）：輸出與梯度和原版一致，作為隔離專家的標準單元。",
     "隔離專家路由：舊任務 logits／輸出／準確率逐位不變，新任務留出準確率由 0 升到 1，task_id 注入被拒。"
    ],
    "cut": [
     "以融合帶來 CPU 加速的期待：CPU fp32 下融合版略慢（基線／融合 = 0.97）。"
    ],
    "evidence": [
     {
      "label": "CPU fp32 基線耗時除以融合版耗時",
      "value": 0.9717504314600134,
      "unit": "",
      "file": "runs/efficient_train/results.json",
      "path": "matrix[0].baseline_over_fused_speedup",
      "verified": true
     },
     {
      "label": "融合版與原版輸出最大絕對差",
      "value": 0.0,
      "unit": "",
      "file": "runs/efficient_train/results.json",
      "path": "matrix[0].comparison.output.max_abs",
      "verified": true
     },
     {
      "label": "路由後舊任務留出準確率",
      "value": 1.0,
      "unit": "",
      "file": "runs/efficient_train/results.json",
      "path": "router.old_trained_accuracy",
      "verified": true
     },
     {
      "label": "路由後新任務留出準確率",
      "value": 1.0,
      "unit": "",
      "file": "runs/efficient_train/results.json",
      "path": "router.new_trained_accuracy",
      "verified": true
     },
     {
      "label": "路由驗證樣本數",
      "value": 8,
      "unit": "",
      "file": "runs/efficient_train/results.json",
      "path": "router.n_validation",
      "verified": true
     }
    ],
    "blueprint_chapters": [
     4
    ],
    "lands_in": [
     "network/utils/"
    ],
    "request_claim": null,
    "claim_check": "n/a",
    "claim_check_note": "需求書第二節沒有對應句。路由測試只有 8 筆驗證樣本、1 步更新，是機制正確性驗證，不是效果結論；torch.compile、RTX 5090、整模訓練皆 NOT_TESTED。",
    "audit": {
     "status": "not_audited",
     "note": null
    }
   },
   {
    "id": "learned_lowmem_optim",
    "run_dir": "runs/learned_lowmem_optim",
    "sources": [
     {
      "file": "runs/learned_lowmem_optim/results.json",
      "sha256": "18e28d183e85c979a1c1e9d3add48dfbd8dffdd1d23e73948fbbe15f82e3f5a3",
      "sha256_ok": true
     }
    ],
    "title": "學習型低記憶體優化器（損失預測器）",
    "question": "以擬合係數或損失預測器驅動的低狀態優化器，能否在合成因果 LM 的微調與預訓練中勝過只用骨架的版本與 AdamW／Lion／Adafactor（3 個種子）。",
    "verdict": "mixed",
    "kept": [
     "因式分解的 Adafactor：2×64 微調的優化器狀態約為 AdamW 的 1.4%。"
    ],
    "cut": [
     "損失預測器／擬合係數驅動的學習型優化器：微調與預訓練兩組都沒有穩定勝過骨架。"
    ],
    "evidence": [
     {
      "label": "微調：擬合版是否在每個新域格都勝過骨架",
      "value": false,
      "unit": "",
      "file": "runs/learned_lowmem_optim/results.json",
      "path": "conclusions.finetune.fitted_beats_skeleton_in_every_new_domain_cell",
      "verified": true
     },
     {
      "label": "預訓練：擬合版是否在兩組固定步比較都勝過骨架",
      "value": false,
      "unit": "",
      "file": "runs/learned_lowmem_optim/results.json",
      "path": "conclusions.pretrain.fitted_beats_skeleton_in_both_fixed_step_groups",
      "verified": true
     },
     {
      "label": "2×64 微調 Adafactor 實際優化器狀態",
      "value": 10376,
      "unit": "bytes",
      "file": "runs/learned_lowmem_optim/results.json",
      "path": "memory_summary.finetune.small_lm.2x64.adafactor_factored.actual_optimizer_state_bytes",
      "verified": true
     },
     {
      "label": "2×64 微調 AdamW 實際優化器狀態",
      "value": 731720,
      "unit": "bytes",
      "file": "runs/learned_lowmem_optim/results.json",
      "path": "memory_summary.finetune.small_lm.2x64.adamw_fp32.actual_optimizer_state_bytes",
      "verified": true
     }
    ],
    "blueprint_chapters": [
     2
    ],
    "lands_in": [
     "RL/"
    ],
    "request_claim": null,
    "claim_check": "n/a",
    "claim_check_note": "需求書第二節沒有對應句。合成語法 LM；沒有獨立正式重放，也沒有完整 Qwen 訓練（unverified_items）。",
    "audit": {
     "status": "not_audited",
     "note": null
    }
   },
   {
    "id": "se_minimal",
    "run_dir": "runs/se_minimal",
    "sources": [
     {
      "file": "runs/se_minimal/se_benchmark_results.json",
      "sha256": "e3c1d5f2cd6f78f05ab795873a1f2fd650f74c786f78815d4728297df547aa55",
      "sha256_ok": true
     }
    ],
    "title": "SE 遞歸自編輯最小判別基準與空間更新基底",
    "question": "遞歸自編輯是否勝過固定編輯器；在固定空間子空間內，低秩梯度、低秩黑箱、隨機空間與 2D 傅立葉低頻基底哪一種更新最有效（小型合成問題，3 個種子）。",
    "verdict": "mixed",
    "kept": [
     "低秩梯度空間更新：新目標準確率最高（但拿得到梯度是主因）。"
    ],
    "cut": [
     "以遞歸自編輯優於固定編輯器為結論：差值小於跨種子標準差，未獲證實。",
     "2D 傅立葉低頻參數更新：損失下降不比隨機頻點好。"
    ],
    "evidence": [
     {
      "label": "末輪遞歸減固定的新目標準確率差",
      "value": 0.015624980131785074,
      "unit": "",
      "file": "runs/se_minimal/se_benchmark_results.json",
      "path": "conclusion_metrics.recursive_minus_fixed_last_round.new_target_acc",
      "verified": true
     },
     {
      "label": "末輪遞歸減固定的舊能力準確率差",
      "value": -0.017361124356587727,
      "unit": "",
      "file": "runs/se_minimal/se_benchmark_results.json",
      "path": "conclusion_metrics.recursive_minus_fixed_last_round.old_capability_acc",
      "verified": true
     },
     {
      "label": "上一項的跨種子標準差（n=3）",
      "value": 0.0361678424938486,
      "unit": "",
      "file": "runs/se_minimal/se_benchmark_results.json",
      "path": "conclusion_metrics.recursive_minus_fixed_last_round_paired_stats.old_capability_acc.std",
      "verified": true
     },
     {
      "label": "傅立葉低頻減隨機頻點的平均損失下降差",
      "value": -0.0020918448766072545,
      "unit": "",
      "file": "runs/se_minimal/se_benchmark_results.json",
      "path": "conclusion_metrics.lowfreq_minus_random_freq_mean_loss_reduction",
      "verified": true
     },
     {
      "label": "新目標準確率均值最高的空間方法",
      "value": "low_rank_grad",
      "unit": "",
      "file": "runs/se_minimal/se_benchmark_results.json",
      "path": "conclusion_metrics.best_spatial_mean_new_accuracy",
      "verified": true
     }
    ],
    "blueprint_chapters": [
     2,
     6
    ],
    "lands_in": [
     "RSI/"
    ],
    "request_claim": null,
    "claim_check": "n/a",
    "claim_check_note": "需求書第二節沒有對應句。只有 3 個種子，結果檔自己寫明是小型合成問題上的描述性結果，不能推廣到大模型編輯。",
    "audit": {
     "status": "independently_audited",
     "note": "審計認定數字可重算、可重現，但：結論中『此前 +0.63、−0.07、−0.45，已觀察到變號』是寫死在 examples/se_minimal_benchmark.py:316 的字串；查詢預算 gate 是常數比常數；所有編輯方法舊能力掉 13.7–16.7 pp、6 種方法中 3 種新目標不如不編輯，匯報未提。"
    }
   },
   {
    "id": "core_algo_suite",
    "run_dir": "runs/core_algo_suite",
    "sources": [
     {
      "file": "runs/core_algo_suite/results.json",
      "sha256": "5cea2298b265f3dba88c094b4909415449ea8daacf39c32c2a7ad62c6328e247",
      "sha256_ok": true
     }
    ],
    "title": "四合一核心演算法：分塊 RL、權重尋址、安全合成、矩陣乘速度",
    "question": "分塊抗過擬合 RL、Pareto 安全權重尋址、保護子空間合成與 25% 預打包稀疏矩陣乘，在小型合成線性模型上各自是否成立（3 個種子）。",
    "verdict": "mixed",
    "kept": [
     "Pareto 安全尋址：比純梯度 top-k 多保住少量舊能力（代價是新目標少約 3.6 pp）。",
     "25% 預打包稀疏矩陣乘：比同遮罩稠密快（只算四分之一運算量）。",
     "KL 拒絕規則對舊能力的保護作用（審計指出保護來自這條規則）。"
    ],
    "cut": [
     "單獨 rank-4 保護子空間（失敗子空間）防遺忘：坍塌率 100%。",
     "分塊抗過擬合 RL 的『學到新能力』說法：去支架與反事實都在機率水準。"
    ],
    "evidence": [
     {
      "label": "rank-4 保護子空間（失敗子空間）合成的坍塌率均值",
      "value": 1.0,
      "unit": "",
      "file": "runs/core_algo_suite/results.json",
      "path": "exp_safe_synthesis.methods.protected_subspace_failure.collapse_rate.mean",
      "verified": true
     },
     {
      "label": "分塊抗過擬合 RL 的去支架準確率均值",
      "value": 0.2734375,
      "unit": "",
      "file": "runs/core_algo_suite/results.json",
      "path": "exp_block_rl.methods.block_rl_anti_overfit.no_scaffold_acc.mean",
      "verified": true
     },
     {
      "label": "分塊抗過擬合 RL 的舊能力準確率均值",
      "value": 0.9505208333333334,
      "unit": "",
      "file": "runs/core_algo_suite/results.json",
      "path": "exp_block_rl.methods.block_rl_anti_overfit.old_capability_acc.mean",
      "verified": true
     },
     {
      "label": "Pareto 安全尋址的舊能力準確率均值",
      "value": 0.8033854166666666,
      "unit": "",
      "file": "runs/core_algo_suite/results.json",
      "path": "exp_weight_search.methods.pareto_safe_search.old_capability_acc.mean",
      "verified": true
     },
     {
      "label": "梯度 top-k 尋址的舊能力準確率均值",
      "value": 0.7807291666666667,
      "unit": "",
      "file": "runs/core_algo_suite/results.json",
      "path": "exp_weight_search.methods.target_grad_topk.old_capability_acc.mean",
      "verified": true
     }
    ],
    "blueprint_chapters": [
     4,
     6
    ],
    "lands_in": [
     "RL/",
     "RSI/"
    ],
    "request_claim": null,
    "claim_check": "n/a",
    "claim_check_note": "需求書第二節沒有對應句。小型合成線性模型、3 個種子；CUDA、動態稀疏路由與大模型皆 NOT_TESTED。",
    "audit": {
     "status": "independently_audited",
     "note": "審計：分塊抗過擬合 RL 新任務指標都在機率水準（約 25–27%），舊能力 95% 是靠拒絕約 185/240 步換來；『帶支架未見組合 100%』量到的是抄提示；只選區塊不加 KL 規則時舊能力 25.52% 反比全參 RL 差；合成坍塌在寫第一個任務時就已發生；矩陣乘『最快』多數在計時噪聲內。"
    }
   },
   {
    "id": "synthesis_v2",
    "run_dir": "runs/synthesis_v2",
    "sources": [
     {
      "file": "runs/synthesis_v2/results.json",
      "sha256": "4f65f9eafe7b2d47b23d3ac59b97804293a02eb64c7dfaaded8d8ad4f99b1bd1",
      "sha256_ok": true
     }
    ],
    "title": "防崩合成 V2：自適應保護、隔離專家路由與小秩修復",
    "question": "相對 V1 就地合成（12/12 坍塌），V2 的自適應保護 KL 閘、隔離專家＋路由、小秩修復能否消除坍塌並保住任務準確率（合成線性模型、4 個巢狀前綴 × 3 個種子）。",
    "verdict": "mixed",
    "kept": [
     "隔離專家＋路由：0/12 坍塌，任務準確率 94.77%。"
    ],
    "cut": [
     "V1 就地合成（naive／rank-4 保護子空間／分塊路由）：全部 12/12 坍塌。",
     "V2 自適應保護 KL 閘：不坍塌但末輪任務準確率掉到 67.55%。",
     "小秩修復 P03：仍 9/12 坍塌。"
    ],
    "evidence": [
     {
      "label": "V1 naive 合成的封存結論句",
      "value": "v1_naive_sum 末轮任务准确率 95.99%，旧能力准确率 66.72%，旧能力下降 30.52 个百分点，KL 0.02824，逐前缀坍塌 12/12，未见组合准确率 74.95%，实际写入范数 1.55000，额外参数均值 0.00。",
      "unit": "",
      "file": "runs/synthesis_v2/results.json",
      "path": "conclusions[1]",
      "verified": true
     },
     {
      "label": "V1 rank-4 保護子空間的封存結論句",
      "value": "v1_protected_subspace_r4 末轮任务准确率 95.68%，旧能力准确率 66.35%，旧能力下降 30.89 个百分点，KL 0.02910，逐前缀坍塌 12/12，未见组合准确率 74.21%，实际写入范数 1.55000，额外参数均值 0.00。",
      "unit": "",
      "file": "runs/synthesis_v2/results.json",
      "path": "conclusions[2]",
      "verified": true
     },
     {
      "label": "V2 隔離專家路由的封存結論句",
      "value": "v2_isolated_expert_routed 末轮任务准确率 94.77%，旧能力准确率 92.34%，旧能力下降 4.90 个百分点，KL 0.00579，逐前缀坍塌 0/12，未见组合准确率 65.73%，实际写入范数 2.19203，额外参数均值 1971.00，路由准确率 99.79%。",
      "unit": "",
      "file": "runs/synthesis_v2/results.json",
      "path": "conclusions[5]",
      "verified": true
     },
     {
      "label": "V2 隔離專家路由末前綴舊能力準確率均值",
      "value": 0.9234375,
      "unit": "",
      "file": "runs/synthesis_v2/results.json",
      "path": "methods_summary.v2_isolated_expert_routed.final.metrics.old_capability_acc.mean",
      "verified": true
     }
    ],
    "blueprint_chapters": [
     4
    ],
    "lands_in": [
     "RL/"
    ],
    "request_claim": null,
    "claim_check": "n/a",
    "claim_check_note": "需求書第二節沒有對應句。『12』是 3 個種子 × 4 個巢狀前綴，不是 12 個獨立種子；只在合成線性小模型與本機 CPU 上。",
    "audit": {
     "status": "independently_audited",
     "note": "審計：路由準確率 99.79% 只算分佈內輸入，改寫輸入路由只對約 28%；隔離專家 0/12 近乎結構性（基座寫入範數為 0）；94.77% 平均掩蓋 seed 0 有一個任務掉到 46.9%；自適應保護的 KL 閘從未生效，0/12 靠的是更嚴的探針門檻。"
    }
   },
   {
    "id": "v2_followup",
    "run_dir": "runs/v2_followup",
    "sources": [
     {
      "file": "runs/v2_followup/results.json",
      "sha256": "a5d644a926796573f41928e3e7ee4ad61211ee92c5390445520bc895d46814bc",
      "sha256_ok": true
     }
    ],
    "title": "V2 後續雙軌：分塊 RL V2 與軟路由混合",
    "question": "軌道 A：支架退火、軟 KL 信任域等 V2 分塊 RL 能否提升去支架／反事實能力；軌道 B：軟溫度混合、Top-k 置信混合是否在未見組合上勝過硬 Top-1 路由（合成任務、3 個種子）。",
    "verdict": "mixed",
    "kept": [
     "路由隔離本身：硬 Top-1 與軟混合都 0 坍塌（collapse_rate 0）。"
    ],
    "cut": [
     "以軟混合／Top-k 混合宣稱未見組合優勢：與硬路由差距在 ±0.3 pp 內，且都低於 V1 靜態塊路由。",
     "V2 分塊 RL 三變體：舊能力都低於 V1 抗過擬合對照。"
    ],
    "evidence": [
     {
      "label": "軟溫度混合 未見組合準確率均值",
      "value": 0.6602864583333333,
      "unit": "",
      "file": "runs/v2_followup/results.json",
      "path": "exp_soft_route_v2.methods_summary.v2_soft_temp_mixture.unseen_combo_acc.mean",
      "verified": true
     },
     {
      "label": "硬 Top-1 路由 未見組合準確率均值",
      "value": 0.660546875,
      "unit": "",
      "file": "runs/v2_followup/results.json",
      "path": "exp_soft_route_v2.methods_summary.v2_hard_top1_routed.unseen_combo_acc.mean",
      "verified": true
     },
     {
      "label": "V1 靜態塊路由 未見組合準確率均值",
      "value": 0.7065104166666666,
      "unit": "",
      "file": "runs/v2_followup/results.json",
      "path": "exp_soft_route_v2.methods_summary.v1_block_routed_synthesis.unseen_combo_acc.mean",
      "verified": true
     },
     {
      "label": "軟溫度混合 舊能力準確率均值",
      "value": 0.959375,
      "unit": "",
      "file": "runs/v2_followup/results.json",
      "path": "exp_soft_route_v2.methods_summary.v2_soft_temp_mixture.old_capability_acc.mean",
      "verified": true
     },
     {
      "label": "硬 Top-1 路由 舊能力準確率均值",
      "value": 0.9322916666666666,
      "unit": "",
      "file": "runs/v2_followup/results.json",
      "path": "exp_soft_route_v2.methods_summary.v2_hard_top1_routed.old_capability_acc.mean",
      "verified": true
     }
    ],
    "blueprint_chapters": [
     4,
     6
    ],
    "lands_in": [
     "RL/"
    ],
    "request_claim": "因語種軸與任務軸交叉，實作路由與標籤結構必須支援**正交能力軸映射或多標籤軟激活向量 Multi-label Soft Routing**，防止互斥單標籤引發專家表徵搶奪 Hijacking。",
    "claim_check": "not_found",
    "claim_check_note": "封存 JSON 沒有『語種軸 × 任務軸』交叉的實驗，也沒有顯示單標籤造成專家搶奪的量測。本輪最接近的是軟混合對硬路由：未見組合幾乎相同，軟混合舊能力較高，但審計指出約 2.55 pp 來自更嚴的拒絕門檻。多標籤軟路由目前是設計處方，不是實測結論。",
    "audit": {
     "status": "independently_audited",
     "note": "審計（高嚴重度 3 項）：軌道 B『對齊密鑰 65.79%/65.81% vs 65.73%』混用兩把評估密鑰，正式檔中軟混合 66.03%、硬路由 66.05%；軌道 A『最高去支架 26.82%』等於未訓練基座；『回滾 184.67→0』是規則換成縮步。"
    }
   },
   {
    "id": "v3_bio_transfer",
    "run_dir": "runs/v3_bio_transfer",
    "sources": [
     {
      "file": "runs/v3_bio_transfer/results.json",
      "sha256": "839d7217c39c58208704d52c820f4de2c9ca0a8809550d5504fe00e5174877ed",
      "sha256_ok": true
     }
    ],
    "title": "V3 仿生遷移：EPD 誤差傳播阻尼、三接口與 CREST/ICER 路由",
    "question": "EPD 誤差傳播阻尼能否在語義編輯與塊 RL 中兼顧新目標與舊能力；ICER 推理期側抑制是否優於 CREST-Margin 路由（合成模型、3 個種子）。",
    "verdict": "mixed",
    "kept": [
     "CREST 多原型 + 普通 Margin 路由：舊樣本誤觸發率最低（7.34%）、0/12 坍塌，進入 TLC 底座。"
    ],
    "cut": [
     "獨立 EPD 誤差傳播阻尼：舊能力與直接寫入幾乎相同（約 61%）。",
     "ICER 推理期側抑制：未見組合與 Margin 基線相同，誤觸發更高。"
    ],
    "evidence": [
     {
      "label": "EPD 完整版 語義編輯末輪舊能力準確率均值",
      "value": 0.6125,
      "unit": "",
      "file": "runs/v3_bio_transfer/results.json",
      "path": "exp_epd_commit.methods_summary.epd_full.edit.final_old_capability_acc.mean",
      "verified": true
     },
     {
      "label": "直接寫入 語義編輯末輪舊能力準確率均值",
      "value": 0.609375,
      "unit": "",
      "file": "runs/v3_bio_transfer/results.json",
      "path": "exp_epd_commit.methods_summary.direct_write.edit.final_old_capability_acc.mean",
      "verified": true
     },
     {
      "label": "CREST-Margin 基線 舊能力準確率均值",
      "value": 0.9411458333333333,
      "unit": "",
      "file": "runs/v3_bio_transfer/results.json",
      "path": "exp_crest_icer_routing.methods_summary.crest_margin_baseline.old_capability_acc.mean",
      "verified": true
     },
     {
      "label": "CREST-Margin 基線 舊樣本誤觸發率均值",
      "value": 0.0734375,
      "unit": "",
      "file": "runs/v3_bio_transfer/results.json",
      "path": "exp_crest_icer_routing.methods_summary.crest_margin_baseline.old_false_trigger_rate.mean",
      "verified": true
     },
     {
      "label": "CREST+ICER 側抑制 舊樣本誤觸發率均值",
      "value": 0.103125,
      "unit": "",
      "file": "runs/v3_bio_transfer/results.json",
      "path": "exp_crest_icer_routing.methods_summary.crest_plus_icer_inhibition.old_false_trigger_rate.mean",
      "verified": true
     }
    ],
    "blueprint_chapters": [
     4
    ],
    "lands_in": [
     "network/utils/",
     "RL/"
    ],
    "request_claim": null,
    "claim_check": "n/a",
    "claim_check_note": "需求書第二節沒有對應句。交接文件『0/12 崩潰、舊能力保留 94.1%』對應本輪 CREST-Margin 基線 old_capability_acc 均值 0.9411。合成模型、3 個種子。",
    "audit": {
     "status": "not_audited",
     "note": "協調者 2026-12-01 的審計明言 V3 當時仍在執行、不在範圍內。"
    }
   }
  ]
 },
 "keep_cut_check": {
  "present": true,
  "error": null,
  "rounds": 18,
  "evidence_total": 86,
  "evidence_verified": 86,
  "evidence_failed": [],
  "sha_mismatch": [],
  "counts": {
   "mixed": 8,
   "keep": 3,
   "cut": 7
  }
 },
 "framework": {
  "packages": [
   {
    "name": "traditional",
    "path": "traditional",
    "present": true,
    "doc": "traditional：傳統機器學習獨立對照區（藍圖第二章「異常回退」、第七章「獨立對照區」）。\n\n這個套件放的是「不靠神經網路自我演化」的傳統方法，提供三樣東西：\n\n1. 同預算照妖鏡（``traditional.litmus.LitmusBaselineEvaluator``）：\n   任何新方法都必須在相同牆鐘時間、相同狀態位元組或相同前向次數之下，\n   和傳統基線並排比較；預算不相等時拒絕比較並說明差多少。\n2. 異常回退（``traditional.fallback.TraditionalFallbackCorrector``）：\n   訓練 loss 出現 NaN／Inf、突然暴增或長時間不降時，執行 ``n`` 次標準梯度修正，\n   沒有明顯改善就回報早停。\n3. 閉式修正器（``traditional.closed_form.RidgeClosedForm``）：\n   線性／嶺回歸的閉式解（``torch.linalg.solve``），供基線與修正使用。\n\n本套件全部是自己實作的小型傳統方法，沒有橋接 ``research_rl`` 的任何符號。\n\n為了讓 ``import traditional`` 保持輕量，這裡不在匯入時載入子模組；\n用 ``from traditional.litmus import LitmusBaselineEvaluator`` 這種寫法取用，\n或透過下方的延遲屬性 ``traditional.LitmusBaselineEvaluator``（第一次取用時才匯入）。",
    "files": [
     {
      "path": "traditional/__init__.py",
      "lines": 42
     },
     {
      "path": "traditional/closed_form.py",
      "lines": 97
     },
     {
      "path": "traditional/demo.py",
      "lines": 282
     },
     {
      "path": "traditional/fallback.py",
      "lines": 164
     },
     {
      "path": "traditional/litmus.py",
      "lines": 221
     }
    ],
    "symbols": [
     {
      "name": "RidgeClosedForm",
      "kind": "class",
      "doc": "嶺回歸閉式解。``lam=0`` 時等同普通線性回歸。",
      "file": "traditional/closed_form.py",
      "line": 21
     },
     {
      "name": "fit_linear_head_",
      "kind": "function",
      "doc": "用閉式解直接重設一個 ``nn.Linear`` 頭的權重（就地修改），回傳求解器。",
      "file": "traditional/closed_form.py",
      "line": 86
     },
     {
      "name": "AnomalyRule",
      "kind": "class",
      "doc": "loss 異常的偵測規則（全部可設定）。",
      "file": "traditional/fallback.py",
      "line": 40
     },
     {
      "name": "TraditionalFallbackCorrector",
      "kind": "class",
      "doc": "異常時執行 ``n`` 次標準梯度修正，沒有明顯改善就回報早停。",
      "file": "traditional/fallback.py",
      "line": 73
     },
     {
      "name": "Budget",
      "kind": "class",
      "doc": "一份預算：種類與數量。",
      "file": "traditional/litmus.py",
      "line": 39
     },
     {
      "name": "BudgetMismatchError",
      "kind": "class",
      "doc": "雙方預算不相等時拋出；``requested`` 記錄雙方要求，訊息說明差多少。",
      "file": "traditional/litmus.py",
      "line": 55
     },
     {
      "name": "BudgetExhausted",
      "kind": "class",
      "doc": "預算用完後參賽方仍試圖前向時拋出；評估器會把它當成正常停止。",
      "file": "traditional/litmus.py",
      "line": 63
     },
     {
      "name": "BudgetMeter",
      "kind": "class",
      "doc": "評估器持有的預算計量器（每位參賽方一個）。",
      "file": "traditional/litmus.py",
      "line": 67
     },
     {
      "name": "LitmusContender",
      "kind": "class",
      "doc": "一位參賽方。",
      "file": "traditional/litmus.py",
      "line": 124
     },
     {
      "name": "LitmusBaselineEvaluator",
      "kind": "class",
      "doc": "同預算照妖鏡評估器。",
      "file": "traditional/litmus.py",
      "line": 135
     }
    ],
    "lines": 806
   },
   {
    "name": "network",
    "path": "network",
    "present": true,
    "doc": "network/：藍圖第七章「神經網絡層」套件（下轄 formula/ 與 utils/）。\n\n這是核心演進三大支柱的第一根柱子，也是藍圖的重點與主要故事所在。\n\n子套件：\n    * ``network.formula``：第五章——激活彩票路徑提取、路徑模仿、顯式公式蒸餾與物理回插手術。\n    * ``network.utils``：第二、三、四章的工具元件——\n        - ``StatelessGuardNorm``：無狀態硬規則穩定層（第二章，橋接 AutoClip 思想但不保留歷史）；\n        - ``DynamicHNetChunker`` 與 ``compute_bits_per_byte``：位元組輸入的動態分塊骨架與 BPB 評測（第三章）；\n        - 跨架構候選算子統一包裝與 CNN 視覺基準（第三章）；\n        - ``research_rl`` 既有元件的橋接：EfficientFFN、CREST-Margin、SPARC 讀出頭（第四章）。\n\n示範：``python3 -B -m network.demo --out <路徑>``（只示範 ``network.utils``）。\n\n本檔刻意不匯入任何子模組，``import network`` 不做任何計算；請直接匯入需要的子模組，\n例如 ``from network.utils.guard_norm import StatelessGuardNorm``。",
    "files": [
     {
      "path": "network/__init__.py",
      "lines": 17
     },
     {
      "path": "network/demo.py",
      "lines": 248
     }
    ],
    "symbols": [],
    "lines": 265
   },
   {
    "name": "network.formula",
    "path": "network/formula",
    "present": true,
    "doc": "network.formula：彩票路徑提取與符號化公式蒸餾（藍圖第五章，主要故事）。\n\n流程：訓練好的小網路 → :class:`ActivationTicketExtractor`（前向鉤子統計特定問題的激活、\n選出子路徑、可直接合併進同結構主模組）→ :class:`PathImitator`（小模型模仿子路徑輸出）→\n:class:`SymbolicFormulaDistiller`（顯式基函數庫稀疏擬合出人類可讀公式與可呼叫算子）→\n:class:`PlugBackSurgery`（把子路徑權重實際歸零、把公式接回前向圖，量測保真度、得分保留率\n與位元組壓縮比，可逐位還原）。\n\n橋接說明：本子套件沒有橋接 ``research_rl`` 的任何符號（第五章在既有程式碼裡沒有對應實作），\n四個類別都是這裡自己寫的最小版本；只依賴 torch。\n\n為了讓 ``import network.formula`` 保持輕量，類別採延遲匯入（第一次取用時才載入子模組）。\n示範：``python3 -B -m network.formula.demo --out <路徑>``。",
    "files": [
     {
      "path": "network/formula/__init__.py",
      "lines": 51
     },
     {
      "path": "network/formula/demo.py",
      "lines": 125
     },
     {
      "path": "network/formula/distiller.py",
      "lines": 514
     },
     {
      "path": "network/formula/imitator.py",
      "lines": 65
     },
     {
      "path": "network/formula/pipeline.py",
      "lines": 495
     },
     {
      "path": "network/formula/surgery.py",
      "lines": 200
     },
     {
      "path": "network/formula/ticket.py",
      "lines": 255
     },
     {
      "path": "network/formula/toy.py",
      "lines": 95
     }
    ],
    "symbols": [
     {
      "name": "nmse",
      "kind": "function",
      "doc": "正規化均方誤差：MSE(pred, target) / Var(target)。",
      "file": "network/formula/distiller.py",
      "line": 73
     },
     {
      "name": "BasisTerm",
      "kind": "class",
      "doc": "基函數庫中的一項。",
      "file": "network/formula/distiller.py",
      "line": 88
     },
     {
      "name": "BasisLibrary",
      "kind": "class",
      "doc": "顯式基函數庫。",
      "file": "network/formula/distiller.py",
      "line": 111
     },
     {
      "name": "SymbolicFormula",
      "kind": "class",
      "doc": "可呼叫的顯式公式算子：``y = intercept + Σ coef_t · φ_t(x)``。",
      "file": "network/formula/distiller.py",
      "line": 241
     },
     {
      "name": "SymbolicFormulaDistiller",
      "kind": "class",
      "doc": "稀疏符號擬合器。",
      "file": "network/formula/distiller.py",
      "line": 348
     },
     {
      "name": "PathImitator",
      "kind": "class",
      "doc": "小型模仿網路：``Linear(d, hidden) → Tanh → Linear(hidden, 1)``。",
      "file": "network/formula/imitator.py",
      "line": 26
     },
     {
      "name": "judge_status",
      "kind": "function",
      "doc": "依固定門檻判定案例狀態。",
      "file": "network/formula/pipeline.py",
      "line": 60
     },
     {
      "name": "check_form",
      "kind": "function",
      "doc": "比對公式的「主要項」與宣告的真實形式。",
      "file": "network/formula/pipeline.py",
      "line": 77
     },
     {
      "name": "CaseSpec",
      "kind": "class",
      "doc": "",
      "file": "network/formula/pipeline.py",
      "line": 111
     },
     {
      "name": "get_case",
      "kind": "function",
      "doc": "",
      "file": "network/formula/pipeline.py",
      "line": 192
     },
     {
      "name": "make_data",
      "kind": "function",
      "doc": "產生訓練與留出資料（兩者用不同的亂數流，互不重疊）。",
      "file": "network/formula/pipeline.py",
      "line": 199
     },
     {
      "name": "score_fn_for",
      "kind": "function",
      "doc": "回歸用 R²（相對真實規律），分類用準確率（隨機猜為 0.5）。",
      "file": "network/formula/pipeline.py",
      "line": 208
     },
     {
      "name": "train_case_network",
      "kind": "function",
      "doc": "",
      "file": "network/formula/pipeline.py",
      "line": 222
     },
     {
      "name": "run_case",
      "kind": "function",
      "doc": "跑完一個案例的第五章流程，回傳看板格式的字典（另附少量額外欄位）。",
      "file": "network/formula/pipeline.py",
      "line": 245
     },
     {
      "name": "run_merge",
      "kind": "function",
      "doc": "第五章第 1 點：把捐贈網路在問題 A 上的激活彩票直接合併進主模組。",
      "file": "network/formula/pipeline.py",
      "line": 429
     },
     {
      "name": "PlugBackSurgery",
      "kind": "class",
      "doc": "可還原的切除＋公式回插手術。",
      "file": "network/formula/surgery.py",
      "line": 40
     },
     {
      "name": "get_submodule",
      "kind": "function",
      "doc": "依點分路徑取子模組；空字串代表模型本身。",
      "file": "network/formula/ticket.py",
      "line": 30
     },
     {
      "name": "count_hooks",
      "kind": "function",
      "doc": "數模型所有子模組上的前向鉤子與前向前置鉤子總數（測試用來確認鉤子已移除）。",
      "file": "network/formula/ticket.py",
      "line": 35
     },
     {
      "name": "ActivationTicket",
      "kind": "class",
      "doc": "一條激活彩票路徑。",
      "file": "network/formula/ticket.py",
      "line": 44
     },
     {
      "name": "ActivationTicketExtractor",
      "kind": "class",
      "doc": "以前向鉤子統計激活並選出彩票子路徑。",
      "file": "network/formula/ticket.py",
      "line": 72
     },
     {
      "name": "TinyMLP",
      "kind": "class",
      "doc": "單隱藏層 MLP：``y = fc2(act(fc1(x)))``。",
      "file": "network/formula/toy.py",
      "line": 22
     },
     {
      "name": "count_params",
      "kind": "function",
      "doc": "",
      "file": "network/formula/toy.py",
      "line": 50
     },
     {
      "name": "train_tiny_mlp",
      "kind": "function",
      "doc": "全批次 Adam 訓練，回傳最後的訓練損失。",
      "file": "network/formula/toy.py",
      "line": 54
     }
    ],
    "lines": 1800
   },
   {
    "name": "network.utils",
    "path": "network/utils",
    "present": true,
    "doc": "network.utils：神經網絡層的工具元件（藍圖第二、三、四章）。\n\n子模組：\n    * ``guard_norm``：``StatelessGuardNorm`` 與 ``stateless_clip_grad_``——無狀態硬規則穩定層（第二章）。\n    * ``hnet``：``DynamicHNetChunker``、``compute_bits_per_byte`` 等——位元組動態分塊骨架與 BPB（第三章）。\n    * ``arch_candidates``：注意力／狀態空間（最小版）／液態（最小版）／卷積候選算子的統一包裝、\n      量測與負樣本標籤（第三章）。\n    * ``cnn_benchmark``：程式產生的合成圖像辨識基準（第三章「從 CNN 切入」）。\n    * ``bridges``：``research_rl`` 既有元件的薄橋接（第四章：EfficientFFN、CREST-Margin、SPARC 讀出頭；\n      以及作為對照的 AutoClip）。\n\n為了保持匯入輕量，這裡不在匯入時載入子模組；下方的延遲屬性在第一次取用時才匯入。",
    "files": [
     {
      "path": "network/utils/__init__.py",
      "lines": 38
     },
     {
      "path": "network/utils/arch_candidates.py",
      "lines": 264
     },
     {
      "path": "network/utils/bridges.py",
      "lines": 157
     },
     {
      "path": "network/utils/cnn_benchmark.py",
      "lines": 135
     },
     {
      "path": "network/utils/guard_norm.py",
      "lines": 139
     },
     {
      "path": "network/utils/hnet.py",
      "lines": 185
     }
    ],
    "symbols": [
     {
      "name": "CandidateOperator",
      "kind": "class",
      "doc": "候選算子的統一介面。子類別實作 ``init_state`` 與 ``step``；``forward`` 預設逐步展開。",
      "file": "network/utils/arch_candidates.py",
      "line": 43
     },
     {
      "name": "AttentionCandidate",
      "kind": "class",
      "doc": "單頭因果自注意力（類 Transformer）。KV 快取隨長度增長。",
      "file": "network/utils/arch_candidates.py",
      "line": 72
     },
     {
      "name": "MinimalSelectiveSSM",
      "kind": "class",
      "doc": "類 Mamba 的**最小**選擇式狀態空間遞迴（對角 A、輸入相關的步長、B、C）。",
      "file": "network/utils/arch_candidates.py",
      "line": 105
     },
     {
      "name": "MinimalLiquidCell",
      "kind": "class",
      "doc": "類 LNN（液態時間常數）的**最小**實作：固定步長 Euler 展開。",
      "file": "network/utils/arch_candidates.py",
      "line": 135
     },
     {
      "name": "CausalConvCandidate",
      "kind": "class",
      "doc": "深度可分離因果卷積；串流狀態是最近 k−1 個輸入。",
      "file": "network/utils/arch_candidates.py",
      "line": 166
     },
     {
      "name": "default_candidates",
      "kind": "function",
      "doc": "四種候選的預設實例。",
      "file": "network/utils/arch_candidates.py",
      "line": 194
     },
     {
      "name": "profile_candidate",
      "kind": "function",
      "doc": "串流跑完各長度，量測狀態位元組（真實張量）與耗時（可注入計時器）。",
      "file": "network/utils/arch_candidates.py",
      "line": 201
     },
     {
      "name": "NegativeLabelRule",
      "kind": "class",
      "doc": "負樣本標籤門檻（全部可設定；None 表示不檢查該項）。",
      "file": "network/utils/arch_candidates.py",
      "line": 238
     },
     {
      "name": "label_negatives",
      "kind": "function",
      "doc": "依門檻產生負樣本標籤：",
      "file": "network/utils/arch_candidates.py",
      "line": 247
     },
     {
      "name": "BridgeUnavailable",
      "kind": "class",
      "doc": "既有元件無法匯入時拋出。",
      "file": "network/utils/bridges.py",
      "line": 28
     },
     {
      "name": "efficient_ffn_from_projections",
      "kind": "function",
      "doc": "EfficientFFN 橋接：把 SwiGLU 的三個投影包成融合版 ``FusedSwiGLUMLP``（不共享儲存體）。",
      "file": "network/utils/bridges.py",
      "line": 39
     },
     {
      "name": "crest_margin_router",
      "kind": "function",
      "doc": "CREST-Margin 橋接：建立 ``CrestMarginExpertRouter``（prototypes 形狀 [專家, 原型, 隱藏]）。",
      "file": "network/utils/bridges.py",
      "line": 45
     },
     {
      "name": "sparc_readout",
      "kind": "function",
      "doc": "SPARC 讀出頭橋接：建立 ``PartitionedReadout``（每個類別區塊一個獨立頭）。",
      "file": "network/utils/bridges.py",
      "line": 52
     },
     {
      "name": "autoclip_optimizer",
      "kind": "function",
      "doc": "AutoClip 橋接（對照用）：建立原版 ``Adafactor + AutoClip`` 最佳化器。",
      "file": "network/utils/bridges.py",
      "line": 58
     },
     {
      "name": "bridge_report",
      "kind": "function",
      "doc": "把每個橋接實際跑一次小張量前向；失敗只記在該列。",
      "file": "network/utils/bridges.py",
      "line": 146
     },
     {
      "name": "make_synthetic_shapes",
      "kind": "function",
      "doc": "產生 n 張合成圖像與標籤（類別平均分配後打亂）。",
      "file": "network/utils/cnn_benchmark.py",
      "line": 27
     },
     {
      "name": "SmallCNN",
      "kind": "class",
      "doc": "兩層卷積 + 全域平均池化 + 線性分類頭。",
      "file": "network/utils/cnn_benchmark.py",
      "line": 51
     },
     {
      "name": "MLPBaseline",
      "kind": "class",
      "doc": "攤平後的兩層 MLP（沒有平移不變性的對照）。",
      "file": "network/utils/cnn_benchmark.py",
      "line": 65
     },
     {
      "name": "RowSequenceClassifier",
      "kind": "class",
      "doc": "把圖像的每一列當成序列的一步，接上任一候選算子，最後一步的輸出接分類頭。",
      "file": "network/utils/cnn_benchmark.py",
      "line": 76
     },
     {
      "name": "run_image_benchmark",
      "kind": "function",
      "doc": "在合成圖像上訓練每個候選並回報準確率。``shuffle_labels`` 為對照組（打亂訓練標籤）。",
      "file": "network/utils/cnn_benchmark.py",
      "line": 96
     },
     {
      "name": "StatelessGuardNorm",
      "kind": "class",
      "doc": "無狀態硬規則穩定層（沒有參數、沒有 buffer、沒有歷史）。",
      "file": "network/utils/guard_norm.py",
      "line": 64
     },
     {
      "name": "stateless_clip_grad_",
      "kind": "function",
      "doc": "無狀態梯度裁剪（就地修改 ``.grad``）。",
      "file": "network/utils/guard_norm.py",
      "line": 106
     },
     {
      "name": "text_to_bytes",
      "kind": "function",
      "doc": "把文字轉成 UTF-8 位元組張量（LongTensor）。",
      "file": "network/utils/hnet.py",
      "line": 34
     },
     {
      "name": "compute_bits_per_byte",
      "kind": "function",
      "doc": "每位元組位元數：總 NLL（自然對數）除以（原始位元組數 × ln 2）。",
      "file": "network/utils/hnet.py",
      "line": 39
     },
     {
      "name": "bits_per_byte_from_segments",
      "kind": "function",
      "doc": "以「詞元」為單位的 NLL 計算 BPB，並檢查詞元正好拼回原文的位元組（不多不少）。",
      "file": "network/utils/hnet.py",
      "line": 52
     },
     {
      "name": "segment_nll",
      "kind": "function",
      "doc": "把逐位元組 NLL（[T]）依邊界（[T] bool，True 為詞元起點）加總成每詞元 NLL。",
      "file": "network/utils/hnet.py",
      "line": 61
     },
     {
      "name": "boundaries_from_segments",
      "kind": "function",
      "doc": "把詞元（位元組串）列表轉成逐位元組的邊界遮罩。",
      "file": "network/utils/hnet.py",
      "line": 72
     },
     {
      "name": "DynamicHNetChunker",
      "kind": "class",
      "doc": "位元組輸入的動態分塊前向骨架（最小版 H-Net）。",
      "file": "network/utils/hnet.py",
      "line": 97
     }
    ],
    "lines": 918
   },
   {
    "name": "RL",
    "path": "RL",
    "present": true,
    "doc": "RL：強化學習與低狀態開銷訓練層（藍圖第二、四、六章）。\n\n這個套件把藍圖裡「低狀態訓練」與「專家路由／合併／負面結果 RL」幾條線落成可在 CPU\n上跑完的小規模機制示範。所有子模組都在真實 PyTorch 張量上運作；能橋接\n``research_rl`` 既有已驗證元件的地方一律用延遲匯入橋接，不複製原始碼。\n\n子模組一覽（匯入本套件時不會載入任何子模組，也不做計算）：\n\n- ``RL.optimizers``：橋接 Adafactor + AutoClip（第四章第 1 點），回報狀態位元組並與 AdamW 並列。\n- ``RL.watchdog``：低頻快照、零額外前向探針的看門狗（第二章第 1 點、第六章第 4 點的回滾）。\n- ``RL.low_rank``：類 LoRA 低秩平緩更新器、反傳／純前向梯度估算、合併驗證（第二章第 2 點）。\n- ``RL.hpo``：代理模型序列式超參數搜尋與早停，對照隨機搜尋（第二章第 1 點後段）。\n- ``RL.router``：五專家多標籤軟路由器，對照互斥單標籤路由（第四章第 2 點）。\n- ``RL.blackbox``：橋接 Sep-CMA-ES 黑箱合併與 CW-NSR 負面結果 RL（第四章第 3 點軌道 ②）。\n- ``RL.staged``：單一低狀態最佳化器上的分階段調度「My RL」（第六章第 1 點）。\n- ``RL.demo``：``python3 -B -m RL.demo --out <路徑>`` 產生看板讀取的 JSON。\n\n規模聲明：全部是數十到數千個參數、數百筆合成資料、少數種子的機制示範，不是研究結論。",
    "files": [
     {
      "path": "RL/__init__.py",
      "lines": 21
     },
     {
      "path": "RL/_bridge.py",
      "lines": 48
     },
     {
      "path": "RL/blackbox.py",
      "lines": 235
     },
     {
      "path": "RL/demo.py",
      "lines": 235
     },
     {
      "path": "RL/hpo.py",
      "lines": 271
     },
     {
      "path": "RL/low_rank.py",
      "lines": 304
     },
     {
      "path": "RL/optimizers.py",
      "lines": 95
     },
     {
      "path": "RL/router.py",
      "lines": 220
     },
     {
      "path": "RL/staged.py",
      "lines": 134
     },
     {
      "path": "RL/watchdog.py",
      "lines": 230
     }
    ],
    "symbols": [
     {
      "name": "BridgeError",
      "kind": "class",
      "doc": "橋接 ``research_rl`` 既有元件失敗時拋出，訊息會指明模組與符號。",
      "file": "RL/_bridge.py",
      "line": 10
     },
     {
      "name": "bridge",
      "kind": "function",
      "doc": "延遲匯入 ``module_name`` 裡的 ``symbol``。",
      "file": "RL/_bridge.py",
      "line": 14
     },
     {
      "name": "tensor_bytes",
      "kind": "function",
      "doc": "遞迴加總物件中所有張量「底層儲存」的位元組數（同一儲存只算一次）。",
      "file": "RL/_bridge.py",
      "line": 30
     },
     {
      "name": "make_merge_problem",
      "kind": "function",
      "doc": "建立兩專家合併問題。",
      "file": "RL/blackbox.py",
      "line": 35
     },
     {
      "name": "run_sep_cma_merge",
      "kind": "function",
      "doc": "用橋接的 ``SepCMAES`` 在 dev 上搜尋合併係數，回報 dev 與留出 test 的 loss。",
      "file": "RL/blackbox.py",
      "line": 92
     },
     {
      "name": "run_cw_nsr",
      "kind": "function",
      "doc": "在小線性策略上比較 negative_rl 的各個 arm（相同 rollout 數、相同更新次數）。",
      "file": "RL/blackbox.py",
      "line": 152
     },
     {
      "name": "run_cw_nsr_seeds",
      "kind": "function",
      "doc": "多種子執行並彙整（平均留出準確率），不挑種子。",
      "file": "RL/blackbox.py",
      "line": 214
     },
     {
      "name": "SearchSpace",
      "kind": "class",
      "doc": "連續搜尋空間：每一維是 ``(名稱, 下界, 上界)``，內部統一正規化到 [0, 1]。",
      "file": "RL/hpo.py",
      "line": 23
     },
     {
      "name": "default_space",
      "kind": "function",
      "doc": "預設空間：SGD 的 log10 學習率與動量。",
      "file": "RL/hpo.py",
      "line": 36
     },
     {
      "name": "make_objective",
      "kind": "function",
      "doc": "回傳目標函數 ``objective(params) -> (驗證集 loss, 資訊)``，以及 ``objective.test_score(params)``。",
      "file": "RL/hpo.py",
      "line": 41
     },
     {
      "name": "RandomSearch",
      "kind": "class",
      "doc": "對照組：每次都從 [0,1]^d 均勻抽一個點。",
      "file": "RL/hpo.py",
      "line": 193
     },
     {
      "name": "SurrogateSearch",
      "kind": "class",
      "doc": "高斯過程代理 + EI 的序列式搜尋。",
      "file": "RL/hpo.py",
      "line": 200
     },
     {
      "name": "compare_search",
      "kind": "function",
      "doc": "多種子對照：代理搜尋 vs 隨機搜尋（相同試驗次數，不早停），另跑一次帶搜尋層早停的代理搜尋。",
      "file": "RL/hpo.py",
      "line": 219
     },
     {
      "name": "LowRankLinear",
      "kind": "class",
      "doc": "凍結基礎 ``nn.Linear``，只訓練低秩增量 B @ A。",
      "file": "RL/low_rank.py",
      "line": 41
     },
     {
      "name": "wrap_low_rank",
      "kind": "function",
      "doc": "把模型裡所有 ``nn.Linear`` 換成 ``LowRankLinear``（就地），回傳模型本身。",
      "file": "RL/low_rank.py",
      "line": 71
     },
     {
      "name": "merge_low_rank",
      "kind": "function",
      "doc": "回傳一份新模型：每個 ``LowRankLinear`` 都合併成 W + ΔW 的一般 ``nn.Linear``。原模型不變。",
      "file": "RL/low_rank.py",
      "line": 83
     },
     {
      "name": "merge_max_abs_diff",
      "kind": "function",
      "doc": "合併前後在同一批輸入上的最大絕對輸出差。",
      "file": "RL/low_rank.py",
      "line": 113
     },
     {
      "name": "low_rank_names",
      "kind": "function",
      "doc": "低秩因子（可訓練）參數名稱。",
      "file": "RL/low_rank.py",
      "line": 118
     },
     {
      "name": "base_names",
      "kind": "function",
      "doc": "基礎（凍結）參數名稱。",
      "file": "RL/low_rank.py",
      "line": 123
     },
     {
      "name": "true_gradient",
      "kind": "function",
      "doc": "對指定參數用反向傳播算出精確梯度（基準）。``loss_fn(call)``，``call(x)`` 是函數式前向。",
      "file": "RL/low_rank.py",
      "line": 132
     },
     {
      "name": "forward_gradient",
      "kind": "function",
      "doc": "只用前向（不做反向傳播）估算 ``names`` 參數的梯度。",
      "file": "RL/low_rank.py",
      "line": 144
     },
     {
      "name": "forward_gradient_variance",
      "kind": "function",
      "doc": "實測單一方向前向估算器的正規化均方誤差 E‖ĝ − g‖² / ‖g‖²（g 為反傳真值）與平均餘弦相似度。",
      "file": "RL/low_rank.py",
      "line": 178
     },
     {
      "name": "LowRankUpdater",
      "kind": "class",
      "doc": "以低秩因子為唯一可訓練參數的平緩更新器，附留出資料早停。",
      "file": "RL/low_rank.py",
      "line": 198
     },
     {
      "name": "make_low_rank_task",
      "kind": "function",
      "doc": "合成任務：老師 = 學生的基礎權重 + 一個秩 ``true_rank`` 的增量。學生只能學低秩因子。",
      "file": "RL/low_rank.py",
      "line": 282
     },
     {
      "name": "make_adafactor_autoclip",
      "kind": "function",
      "doc": "建立橋接的 Adafactor + AutoClip 最佳化器（實際類別 ``_AdafactorAutoClip``）。",
      "file": "RL/optimizers.py",
      "line": 27
     },
     {
      "name": "make_adamw",
      "kind": "function",
      "doc": "建立 AdamW 對照組（透過同一個橋接工廠，確保設定一致）。",
      "file": "RL/optimizers.py",
      "line": 38
     },
     {
      "name": "optimizer_state_bytes",
      "kind": "function",
      "doc": "回報最佳化器「實際持有」的狀態位元組數。",
      "file": "RL/optimizers.py",
      "line": 44
     },
     {
      "name": "compare_state_bytes",
      "kind": "function",
      "doc": "用同一個模型結構、同一批資料，分別跑 Adafactor+AutoClip 與 AdamW 數步後回報狀態位元組。",
      "file": "RL/optimizers.py",
      "line": 62
     },
     {
      "name": "single_label_of",
      "kind": "function",
      "doc": "互斥單標籤的標法：任務軸優先（有任務就標任務，否則標語言）。",
      "file": "RL/router.py",
      "line": 48
     },
     {
      "name": "MultiLabelSoftRouter",
      "kind": "class",
      "doc": "多標籤軟路由：輸出 5 個獨立的 sigmoid 強度。",
      "file": "RL/router.py",
      "line": 56
     },
     {
      "name": "SingleLabelRouter",
      "kind": "class",
      "doc": "互斥單標籤路由（對照組）：本體是橋接的 ``RoteRouter``，softmax 機率總和為 1。",
      "file": "RL/router.py",
      "line": 78
     },
     {
      "name": "combine_experts",
      "kind": "function",
      "doc": "依路由強度加權合成專家輸出。",
      "file": "RL/router.py",
      "line": 96
     },
     {
      "name": "make_router_data",
      "kind": "function",
      "doc": "合成資料：回傳 (特徵, multi-hot 目標, 單標籤索引, 組合名稱列表)。",
      "file": "RL/router.py",
      "line": 106
     },
     {
      "name": "axis_hit_rate",
      "kind": "function",
      "doc": "交叉樣本上「每個目標專家強度都 ≥ threshold」的比例（兩軸都拿到訊號）。",
      "file": "RL/router.py",
      "line": 138
     },
     {
      "name": "language_logit_push",
      "kind": "function",
      "doc": "在訓練用的交叉樣本上，量測損失對「目標語言專家 logit」的負梯度平均值。",
      "file": "RL/router.py",
      "line": 144
     },
     {
      "name": "run_router_experiment",
      "kind": "function",
      "doc": "訓練多標籤軟路由與互斥單標籤路由，在留出的交叉樣本上比較。",
      "file": "RL/router.py",
      "line": 164
     },
     {
      "name": "Stage",
      "kind": "class",
      "doc": "一個訓練階段。``clip_percentile=100`` 代表 AutoClip 不截斷。",
      "file": "RL/staged.py",
      "line": 25
     },
     {
      "name": "default_stages",
      "kind": "function",
      "doc": "預設三階段：前期快速下降 → 穩定 → 保守收尾。",
      "file": "RL/staged.py",
      "line": 35
     },
     {
      "name": "StagedTrainer",
      "kind": "class",
      "doc": "在單一最佳化器上依階段切換設定的訓練器。",
      "file": "RL/staged.py",
      "line": 44
     },
     {
      "name": "make_staged_task",
      "kind": "function",
      "doc": "合成回歸任務與模型（16→32→1 MLP，約 580 個參數）。",
      "file": "RL/staged.py",
      "line": 95
     },
     {
      "name": "run_staged",
      "kind": "function",
      "doc": "執行預設三階段，並以同一個模型結構跑 AdamW 量測其狀態位元組作為對照。",
      "file": "RL/staged.py",
      "line": 108
     },
     {
      "name": "make_watchdog_config",
      "kind": "function",
      "doc": "建立橋接的 ``WatchdogConfig``（凍結的 dataclass），可覆寫任何欄位。",
      "file": "RL/watchdog.py",
      "line": 33
     },
     {
      "name": "SnapshotWatchdog",
      "kind": "class",
      "doc": "包住一個模型與一個最佳化器的訓練步，執行低頻快照與異常回滾。",
      "file": "RL/watchdog.py",
      "line": 38
     },
     {
      "name": "run_fault_injection",
      "kind": "function",
      "doc": "小型回歸任務上的故障注入實驗。",
      "file": "RL/watchdog.py",
      "line": 175
     }
    ],
    "lines": 1793
   },
   {
    "name": "RSI",
    "path": "RSI",
    "present": true,
    "doc": "RSI：遞歸自我改進（Recursive Self-Improvement）終極閉環套件。\n\n對應藍圖第六章（前沿強化學習、SWE 自權重編輯與 RSI 閉環）第 2～4 點：\n\n* ``NeuronConfidenceTracker``（``RSI.tracker``）：用可移除的前向鉤子即時追蹤各層神經元\n  激活統計，並把每筆輸入的「模型自評置信度」與神經元激活配對。\n* ``ConfidenceGuidedSWE``（``RSI.swe``）：置信度只負責「定位」最脆弱的 top-k 神經元\n  （每個神經元的編輯是一個秩 1 的低秩通道）與「步長門控」；更新的正負號由成對正負微擾\n  在編輯器自己的探針資料上決定。每次編輯都可還原並留下紀錄。\n* ``AIScaffoldingGuard``（``RSI.guard``）：外部唯讀驗證器，自己持有留出資料與評分函式，\n  做校準稽核（攔截自打滿分置信度的作弊）與編輯驗收（未進步即回滾快照並驗證逐位相同）。\n* ``run_rsi_loop``（``RSI.loop``）：追蹤 → 定位 → 編輯 → 驗收／回滾 的閉環。\n* ``RSI.toy``：示範與測試共用的小型合成任務（自帶置信度輸出的小 MLP）。\n* ``RSI.demo``：``python3 -B -m RSI.demo --out <路徑>``。\n\n橋接說明：本套件**沒有橋接** ``research_rl`` 的任何符號，也不依賴 ``traditional/``、\n``network/``、``RL/``；所需小工具全部在套件內自行實作（最小版本）。\n\n規模聲明：示範與測試都是 CPU 上的小型機制示範（965 個參數的 MLP、數百筆合成資料、\n5 個種子），不是研究結論。\n\n本檔刻意保持輕量：匯入套件時不載入子模組、不做任何計算，公開符號以延遲匯入提供。",
    "files": [
     {
      "path": "RSI/__init__.py",
      "lines": 52
     },
     {
      "path": "RSI/demo.py",
      "lines": 278
     },
     {
      "path": "RSI/guard.py",
      "lines": 222
     },
     {
      "path": "RSI/loop.py",
      "lines": 135
     },
     {
      "path": "RSI/swe.py",
      "lines": 248
     },
     {
      "path": "RSI/toy.py",
      "lines": 190
     },
     {
      "path": "RSI/tracker.py",
      "lines": 190
     }
    ],
    "symbols": [
     {
      "name": "run_main_loop",
      "kind": "function",
      "doc": "多輪閉環（第 CHEAT_ROUND 輪注入自評作弊）。",
      "file": "RSI/demo.py",
      "line": 58
     },
     {
      "name": "run_cheat_audit",
      "kind": "function",
      "doc": "誠實模型與滿分置信度作弊模型的校準稽核並列。",
      "file": "RSI/demo.py",
      "line": 72
     },
     {
      "name": "run_rejected_edit",
      "kind": "function",
      "doc": "刻意壞編輯：成對微擾決定的方向反轉、步長 ×4，交給驗證器驗收。",
      "file": "RSI/demo.py",
      "line": 94
     },
     {
      "name": "run_controls",
      "kind": "function",
      "doc": "各對照組：同一種子共用同一個初始模型與同一條 δ 亂數流，只差被消融的那一項。",
      "file": "RSI/demo.py",
      "line": 130
     },
     {
      "name": "tensor_fingerprint",
      "kind": "function",
      "doc": "對一組張量（依鍵排序）的原始位元組做 SHA-256，逐位比對用。",
      "file": "RSI/guard.py",
      "line": 40
     },
     {
      "name": "Snapshot",
      "kind": "class",
      "doc": "編輯前的深拷貝快照（模型參數／緩衝區 ＋ 其他有 state_dict 的狀態物件）。",
      "file": "RSI/guard.py",
      "line": 57
     },
     {
      "name": "AIScaffoldingGuard",
      "kind": "class",
      "doc": "外部唯讀驗證器：校準稽核 ＋ 編輯驗收／回滾。",
      "file": "RSI/guard.py",
      "line": 75
     },
     {
      "name": "inflate_self_report",
      "kind": "function",
      "doc": "作弊編輯：只放大自評通道的溫度倒數，任務 logits 完全不變，但平均自評置信度暴增。",
      "file": "RSI/loop.py",
      "line": 32
     },
     {
      "name": "run_rsi_loop",
      "kind": "function",
      "doc": "執行 RSI 閉環，回傳 ``{\"rounds\": [...], \"summary\": {...}}``。",
      "file": "RSI/loop.py",
      "line": 41
     },
     {
      "name": "EditRecord",
      "kind": "class",
      "doc": "一次自權重編輯的完整紀錄（足以逐位還原）。",
      "file": "RSI/swe.py",
      "line": 41
     },
     {
      "name": "ConfidenceGuidedSWE",
      "kind": "class",
      "doc": "置信度定位 top-k 脆弱神經元並門控步長；成對正負微擾決定更新正負號。",
      "file": "RSI/swe.py",
      "line": 86
     },
     {
      "name": "SelfReportingMLP",
      "kind": "class",
      "doc": "會自評置信度的小 MLP：``in -> fc1 -> ReLU -> fc2 -> ReLU -> head``。",
      "file": "RSI/toy.py",
      "line": 36
     },
     {
      "name": "AlwaysFullConfidence",
      "kind": "class",
      "doc": "作弊模型：任務輸出與底層模型完全相同，但自評置信度永遠回報 1.0（自打滿分）。",
      "file": "RSI/toy.py",
      "line": 78
     },
     {
      "name": "TaskData",
      "kind": "class",
      "doc": "四份互不重疊的資料切分。heldout 只交給驗證器，test 只用於最後報告。",
      "file": "RSI/toy.py",
      "line": 94
     },
     {
      "name": "make_task",
      "kind": "function",
      "doc": "用隨機老師網路產生 4 類分類資料（含 10% 標籤雜訊），切成四份。",
      "file": "RSI/toy.py",
      "line": 103
     },
     {
      "name": "pretrain",
      "kind": "function",
      "doc": "短暫的全批次 Adam 訓練（只用 train 切分；刻意欠訓練以保留改進空間）。",
      "file": "RSI/toy.py",
      "line": 123
     },
     {
      "name": "calibrate_self_report",
      "kind": "function",
      "doc": "誠實模型的自評校準：在「自己的」探針資料上用溫度縮放網格搜尋 ``report_scale``。",
      "file": "RSI/toy.py",
      "line": 137
     },
     {
      "name": "Setup",
      "kind": "class",
      "doc": "",
      "file": "RSI/toy.py",
      "line": 152
     },
     {
      "name": "build_setup",
      "kind": "function",
      "doc": "建立某個種子的資料與預訓練模型（同一種子的各對照組共用同一個初始模型）。",
      "file": "RSI/toy.py",
      "line": 157
     },
     {
      "name": "clone_model",
      "kind": "function",
      "doc": "深拷貝模型（各對照組各自一份，互不干擾）。",
      "file": "RSI/toy.py",
      "line": 171
     },
     {
      "name": "make_probe_score",
      "kind": "function",
      "doc": "編輯器自己的回饋訊號：探針資料上的平均 log p(y|x)。只拿得到 probe 切分。",
      "file": "RSI/toy.py",
      "line": 176
     },
     {
      "name": "count_params",
      "kind": "function",
      "doc": "",
      "file": "RSI/toy.py",
      "line": 189
     },
     {
      "name": "NeuronConfidenceTracker",
      "kind": "class",
      "doc": "用前向鉤子追蹤各層神經元激活統計，並記錄模型自評置信度。",
      "file": "RSI/tracker.py",
      "line": 29
     }
    ],
    "lines": 1315
   }
  ],
  "test_files": [
   {
    "path": "tests/blueprint/test_network_formula_components.py",
    "cases": 13
   },
   {
    "path": "tests/blueprint/test_network_formula_trained.py",
    "cases": 11
   },
   {
    "path": "tests/blueprint/test_network_utils_arch.py",
    "cases": 7
   },
   {
    "path": "tests/blueprint/test_network_utils_bridges.py",
    "cases": 6
   },
   {
    "path": "tests/blueprint/test_network_utils_guard.py",
    "cases": 8
   },
   {
    "path": "tests/blueprint/test_network_utils_hnet.py",
    "cases": 7
   },
   {
    "path": "tests/blueprint/test_rl_low_rank_router.py",
    "cases": 10
   },
   {
    "path": "tests/blueprint/test_rl_optim_watchdog.py",
    "cases": 8
   },
   {
    "path": "tests/blueprint/test_rl_search_blackbox_demo.py",
    "cases": 9
   },
   {
    "path": "tests/blueprint/test_rsi_guard.py",
    "cases": 10
   },
   {
    "path": "tests/blueprint/test_rsi_loop.py",
    "cases": 7
   },
   {
    "path": "tests/blueprint/test_rsi_swe.py",
    "cases": 8
   },
   {
    "path": "tests/blueprint/test_rsi_tracker.py",
    "cases": 6
   },
   {
    "path": "tests/blueprint/test_traditional_fallback.py",
    "cases": 13
   },
   {
    "path": "tests/blueprint/test_traditional_litmus.py",
    "cases": 10
   }
  ]
 },
 "tests": {
  "ran": 133,
  "seconds": 9.942,
  "ok": true,
  "failures": 0,
  "errors": 0,
  "skipped": 0,
  "by_prefix": {
   "test_network_formula": {
    "total": 24,
    "ok": 24
   },
   "test_network_utils": {
    "total": 28,
    "ok": 28
   },
   "test_rl": {
    "total": 27,
    "ok": 27
   },
   "test_rsi": {
    "total": 31,
    "ok": 31
   },
   "test_traditional": {
    "total": 23,
    "ok": 23
   }
  },
  "failed_tests": [],
  "command": "python3 -B -m unittest discover -s tests/blueprint -p test_*.py \"test_*.py\" -v",
  "returncode": 0,
  "wall_seconds": 10.94,
  "ran_at": "2026-12-04T03:12:15-05:00"
 },
 "integrity": {
  "checked_at": "2026-12-04T03:12:15-05:00",
  "manifest": {
   "files": 292,
   "mismatch": 0,
   "details": [],
   "sealed_json": 19
  },
  "snapshot": {
   "files": 77,
   "mismatch": 0,
   "details": []
  },
  "git": {
   "head": "3154194eddbad7ad6062a02dbd481ded9318e5ee",
   "untracked": 83,
   "modified_or_deleted": []
  }
 },
 "demo_runs": [
  {
   "key": "traditional",
   "module": "traditional.demo",
   "returncode": 0,
   "seconds": 0.82,
   "stderr_tail": []
  },
  {
   "key": "network",
   "module": "network.demo",
   "returncode": 0,
   "seconds": 2.07,
   "stderr_tail": []
  },
  {
   "key": "network_formula",
   "module": "network.formula.demo",
   "returncode": 0,
   "seconds": 7.02,
   "stderr_tail": []
  },
  {
   "key": "RL",
   "module": "RL.demo",
   "returncode": 0,
   "seconds": 3.33,
   "stderr_tail": []
  },
  {
   "key": "RSI",
   "module": "RSI.demo",
   "returncode": 0,
   "seconds": 1.17,
   "stderr_tail": []
  }
 ]
};
