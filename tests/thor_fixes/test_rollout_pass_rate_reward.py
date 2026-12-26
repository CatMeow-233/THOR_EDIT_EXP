# -*- coding: utf-8 -*-
"""
F020 回歸測試：通過率優化分支（pass_rate_optimization=True）中，沒有任何程式碼
執行紀錄的樣本不可拿到 1.0。

下游 naive.py:66 對 pass_optim 列直接以 execution_passes 當獎勵，所以原本
「直接 eos」「長度截斷」「停在 ``` 但抽不出程式碼」都拿到和成功執行一樣的 1，
執行失敗的反而拿 0，形成獎勵駭客。

同時確認非通過率路徑（主採樣）的行為不變：沒寫程式碼的樣本仍是 1
（主路徑在 599 行用 == 0 挑失敗樣本、802 行用 == 1 保留，靠這個 1 運作）。
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _loader  # noqa: E402

HAS_TORCH = _loader.has_module("torch")
if HAS_TORCH:
    import torch  # noqa: E402
    import _rollout_harness as H  # noqa: E402


@unittest.skipUnless(HAS_TORCH, "需要 torch（CPU）")
class TestPassRateReward(unittest.TestCase):
    def test_pass_rate_branch_no_execution_gets_zero(self):
        # n=4：成功程式碼、報錯程式碼、直接 eos、長度截斷
        rounds = [[
            ("python\nprint(1)\n```", "stop", "```"),
            ("python\nraise ValueError\n```", "stop", "```"),
            ("so \\boxed{3}", "stop", None),
            ("blah blah blah", "length", None),
        ]]
        ro, ids, masks, passes = H.run(rounds, n=4, num_llm_calls_available=3,
                                       pass_rate_optimization=True)
        self.assertEqual(passes.tolist(), [1, 0, 0, 0])

    def test_pass_rate_branch_unparsable_code_gets_zero(self):
        # 停在 ``` 但抽不出可解析的 python 區塊 → 沒有執行紀錄 → 0
        rounds = [[
            ("just text then fence\n```", "stop", "```"),
            ("python\nprint(2)\n```", "stop", "```"),
        ], [("still no program", "stop", None)]]
        ro, ids, masks, passes = H.run(rounds, n=2, num_llm_calls_available=3,
                                       pass_rate_optimization=True)
        self.assertEqual(passes.tolist(), [0, 1])

    def test_main_path_unchanged_no_code_still_one(self):
        # 非通過率路徑：沒寫程式碼直接結束的樣本，行為維持 1（修改前後都應通過）
        rounds = [[("so \\boxed{3}", "stop", None), ("long", "length", None)]]
        ro, ids, masks, passes = H.run(rounds, n=2, num_llm_calls_available=3,
                                       pass_rate_optimization=False)
        self.assertEqual(passes.tolist(), [1, 1])

    def test_main_path_pure_text_not_treated_as_failure(self):
        # 主採樣（pass_rate_optimization=False）：一條純文字作答、一條寫程式成功、一條寫程式失敗。
        # 純文字必須是 1（第 601 行 == 0 不會把它當失敗挑去重生，第 804 行 == 1 會保留它）；
        # 乙把預設無條件改成 0.0，這裡會得到 [0, 1, 0]。
        rounds = [
            [("The answer is \\boxed{4}.", "stop", None),
             ("Let me check.\n```", "stop", "```"),
             ("Try code.\n```", "stop", "```")],
            [("python\nprint(2+2)\n```", "stop", "```"),
             ("python\nraise ValueError\n```", "stop", "```")],
            [("So \\boxed{4}.", "stop", None)],
        ]
        ro, ids, masks, passes = H.run(rounds, n=3, num_llm_calls_available=3,
                                       pass_rate_optimization=False)
        self.assertEqual(passes.tolist(), [1, 1, 0])
        self.assertEqual(passes.dtype, torch.long)  # 維持 long，不改 float32
        self.assertEqual((passes == 0).nonzero().view(-1).tolist(), [2])  # 只有真的執行失敗的被挑出

    def test_text_only_mode_pure_text_is_one(self):
        # num_llm_calls_available=0（純文字模式）：所有樣本都沒寫程式，仍須全為 1，否則 filter_code 會整批丟棄
        rounds = [[("so \\boxed{3}", "stop", None), ("so \\boxed{5}", "stop", None)]]
        ro, ids, masks, passes = H.run(rounds, n=2, num_llm_calls_available=0,
                                       pass_rate_optimization=False)
        self.assertEqual(passes.tolist(), [1, 1])


if __name__ == "__main__":
    unittest.main()
