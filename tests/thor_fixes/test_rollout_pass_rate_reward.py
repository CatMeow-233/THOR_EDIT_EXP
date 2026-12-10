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
        ]]
        ro, ids, masks, passes = H.run(rounds, n=2, num_llm_calls_available=3,
                                       pass_rate_optimization=True)
        self.assertEqual(passes.tolist(), [0, 1])

    def test_main_path_unchanged_no_code_still_one(self):
        # 非通過率路徑：沒寫程式碼直接結束的樣本，行為維持 1（修改前後都應通過）
        rounds = [[("so \\boxed{3}", "stop", None), ("long", "length", None)]]
        ro, ids, masks, passes = H.run(rounds, n=2, num_llm_calls_available=3,
                                       pass_rate_optimization=False)
        self.assertEqual(passes.tolist(), [1, 1])


if __name__ == "__main__":
    unittest.main()
