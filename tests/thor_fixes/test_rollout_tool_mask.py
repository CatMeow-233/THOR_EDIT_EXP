# -*- coding: utf-8 -*-
"""
F005 回歸測試：多輪工具呼叫時，tool_output_mask 必須正好遮住沙盒輸出。

依 stop=['```'] 的流程，模型寫開頭 fence 時就會先停一次，所以工具呼叫最早在第二輪
才被偵測到。原本的 mask 只用「本輪」長度，沒有加上前面各輪累積的長度，
導致被遮的是程式碼，真正的沙盒 stdout 反而留在 loss 裡；起點也少算了
observation 開頭的 '\\n'。
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _loader  # noqa: E402

HAS_TORCH = _loader.has_module("torch")
if HAS_TORCH:
    import _rollout_harness as H  # noqa: E402


def _masked_text(response_ids, mask):
    """把 mask==0 的 token 依連續區段解碼成字串清單。"""
    segs, cur = [], ""
    for tid, m in zip(response_ids, mask.tolist()):
        if m == 0:
            cur += chr(tid)
        elif cur:
            segs.append(cur)
            cur = ""
    if cur:
        segs.append(cur)
    return segs


@unittest.skipUnless(HAS_TORCH, "需要 torch（CPU）")
class TestToolOutputMask(unittest.TestCase):
    # 真實流程：先停在開頭 fence，下一輪才寫完程式碼並觸發工具；共兩次工具呼叫
    ROUNDS = [
        [("Let me compute.\n```", "stop", "```")],
        [("python\nprint(1+1)\n```", "stop", "```")],
        [("Next step.\n```", "stop", "```")],
        [("python\nprint(3*3)\n```", "stop", "```")],
        [("So the answer is \\boxed{11}.", "stop", None)],
    ]

    def test_two_tool_calls_mask_exactly_sandbox_output(self):
        ro, ids, masks, passes = H.run(self.ROUNDS, num_llm_calls_available=3)
        resp_ids, mask = ids[0], masks[0]
        text = "".join(chr(t) for t in resp_ids)
        # 前提：沙盒輸出確實被接進回應
        self.assertIn("```output\n2\n```\n", text)
        self.assertIn("```output\n9\n```\n", text)
        # 被遮的只能是兩段沙盒輸出（```output 標記之後到 OBS_END 結束）
        self.assertEqual(_masked_text(resp_ids, mask), ["\n2\n```\n", "\n9\n```\n"])
        # 模型自己寫的程式碼全部保留在 loss 內（mask==1）
        for code in ("print(1+1)", "print(3*3)"):
            start = text.index(code)
            self.assertTrue(all(v == 1 for v in mask[start:start + len(code)].tolist()),
                            "程式碼 %r 被誤遮" % code)
        self.assertEqual(passes.tolist(), [1])

    def test_pass_rate_branch_mask_is_empty(self):
        # 通過率優化分支不接 observation，所以不應遮任何 token
        rounds = [[("python\nprint(1)\n```", "stop", "```")]]
        ro, ids, masks, passes = H.run(rounds, num_llm_calls_available=3, pass_rate_optimization=True)
        self.assertTrue(all(v == 1 for v in masks[0].tolist()))


if __name__ == "__main__":
    unittest.main()
