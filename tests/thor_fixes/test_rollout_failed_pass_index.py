# -*- coding: utf-8 -*-
"""
F032 回歸測試（超出原授權範圍、可單獨捨棄的提交）：

generate_sequences 在通過率優化分支用
    failed_pass_index = torch.nonzero(execution_passes == 0).squeeze().tolist()
挑出執行失敗的樣本。恰好只有一條失敗時，nonzero 的形狀是 [1, 1]，squeeze() 後變成 0 維，
tolist() 回傳 int，下一行 len(failed_pass_index) 丟出 TypeError。預設啟動腳本開啟通過率優化，
所以在 5090 上很快會遇到。

做法：從真檔案取出「failed_pass_index = ...」到「isinstance(failed_pass_index, int)」那一段
原始碼（照原樣，只去掉縮排），配上最小的假變數執行。
"""
import os
import random
import sys
import textwrap
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _loader  # noqa: E402

HAS_TORCH = _loader.has_module("torch")
REL = os.path.join("verl", "workers", "rollout", "vllm_rollout", "vllm_rollout_spmd.py")


def _segment():
    lines = _loader.read_source(REL).splitlines()
    start = next(i for i, l in enumerate(lines)
                 if l.strip().startswith("failed_pass_index = torch.nonzero(execution_passes == 0)"))
    end = next(i for i in range(start, len(lines))
               if "isinstance(failed_pass_index, int)" in lines[i])
    return textwrap.dedent("\n".join(lines[start:end + 1]))


@unittest.skipUnless(HAS_TORCH, "需要 torch（CPU）")
class TestFailedPassIndex(unittest.TestCase):
    def _run(self, passes, masks=None):
        import torch
        ns = {"torch": torch, "random": random,
              "execution_passes": torch.tensor(passes, dtype=torch.long),
              "tool_output_masks": masks if masks is not None else [torch.ones(3) for _ in passes]}
        exec(_segment(), ns)
        return ns["failed_pass_index"]

    def test_exactly_one_failure(self):
        # 修改前：TypeError: object of type 'int' has no len()
        self.assertEqual(self._run([1, 0, 1]), [1])

    def test_several_failures(self):
        self.assertEqual(self._run([0, 1, 0, 0]), [0, 2, 3])

    def test_no_failure_falls_back_to_one_sample(self):
        import torch
        masks = [torch.ones(3), torch.tensor([1.0, 0.0, 1.0]), torch.ones(3)]
        self.assertEqual(self._run([1, 1, 1], masks), [1])  # 只有含程式碼（mask 有 0）的那條可選

    def test_no_tool_calls_samples_one_response(self):
        indices = self._run([1, 1])
        self.assertEqual(len(indices), 1)
        self.assertIn(indices[0], (0, 1))

    def test_single_response_without_tool_calls(self):
        self.assertEqual(self._run([1]), [0])

    def test_empty_batch_has_no_candidate(self):
        self.assertEqual(self._run([]), [])


if __name__ == "__main__":
    unittest.main()
