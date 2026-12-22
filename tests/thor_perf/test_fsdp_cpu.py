# -*- coding: utf-8 -*-
"""
V3 under FSDP1 (use_orig_params=False, as fsdp_workers.py builds the actor) on CPU
with the gloo backend:

- world size 1 (FSDP falls back to NO_SHARD) and world size 2 (FULL_SHARD);
- lm_head owned by the root FSDP unit, or wrapped as its own FSDP unit;
- tied head (root-owned only: FSDP1 cannot split a tied weight across units).

For each case the fused and the stock path run two optimizer steps from the same
start. Per-rank log-probs and the local flat-parameter gradient shards must agree
to < 1e-12 (FP64) at both steps. The second step fails if FSDP's root
pre-backward hook was not attached (its post-backward bookkeeping would be left
in the wrong state).
"""
import os
import socket
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _harness as H  # noqa: E402

HAS_TORCH = H.has_module("torch")


def _free_port():
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _worker(rank, world, port, case, queue):
    import torch
    import torch.distributed as dist
    torch.set_num_threads(1)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, ShardingStrategy
        from torch.distributed.fsdp.wrap import ModuleWrapPolicy
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import _harness as Hw
        out = {}
        for name, fused in (("stock", None), ("fused", dict(chunk_size=3))):
            model = Hw.tiny_lm(tied=case["tied"], dtype=torch.float64, seed=0)
            # wrap_head: every nn.Linear (mix and lm_head) is its own FSDP unit; else one root unit
            wrap = {torch.nn.Linear} if case["wrap_head"] else None
            fsdp = FSDP(model,
                        device_id=torch.device("cpu"),
                        use_orig_params=False,
                        sharding_strategy=ShardingStrategy.FULL_SHARD,
                        auto_wrap_policy=ModuleWrapPolicy(wrap) if wrap else None)
            actor = Hw.make_actor(fsdp, fused=fused)
            opt = torch.optim.SGD(fsdp.parameters(), lr=0.05)
            steps = []
            for it in range(2):
                mb = Hw.micro_batch(batch=3, seed=100 + 10 * rank + it)
                opt.zero_grad(set_to_none=True)
                ent, lp = actor._forward_micro_batch(dict(mb), temperature=0.9)
                (lp.sum() + 0.2 * ent.sum()).backward()
                grads = [p.grad.detach().clone() for p in fsdp.parameters()]
                steps.append((lp.detach().clone(), ent.detach().clone(), grads))
                opt.step()
            out[name] = steps
        diffs = []
        for (ls, es, gs), (lf, ef, gf) in zip(out["stock"], out["fused"]):
            d = max((ls - lf).abs().max().item(), (es - ef).abs().max().item())
            for a, b in zip(gs, gf):
                d = max(d, (a - b).abs().max().item() / max(1.0, a.abs().max().item()))
            diffs.append(d)
        queue.put((rank, diffs, None))
    except Exception as e:  # report instead of hanging the parent
        import traceback
        queue.put((rank, None, traceback.format_exc()))
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(HAS_TORCH, "needs torch (CPU)")
class TestFusedUnderFSDP(unittest.TestCase):

    def _run(self, world, case):
        import torch.multiprocessing as mp
        ctx = mp.get_context("spawn")
        q = ctx.SimpleQueue()
        mp.start_processes(_worker, args=(world, _free_port(), case, q), nprocs=world, join=True,
                           start_method="spawn")
        res = [q.get() for _ in range(world)]
        for rank, diffs, err in res:
            self.assertIsNone(err, err)
            print(f"\n[fsdp world={world} {case}] rank {rank}: max diff per step {diffs}")
            for d in diffs:
                self.assertLess(d, 1e-12)

    def test_world1_root_owned_head(self):
        self._run(1, dict(tied=False, wrap_head=False))

    def test_world2_root_owned_head_untied_and_tied(self):
        for tied in (False, True):
            with self.subTest(tied=tied):
                self._run(2, dict(tied=tied, wrap_head=False))

    def test_world2_head_in_its_own_unit(self):
        self._run(2, dict(tied=False, wrap_head=True))


if __name__ == "__main__":
    unittest.main()
