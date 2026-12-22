# -*- coding: utf-8 -*-
"""
Loads the real verl/protocol.py (DataProto) on a host without tensordict, pandas
and ray, for tests/thor_perf.

The stand-in TensorDict below implements only what DataProto uses on the reward
path of RayPPOTrainer.fit: construction from a dict with a batch size, indexing by
key, by row and by an index tensor, item assignment, keys/items, len and
torch.cat along dim 0. The DataProto code itself (indexing, select_idxs, concat,
reorder, union) is the repository's.
"""
import importlib.util
import sys
import types
from unittest import mock

import _harness as H


class TensorDict:

    def __init__(self, source=None, batch_size=None):
        import torch
        self._d = dict(source or {})
        self.batch_size = torch.Size(batch_size if batch_size is not None else [])

    def keys(self):
        return self._d.keys()

    def items(self):
        return self._d.items()

    def __len__(self):
        return self.batch_size[0]

    def __contains__(self, k):
        return k in self._d

    def __setitem__(self, k, v):
        assert isinstance(k, str)
        self._d[k] = v

    def __getitem__(self, k):
        if isinstance(k, str):
            return self._d[k]
        out = {key: v[k] for key, v in self._d.items()}
        first = next(iter(out.values()))
        bs = first.shape[:len(self.batch_size)] if first.dim() >= len(self.batch_size) else ()
        if isinstance(k, int):
            bs = ()
        return TensorDict(out, batch_size=bs)

    @classmethod
    def __torch_function__(cls, func, types_, args=(), kwargs=None):
        import torch
        kwargs = kwargs or {}
        if func is torch.cat:
            tds = args[0]
            dim = kwargs.get("dim", args[1] if len(args) > 1 else 0)
            assert dim == 0
            keys = list(tds[0].keys())
            for td in tds:
                assert list(td.keys()) == keys, "TensorDicts with different keys"
            out = {k: torch.cat([td[k] for td in tds], dim=0) for k in keys}
            return TensorDict(out, batch_size=[sum(td.batch_size[0] for td in tds)])
        return NotImplemented


class _DataFrame:

    def __init__(self, a):
        self.a = a

    def equals(self, other):
        import numpy as np
        return self.a.shape == other.a.shape and bool(np.all(self.a == other.a))


def load_protocol():
    """The real verl/protocol.py module, with the stand-ins above."""
    H.install()
    td = types.ModuleType("tensordict")
    td.TensorDict = TensorDict
    td.__version__ = "0.0-standin"
    td.set_lazy_legacy = lambda flag: types.SimpleNamespace(set=lambda: None)
    pd = types.ModuleType("pandas")
    pd.DataFrame = _DataFrame
    ray = types.ModuleType("ray")
    ray.ObjectRef = object
    ray.get = lambda x: x
    with mock.patch.dict(sys.modules, {"tensordict": td, "pandas": pd, "ray": ray}):
        spec = importlib.util.spec_from_file_location("thor_perf_verl_protocol", H.repo_path("verl", "protocol.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return mod


def load_naive_reward_manager():
    """The real verl/workers/reward_manager/naive.py (NaiveRewardManager)."""
    H.install()
    sys.modules.setdefault("verl.workers.reward_manager",
                           H._pkg("verl.workers.reward_manager", "verl", "workers", "reward_manager"))
    spec = importlib.util.spec_from_file_location("thor_perf_naive_reward",
                                                  H.repo_path("verl", "workers", "reward_manager", "naive.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.NaiveRewardManager
