"""RL 套件共用的小工具：延遲橋接匯入與張量位元組計數。

這裡不依賴 ``traditional/``、``network/``、``RSI/``（它們同時在開發中），
需要的工具都在 RL 套件內自己實作。
"""

import importlib


class BridgeError(ImportError):
    """橋接 ``research_rl`` 既有元件失敗時拋出，訊息會指明模組與符號。"""


def bridge(module_name, symbol):
    """延遲匯入 ``module_name`` 裡的 ``symbol``。

    只有在真正需要時才匯入，失敗時丟出清楚的 ``BridgeError``，
    讓 RL 套件其他功能仍可正常匯入與使用。
    """
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:  # noqa: BLE001 — 任何匯入失敗都轉成清楚的橋接錯誤
        raise BridgeError(f"無法匯入橋接模組 {module_name}（要取 {symbol}）：{type(exc).__name__}: {exc}") from exc
    try:
        return getattr(module, symbol)
    except AttributeError as exc:
        raise BridgeError(f"橋接模組 {module_name} 沒有符號 {symbol}") from exc


def tensor_bytes(obj, _seen=None):
    """遞迴加總物件中所有張量「底層儲存」的位元組數（同一儲存只算一次）。"""
    import torch

    seen = set() if _seen is None else _seen
    total = 0
    if isinstance(obj, torch.Tensor):
        storage = obj.untyped_storage()
        key = (str(obj.device), storage.data_ptr(), storage.nbytes())
        if key not in seen:
            seen.add(key)
            total += storage.nbytes()
    elif isinstance(obj, dict):
        for value in obj.values():
            total += tensor_bytes(value, seen)
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            total += tensor_bytes(value, seen)
    return total
