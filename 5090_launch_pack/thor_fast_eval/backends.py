"""Backend presets and persistent HTTP/1.1 Keep-Alive client for THOR Fast Eval.

Stdlib-only implementation supporting:
  - surogate (`surogate serve`, ideal for TLC-folded base checkpoints via /v1/completions)
  - sglang (with optional /flush_cache and /update_weights_from_disk helpers for RLVR)
  - vllm
  - mlx (`mlx_lm.server` / `vllm-mlx`)
  - openai (generic OpenAI-compatible API, key read exclusively from environment variables)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import http.client
import json
import logging
import os
import random
import re
import ssl
import threading
import time
from typing import Any
from urllib.parse import urlparse

_LOGGER = logging.getLogger(__name__)

RETRIABLE_STATUS_CODES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})

_CHAT_MODEL_HINT_RE = re.compile(
    r"(?:^|[/_\-.\s])(instruct|chat|it|gpt|claude|o1|o3|r1)(?:$|[/_\-.\s])",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class BackendPreset:
    """Default connection and routing profile for a serving engine."""

    name: str
    default_base_url: str
    default_model: str
    default_mode: str  # "auto" | "completions" | "chat"
    description: str


BACKEND_PRESETS: dict[str, BackendPreset] = {
    "surogate": BackendPreset(
        name="surogate",
        default_base_url="http://127.0.0.1:8080/v1",
        default_model="surogate",
        default_mode="completions",
        description="invergent-ai/surogate (`surogate serve`), high-throughput CUDA/5090 server",
    ),
    "sglang": BackendPreset(
        name="sglang",
        default_base_url="http://127.0.0.1:30000/v1",
        default_model="auto",
        default_mode="auto",
        description="SGLang RadixAttention server with RLVR cache/weight update endpoints",
    ),
    "vllm": BackendPreset(
        name="vllm",
        default_base_url="http://127.0.0.1:8000/v1",
        default_model="auto",
        default_mode="auto",
        description="vLLM OpenAI-compatible high-concurrency server",
    ),
    "mlx": BackendPreset(
        name="mlx",
        default_base_url="http://127.0.0.1:8080/v1",
        default_model="auto",
        default_mode="auto",
        description="Apple Silicon mlx_lm.server / vllm-mlx OpenAI-compatible server",
    ),
    "openai": BackendPreset(
        name="openai",
        default_base_url="https://api.openai.com/v1",
        default_model="auto",
        default_mode="chat",
        description="Generic OpenAI-compatible endpoint (API key loaded from env var only)",
    ),
}


def surogate_serve_command(
    model_dir: str = "<MODEL_OR_TLC_BASE_DIR>",
    *,
    served_model_name: str = "surogate",
    port: int = 8080,
    max_model_len: int = 4096,
    max_num_seqs: int = 64,
    kv_capacity: str = "auto",
) -> str:
    """Return the exact recommended `surogate serve` command line."""
    return (
        f"surogate serve {model_dir} "
        f"--served-model-name {served_model_name} "
        f"--port {port} "
        f"--max-model-len {max_model_len} "
        f"--max-num-seqs {max_num_seqs} "
        f"--kv-capacity {kv_capacity}"
    )


def _normalize_base_url(base_url: str) -> str:
    url = base_url.strip().rstrip("/")
    if not url:
        raise ValueError("base_url must not be empty")
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"invalid base_url: {base_url!r}")
    return url


def _server_root_url(base_url: str) -> str:
    """Strip trailing /v1 from an OpenAI base URL to obtain admin endpoint root."""
    url = _normalize_base_url(base_url)
    if url.endswith("/v1"):
        return url[:-3]
    return url


@dataclass
class BackendConfig:
    """Configuration for BackendClient. API keys are resolved only from env vars."""

    backend: str = "surogate"
    base_url: str | None = None
    model: str | None = None
    mode: str = "auto"  # "auto" | "completions" | "chat"
    api_key_env: str = "OPENAI_API_KEY"
    timeout_s: float = 120.0
    max_retries: int = 5
    retry_base_delay_s: float = 0.08
    retry_max_delay_s: float = 8.0
    verify_tls: bool = True
    extra_headers: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        key = self.backend.strip().lower()
        if key not in BACKEND_PRESETS:
            raise ValueError(
                f"unknown backend {self.backend!r}; expected one of {sorted(BACKEND_PRESETS)}"
            )
        self.backend = key
        preset = BACKEND_PRESETS[key]
        if not self.base_url:
            if key == "openai" and os.environ.get("OPENAI_BASE_URL"):
                self.base_url = os.environ["OPENAI_BASE_URL"]
            else:
                self.base_url = preset.default_base_url
        self.base_url = _normalize_base_url(self.base_url)
        if not self.model:
            self.model = preset.default_model
        if self.mode not in ("auto", "completions", "chat"):
            raise ValueError(f"invalid mode {self.mode!r}; expected 'auto', 'completions', or 'chat'")
        if self.timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        if self.max_retries < 0:
            raise ValueError("max_retries must be >= 0")

    def resolve_api_key(self) -> str | None:
        """Read API key strictly from environment variable (never persisted or logged)."""
        if not self.api_key_env:
            return None
        val = os.environ.get(self.api_key_env)
        return val.strip() if val and val.strip() else None

    def to_safe_dict(self) -> dict[str, Any]:
        """Serialize configuration without ever exposing secrets."""
        return {
            "backend": self.backend,
            "base_url": self.base_url,
            "model": self.model,
            "mode": self.mode,
            "api_key_env": self.api_key_env,
            "api_key_configured": self.resolve_api_key() is not None,
            "timeout_s": self.timeout_s,
            "max_retries": self.max_retries,
        }


@dataclass(frozen=True)
class GenerationParams:
    """Sampling and generation parameters passed to /v1/completions or /v1/chat/completions."""

    max_tokens: int = 512
    temperature: float = 0.0
    top_p: float = 1.0
    stop: tuple[str, ...] = ()
    seed: int | None = None
    n: int = 1
    logprobs: int | None = None
    system_prompt: str | None = None
    extra_body: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GenerationChoice:
    """Single choice returned by an OpenAI-compatible server."""

    index: int
    text: str
    finish_reason: str | None = None
    logprobs: Any = None


@dataclass(frozen=True)
class GenerationResponse:
    """Structured response and telemetry from a single HTTP generation request."""

    ok: bool
    mode: str
    model: str
    choices: tuple[GenerationChoice, ...]
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    usage_estimated: bool
    latency_ms: float
    ttft_or_req_ms: float
    retries: int
    status_code: int | None = None
    error: str | None = None

    @property
    def text(self) -> str:
        return self.choices[0].text if self.choices else ""

    @property
    def finish_reason(self) -> str | None:
        return self.choices[0].finish_reason if self.choices else None


class BackendRequestError(RuntimeError):
    """Raised when an HTTP request fails after exhausting retries."""

    def __init__(self, message: str, *, status_code: int | None = None, retries: int = 0) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retries = retries


class _KeepAlivePool:
    """Worker-local persistent HTTP/1.1 Keep-Alive connection pool."""

    def __init__(self, timeout_s: float, verify_tls: bool = True) -> None:
        self._timeout_s = timeout_s
        self._verify_tls = verify_tls
        self._ssl_ctx: ssl.SSLContext | None = None
        if not verify_tls:
            ctx = ssl.create_default_context()
            ctx.check_hostname = False
            ctx.verify_mode = ssl.CERT_NONE
            self._ssl_ctx = ctx
        self._local = threading.local()
        self._lock = threading.Lock()
        self._all_conns: list[http.client.HTTPConnection] = []

    def _get_store(self) -> dict[tuple[str, str, int], http.client.HTTPConnection]:
        store = getattr(self._local, "conns", None)
        if store is None:
            store = {}
            self._local.conns = store
        return store

    def acquire(self, scheme: str, host: str, port: int) -> http.client.HTTPConnection:
        store = self._get_store()
        key = (scheme, host, port)
        conn = store.get(key)
        if conn is not None:
            return conn
        if scheme == "https":
            conn = http.client.HTTPSConnection(
                host, port, timeout=self._timeout_s, context=self._ssl_ctx
            )
        else:
            conn = http.client.HTTPConnection(host, port, timeout=self._timeout_s)
        store[key] = conn
        with self._lock:
            self._all_conns.append(conn)
        return conn

    def drop(self, scheme: str, host: str, port: int) -> None:
        store = self._get_store()
        conn = store.pop((scheme, host, port), None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    def close_all(self) -> None:
        with self._lock:
            conns = list(self._all_conns)
            self._all_conns.clear()
        for conn in conns:
            try:
                conn.close()
            except Exception:
                pass
        store = getattr(self._local, "conns", None)
        if store is not None:
            store.clear()


class BackendClient:
    """Thread-safe persistent HTTP/1.1 Keep-Alive client for OpenAI-compatible LLM servers."""

    def __init__(self, config: BackendConfig) -> None:
        self.config = config
        self._parsed_base = urlparse(config.base_url or "")
        self._scheme = self._parsed_base.scheme
        self._host = self._parsed_base.hostname or "127.0.0.1"
        self._port = self._parsed_base.port or (443 if self._scheme == "https" else 80)
        self._base_path = self._parsed_base.path.rstrip("/")
        self._pool = _KeepAlivePool(timeout_s=config.timeout_s, verify_tls=config.verify_tls)
        self._model_lock = threading.Lock()
        self._resolved_model: str | None = None if config.model == "auto" else config.model
        self._rng = random.Random()
        self._rng_lock = threading.Lock()

    def close(self) -> None:
        """Close all persistent sockets owned by this client."""
        self._pool.close_all()

    def __enter__(self) -> BackendClient:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _next_jitter(self) -> float:
        with self._rng_lock:
            return 0.5 + self._rng.random()

    def _build_headers(self, has_body: bool) -> dict[str, str]:
        headers = {
            "Accept": "application/json",
            "Connection": "keep-alive",
        }
        if has_body:
            headers["Content-Type"] = "application/json"
        api_key = self.config.resolve_api_key()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        for k, v in self.config.extra_headers.items():
            if k.lower() != "authorization" or not api_key:
                headers[k] = v
        return headers

    def _parse_retry_after(self, header_val: str | None) -> float | None:
        if not header_val:
            return None
        try:
            val = float(header_val.strip())
            if val >= 0:
                return min(val, self.config.retry_max_delay_s)
        except ValueError:
            pass
        return None

    def _request_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        *,
        use_root: bool = False,
        max_retries: int | None = None,
    ) -> tuple[int, dict[str, Any], int]:
        """Execute JSON HTTP request over worker-local keep-alive pool with backoff retry."""
        retries_allowed = self.config.max_retries if max_retries is None else max_retries
        if use_root:
            root_path = urlparse(_server_root_url(self.config.base_url or "")).path.rstrip("/")
            full_path = f"{root_path}/{path.lstrip('/')}"
        else:
            full_path = f"{self._base_path}/{path.lstrip('/')}"
        if not full_path.startswith("/"):
            full_path = "/" + full_path

        body_bytes = (
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            if payload is not None
            else None
        )
        headers = self._build_headers(has_body=body_bytes is not None)

        last_err = "unknown error"
        last_status: int | None = None
        retries_used = 0

        for attempt in range(retries_allowed + 1):
            conn = self._pool.acquire(self._scheme, self._host, self._port)
            try:
                conn.request(method, full_path, body=body_bytes, headers=headers)
                resp = conn.getresponse()
                raw = resp.read()
                status = resp.status
                retry_after = self._parse_retry_after(resp.getheader("Retry-After"))
                conn_hdr = (resp.getheader("Connection") or "").lower()
                if resp.will_close or "close" in conn_hdr:
                    self._pool.drop(self._scheme, self._host, self._port)

                if 200 <= status < 300:
                    if not raw:
                        return status, {}, retries_used
                    try:
                        parsed = json.loads(raw.decode("utf-8"))
                    except Exception as exc:
                        raise BackendRequestError(
                            f"invalid JSON response (HTTP {status}): {exc}",
                            status_code=status,
                            retries=retries_used,
                        ) from exc
                    if not isinstance(parsed, dict):
                        parsed = {"data": parsed}
                    return status, parsed, retries_used

                last_status = status
                snippet = raw[:256].decode("utf-8", errors="replace").strip()
                last_err = f"HTTP {status}: {snippet}" if snippet else f"HTTP {status}"

                if status in RETRIABLE_STATUS_CODES and attempt < retries_allowed:
                    retries_used += 1
                    delay = (
                        retry_after
                        if retry_after is not None
                        else min(
                            self.config.retry_max_delay_s,
                            self.config.retry_base_delay_s * (2**attempt) * self._next_jitter(),
                        )
                    )
                    if delay > 0:
                        time.sleep(delay)
                    continue

                raise BackendRequestError(last_err, status_code=status, retries=retries_used)

            except BackendRequestError:
                raise
            except (
                http.client.RemoteDisconnected,
                http.client.BadStatusLine,
                http.client.CannotSendRequest,
                http.client.ResponseNotReady,
                http.client.IncompleteRead,
                http.client.HTTPException,
                ConnectionResetError,
                ConnectionAbortedError,
                ConnectionRefusedError,
                BrokenPipeError,
                TimeoutError,
                OSError,
            ) as exc:
                # Stale/broken keep-alive socket: drop immediately and retry.
                self._pool.drop(self._scheme, self._host, self._port)
                last_err = f"{type(exc).__name__}: {exc}"
                if attempt < retries_allowed:
                    retries_used += 1
                    delay = min(
                        self.config.retry_max_delay_s,
                        self.config.retry_base_delay_s * (2**attempt) * self._next_jitter(),
                    )
                    if delay > 0:
                        time.sleep(delay)
                    continue
                raise BackendRequestError(
                    last_err, status_code=last_status, retries=retries_used
                ) from exc

        raise BackendRequestError(last_err, status_code=last_status, retries=retries_used)

    def health_check(self) -> dict[str, Any]:
        """Fast /v1/models health check and model list discovery."""
        t0 = time.perf_counter()
        try:
            status, data, retries = self._request_json("GET", "/models", None, max_retries=2)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            models: list[str] = []
            raw_list = data.get("data")
            if isinstance(raw_list, list):
                for entry in raw_list:
                    if isinstance(entry, dict) and entry.get("id"):
                        models.append(str(entry["id"]))
                    elif isinstance(entry, str):
                        models.append(entry)
            elif isinstance(data.get("models"), list):
                for entry in data["models"]:
                    if isinstance(entry, dict) and entry.get("id"):
                        models.append(str(entry["id"]))
                    elif isinstance(entry, str):
                        models.append(entry)
            return {
                "healthy": True,
                "status_code": status,
                "models": models,
                "latency_ms": round(latency_ms, 3),
                "retries": retries,
                "error": None,
            }
        except BackendRequestError as exc:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "healthy": False,
                "status_code": exc.status_code,
                "models": [],
                "latency_ms": round(latency_ms, 3),
                "retries": exc.retries,
                "error": str(exc),
            }

    def resolve_model(self) -> str:
        """Return configured model or auto-detect via /v1/models (refusing ambiguity)."""
        if self._resolved_model and self._resolved_model != "auto":
            return self._resolved_model
        with self._model_lock:
            if self._resolved_model and self._resolved_model != "auto":
                return self._resolved_model
            if self.config.backend == "mlx":
                raise BackendRequestError(
                    "Ambiguous --model auto on backend='mlx': mlx_lm.server /v1/models lists "
                    "local HuggingFace cache entries rather than only the active served checkpoint "
                    "(even a 1-item list can be an unrelated cached model). "
                    "Pass an explicit --model <exact_id> (or --model default_model for mlx_lm.server) "
                    "to avoid silently evaluating the wrong model."
                )
            hc = self.health_check()
            if hc["healthy"] and hc["models"]:
                models = hc["models"]
                if len(models) > 1:
                    raise BackendRequestError(
                        f"Ambiguous --model auto on backend={self.config.backend!r}: "
                        f"/v1/models returned {len(models)} models ({models[:5]}). "
                        f"Pass an explicit --model <exact_id> "
                        f"to avoid silently evaluating the wrong model."
                    )
                self._resolved_model = models[0]
                _LOGGER.info(
                    "thor_fast_eval resolved model=%r (backend=%s, url=%s)",
                    self._resolved_model,
                    self.config.backend,
                    self.config.base_url,
                )
                return self._resolved_model
            preset = BACKEND_PRESETS[self.config.backend]
            if preset.default_model != "auto":
                self._resolved_model = preset.default_model
                return self._resolved_model
            raise BackendRequestError(
                f"failed to auto-detect model from {self.config.base_url}/models: {hc['error']}"
            )

    def resolve_mode(
        self,
        *,
        has_messages: bool = False,
        system_prompt: str | None = None,
        model_name: str | None = None,
    ) -> str:
        """Resolve 'auto' into 'completions' or 'chat' deterministically."""
        if self.config.mode in ("completions", "chat"):
            return self.config.mode
        if has_messages or system_prompt:
            return "chat"
        preset = BACKEND_PRESETS[self.config.backend]
        if preset.default_mode in ("completions", "chat"):
            return preset.default_mode
        low_model = (model_name or self._resolved_model or "").lower()
        if _CHAT_MODEL_HINT_RE.search(low_model):
            return "chat"
        return "completions"

    def generate(
        self,
        *,
        prompt: str | None = None,
        messages: list[dict[str, str]] | None = None,
        params: GenerationParams | None = None,
        mode: str | None = None,
    ) -> GenerationResponse:
        """Run one completion or chat-completion request over the persistent keep-alive pool."""
        p = params or GenerationParams()
        model_name = self.resolve_model()
        chosen_mode = (
            mode
            if mode in ("completions", "chat")
            else self.resolve_mode(
                has_messages=bool(messages),
                system_prompt=p.system_prompt,
                model_name=model_name,
            )
        )

        payload: dict[str, Any] = {
            "model": model_name,
            "max_tokens": p.max_tokens,
            "temperature": p.temperature,
            "top_p": p.top_p,
            "n": p.n,
        }
        if p.stop:
            payload["stop"] = list(p.stop)
        if p.seed is not None:
            payload["seed"] = p.seed
        if p.extra_body:
            payload.update(p.extra_body)

        if chosen_mode == "chat":
            endpoint = "/chat/completions"
            if messages is not None:
                req_messages = list(messages)
                if p.system_prompt and not any(m.get("role") == "system" for m in req_messages):
                    req_messages.insert(0, {"role": "system", "content": p.system_prompt})
            else:
                req_messages = []
                if p.system_prompt:
                    req_messages.append({"role": "system", "content": p.system_prompt})
                req_messages.append({"role": "user", "content": prompt or ""})
            payload["messages"] = req_messages
            if p.logprobs is not None:
                payload["logprobs"] = True
                if p.logprobs > 0:
                    payload["top_logprobs"] = p.logprobs
        else:
            endpoint = "/completions"
            if prompt is not None:
                req_prompt = prompt
            elif messages is not None:
                req_prompt = "\n".join(
                    f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages
                )
            else:
                req_prompt = ""
            payload["prompt"] = req_prompt
            if p.logprobs is not None:
                payload["logprobs"] = p.logprobs

        t0 = time.perf_counter()
        try:
            status, data, retries = self._request_json("POST", endpoint, payload)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            raw_choices = data.get("choices") or []
            parsed_choices: list[GenerationChoice] = []
            for i, ch in enumerate(raw_choices):
                if not isinstance(ch, dict):
                    continue
                if chosen_mode == "chat":
                    msg = ch.get("message") or {}
                    text = msg.get("content")
                    if text is None:
                        text = ch.get("text", "")
                else:
                    text = ch.get("text")
                    if text is None:
                        msg = ch.get("message") or {}
                        text = msg.get("content", "")
                parsed_choices.append(
                    GenerationChoice(
                        index=int(ch.get("index", i)),
                        text=str(text or ""),
                        finish_reason=ch.get("finish_reason"),
                        logprobs=ch.get("logprobs"),
                    )
                )

            usage = data.get("usage")
            usage_estimated = False
            if isinstance(usage, dict) and (
                "completion_tokens" in usage or "prompt_tokens" in usage
            ):
                prompt_tokens = int(usage.get("prompt_tokens") or 0)
                completion_tokens = int(usage.get("completion_tokens") or 0)
                total_tokens = int(usage.get("total_tokens") or (prompt_tokens + completion_tokens))
            else:
                usage_estimated = True
                prompt_text = (
                    prompt
                    if prompt is not None
                    else " ".join(m.get("content", "") for m in (messages or []))
                )
                prompt_tokens = max(0, (len(prompt_text) + 3) // 4)
                completion_tokens = sum(max(0, (len(c.text) + 3) // 4) for c in parsed_choices)
                total_tokens = prompt_tokens + completion_tokens

            return GenerationResponse(
                ok=True,
                mode=chosen_mode,
                model=str(data.get("model") or model_name),
                choices=tuple(parsed_choices),
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                usage_estimated=usage_estimated,
                latency_ms=elapsed_ms,
                ttft_or_req_ms=elapsed_ms,
                retries=retries,
                status_code=status,
                error=None,
            )
        except BackendRequestError as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return GenerationResponse(
                ok=False,
                mode=chosen_mode,
                model=model_name,
                choices=(),
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
                usage_estimated=False,
                latency_ms=elapsed_ms,
                ttft_or_req_ms=elapsed_ms,
                retries=exc.retries,
                status_code=exc.status_code,
                error=str(exc),
            )

    # ------------------------------------------------------------------ SGLang RLVR helpers
    def flush_cache(self) -> dict[str, Any]:
        """Call SGLang `/flush_cache` to clear RadixAttention KV cache between RLVR steps."""
        t0 = time.perf_counter()
        try:
            status, data, retries = self._request_json(
                "POST", "/flush_cache", {}, use_root=True, max_retries=2
            )
            return {
                "ok": True,
                "status_code": status,
                "response": data,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "retries": retries,
                "error": None,
            }
        except BackendRequestError as exc:
            return {
                "ok": False,
                "status_code": exc.status_code,
                "response": {},
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "retries": exc.retries,
                "error": str(exc),
            }

    def update_weights_from_disk(
        self,
        model_path: str,
        *,
        load_format: str | None = None,
        flush_cache: bool = True,
    ) -> dict[str, Any]:
        """Call SGLang `/update_weights_from_disk` to hot-reload a checkpoint during RLVR."""
        payload: dict[str, Any] = {"model_path": model_path}
        if load_format:
            payload["load_format"] = load_format
        t0 = time.perf_counter()
        try:
            status, data, retries = self._request_json(
                "POST", "/update_weights_from_disk", payload, use_root=True, max_retries=2
            )
            cache_res = self.flush_cache() if flush_cache else None
            return {
                "ok": True,
                "status_code": status,
                "response": data,
                "flush_cache": cache_res,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "retries": retries,
                "error": None,
            }
        except BackendRequestError as exc:
            return {
                "ok": False,
                "status_code": exc.status_code,
                "response": {},
                "flush_cache": None,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "retries": exc.retries,
                "error": str(exc),
            }


def sglang_flush_cache(base_url: str = "http://127.0.0.1:30000/v1", timeout_s: float = 30.0) -> dict[str, Any]:
    """One-shot helper to call SGLang `/flush_cache`."""
    with BackendClient(BackendConfig(backend="sglang", base_url=base_url, timeout_s=timeout_s)) as client:
        return client.flush_cache()


def sglang_update_weights_from_disk(
    model_path: str,
    *,
    base_url: str = "http://127.0.0.1:30000/v1",
    load_format: str | None = None,
    flush_cache: bool = True,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    """One-shot helper to hot-reload SGLang weights from disk for RLVR loops."""
    with BackendClient(BackendConfig(backend="sglang", base_url=base_url, timeout_s=timeout_s)) as client:
        return client.update_weights_from_disk(
            model_path, load_format=load_format, flush_cache=flush_cache
        )
