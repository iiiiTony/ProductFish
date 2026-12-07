"""
OpenAI Chat Completions compatibility helpers.

This module keeps existing behavior for legacy models/providers while
gracefully adapting request parameters for GPT-5 family models.
"""

from __future__ import annotations

import os
import threading
import time
from functools import lru_cache
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Optional


def is_gpt5_family(model: Optional[str]) -> bool:
    """Return True when model belongs to GPT-5 family aliases/snapshots."""
    if not model:
        return False
    return model.strip().lower().startswith("gpt-5")


RATE_LIMIT_BACKOFF_SECONDS = (5, 10, 20, 40, 60)
# 连接中断、超时：最多再试两次
TRANSIENT_BACKOFF_SECONDS = (10, 30)


class StreamTimeout(TimeoutError):
    """A streamed completion exceeded LLM_STREAM_MAX_SECONDS."""


_local = threading.local()


def _stream_max_seconds() -> float:
    limit = float(os.environ.get("LLM_STREAM_MAX_SECONDS", "900"))
    override = getattr(_local, "stream_limit", None)
    return min(limit, override) if override else limit


class stream_time_limit:
    """Tighter time limit for calls in this thread, e.g. a short mapping call with a fallback."""

    def __init__(self, seconds: float):
        self.seconds = seconds

    def __enter__(self):
        self.previous = getattr(_local, "stream_limit", None)
        _local.stream_limit = self.seconds

    def __exit__(self, *exc):
        _local.stream_limit = self.previous


def _max_reasoning_chars() -> int:
    return int(os.environ.get("LLM_MAX_REASONING_CHARS", "40000"))


@lru_cache(maxsize=1)
def _concurrency_gate() -> threading.BoundedSemaphore:
    """Process-wide cap on in-flight completions (LLM_MAX_CONCURRENCY, default 5).

    Free or personal relay accounts often allow only one or two concurrent
    requests and answer the rest with 429.
    """
    return threading.BoundedSemaphore(max(1, int(os.environ.get("LLM_MAX_CONCURRENCY", "5"))))


def _is_rate_limited(error: BaseException) -> bool:
    return getattr(error, "status_code", None) == 429


def _is_transient(error: BaseException) -> bool:
    """Dropped connections and timeouts; relays often cut long streams mid-way."""
    if isinstance(error, (StreamTimeout, ConnectionError, TimeoutError)):
        return True
    names = {cls.__name__ for cls in type(error).__mro__}
    return bool(names & {
        "APIConnectionError", "APITimeoutError", "RemoteProtocolError",
        "ReadError", "ReadTimeout", "ConnectError", "TransportError",
    })


def stream_enabled() -> bool:
    """Stream by default: many OpenAI-compatible relays drop requests that send
    nothing for ~120s, which long JSON generations easily exceed."""
    return os.environ.get("LLM_STREAM", "true").strip().lower() not in {"0", "false", "no", "off"}


def collect_stream(stream: Iterable[Any]) -> Any:
    """Fold streamed chunks into the non-streaming response shape callers read.

    The time limit runs on a separate timer that closes the stream: relays may
    send only keep-alive comments, which the SDK swallows, so a check between
    chunks would never run and the read timeout would never fire.
    """
    parts: List[str] = []
    finish_reason = None
    model = None
    usage = None
    limit = _stream_max_seconds()
    reasoning_chars = 0
    timed_out = threading.Event()

    def expire() -> None:
        timed_out.set()
        close = getattr(stream, "close", None)
        if close:
            try:
                close()
            except Exception:
                pass

    timer = threading.Timer(max(limit, 0), expire)
    timer.daemon = True
    timer.start()
    try:
        for chunk in stream:
            if timed_out.is_set():
                break
            model = model or getattr(chunk, "model", None)
            usage = getattr(chunk, "usage", None) or usage
            for choice in getattr(chunk, "choices", None) or []:
                delta = getattr(choice, "delta", None)
                content = getattr(delta, "content", None)
                if content:
                    parts.append(content)
                reasoning = getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None)
                if reasoning and not parts:
                    reasoning_chars += len(reasoning)
                    if reasoning_chars > _max_reasoning_chars():
                        # 推理模型偶尔在一个任务上无限“思考”而不输出正文
                        raise StreamTimeout(f"LLM reasoning exceeded {_max_reasoning_chars()} chars without an answer")
                finish_reason = getattr(choice, "finish_reason", None) or finish_reason
    except StreamTimeout:
        close = getattr(stream, "close", None)
        if close:
            close()
        raise
    except Exception as error:
        if timed_out.is_set():
            raise StreamTimeout(f"LLM stream exceeded {limit:.0f}s") from error
        raise
    finally:
        timer.cancel()
    if timed_out.is_set():
        raise StreamTimeout(f"LLM stream exceeded {limit:.0f}s")
    message = SimpleNamespace(role="assistant", content="".join(parts))
    return SimpleNamespace(
        model=model,
        usage=usage,
        choices=[SimpleNamespace(index=0, finish_reason=finish_reason, message=message)],
    )


def create_chat_completion(
    client: Any,
    *,
    model: str,
    messages: List[Dict[str, Any]],
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    response_format: Optional[Dict[str, Any]] = None,
) -> Any:
    """
    Create a chat completion with model-specific request parameters.

    Compatibility strategy:
    - For GPT-5 family, avoid sending temperature by default.
    - For token limit, use `max_completion_tokens` on GPT-5, `max_tokens` otherwise.
    - Preserve the legacy request shape for every non-GPT-5 model/provider.
    - Propagate provider errors unchanged instead of guessing from message text.
    """
    kwargs: Dict[str, Any] = {
        "model": model,
        "messages": messages,
    }

    if response_format is not None:
        kwargs["response_format"] = response_format

    gpt5_family = is_gpt5_family(model)

    if temperature is not None and not gpt5_family:
        kwargs["temperature"] = temperature

    if max_tokens is not None:
        if gpt5_family:
            kwargs["max_completion_tokens"] = max_tokens
        else:
            kwargs["max_tokens"] = max_tokens

    rate_limit_delays = list(RATE_LIMIT_BACKOFF_SECONDS)
    transient_delays = list(TRANSIENT_BACKOFF_SECONDS)
    while True:
        try:
            with _concurrency_gate():
                if stream_enabled():
                    return collect_stream(client.chat.completions.create(**kwargs, stream=True))
                return client.chat.completions.create(**kwargs)
        except Exception as error:
            delays = rate_limit_delays if _is_rate_limited(error) else transient_delays if _is_transient(error) else None
            if not delays:
                raise
            time.sleep(delays.pop(0))


def extract_chat_completion_text(response: Any) -> str:
    """Extract plain text from chat completion response across SDK content shapes."""
    choices = getattr(response, "choices", None) or []
    if not choices:
        return ""

    message = getattr(choices[0], "message", None)
    if message is None:
        return ""

    content = getattr(message, "content", "")

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        chunks: List[str] = []
        for item in content:
            if isinstance(item, dict):
                text_obj = item.get("text")
                if isinstance(text_obj, dict):
                    text_obj = text_obj.get("value")
                if isinstance(text_obj, str):
                    chunks.append(text_obj)
                elif isinstance(item.get("content"), str):
                    chunks.append(item["content"])
                continue

            text_obj = getattr(item, "text", None)
            if isinstance(text_obj, dict):
                text_obj = text_obj.get("value")
            if isinstance(text_obj, str):
                chunks.append(text_obj)
                continue

            content_obj = getattr(item, "content", None)
            if isinstance(content_obj, str):
                chunks.append(content_obj)

        return "".join(chunks).strip()

    return str(content or "")
