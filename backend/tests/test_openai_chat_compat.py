from types import SimpleNamespace

import pytest

from app.utils.openai_chat_compat import (
    create_chat_completion,
    extract_chat_completion_text,
    is_gpt5_family,
)


class CompletionRecorder:
    def __init__(self, result=None, error=None):
        self.result = result or object()
        self.error = error
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.result


def client_for(recorder):
    return SimpleNamespace(chat=SimpleNamespace(completions=recorder))


def test_gpt5_uses_completion_token_limit_without_temperature():
    recorder = CompletionRecorder()
    messages = [{"role": "user", "content": "hello"}]

    result = create_chat_completion(
        client_for(recorder),
        model="gpt-5-2025-08-07",
        messages=messages,
        temperature=0.2,
        max_tokens=123,
        response_format={"type": "json_object"},
    )

    assert result is recorder.result
    assert recorder.calls == [
        {
            "model": "gpt-5-2025-08-07",
            "messages": messages,
            "max_completion_tokens": 123,
            "response_format": {"type": "json_object"},
        }
    ]


def test_legacy_model_preserves_original_request_shape():
    recorder = CompletionRecorder()
    messages = [{"role": "user", "content": "hello"}]

    create_chat_completion(
        client_for(recorder),
        model="third-party-chat-model",
        messages=messages,
        temperature=0.7,
        max_tokens=456,
        response_format={"type": "json_object"},
    )

    assert recorder.calls == [
        {
            "model": "third-party-chat-model",
            "messages": messages,
            "temperature": 0.7,
            "max_tokens": 456,
            "response_format": {"type": "json_object"},
        }
    ]


def test_provider_error_is_propagated_without_guessing_or_retrying():
    provider_error = RuntimeError("unsupported max_tokens due to a server outage")
    recorder = CompletionRecorder(error=provider_error)

    with pytest.raises(RuntimeError) as captured:
        create_chat_completion(
            client_for(recorder),
            model="legacy-model",
            messages=[],
            max_tokens=10,
        )

    assert captured.value is provider_error
    assert len(recorder.calls) == 1


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("gpt-5", True),
        (" GPT-5.1-mini ", True),
        ("gpt-4.1", False),
        ("my-gpt-5-proxy", False),
        (None, False),
    ],
)
def test_gpt5_family_detection(model, expected):
    assert is_gpt5_family(model) is expected


def test_extracts_text_from_supported_content_shapes():
    response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=[
                        {"text": {"value": "first"}},
                        {"content": " second"},
                        SimpleNamespace(text=" third"),
                    ]
                )
            )
        ]
    )

    assert extract_chat_completion_text(response) == "first second third"
    assert extract_chat_completion_text(SimpleNamespace(choices=[])) == ""


def test_streaming_is_folded_into_a_regular_response(monkeypatch):
    from types import SimpleNamespace as NS

    monkeypatch.setenv("LLM_STREAM", "true")
    calls = []

    def chunk(content=None, finish=None):
        return NS(model="m", usage=None, choices=[NS(delta=NS(content=content), finish_reason=finish)])

    class Completions:
        def create(self, **kwargs):
            calls.append(kwargs)
            return iter([chunk('{"ok"'), NS(model="m", usage=None, choices=[]), chunk(": true}"), chunk(None, "stop")])

    client = NS(chat=NS(completions=Completions()))
    result = create_chat_completion(client, model="deepseek", messages=[{"role": "user", "content": "x"}])

    assert calls[0]["stream"] is True
    assert result.choices[0].message.content == '{"ok": true}'
    assert result.choices[0].finish_reason == "stop"
    assert extract_chat_completion_text(result) == '{"ok": true}'


def test_rate_limited_requests_back_off_and_retry(monkeypatch):
    from types import SimpleNamespace as NS
    from app.utils import openai_chat_compat

    sleeps = []
    monkeypatch.setattr(openai_chat_compat.time, "sleep", sleeps.append)

    class RateLimited(Exception):
        status_code = 429

    class Completions:
        calls = 0

        def create(self, **kwargs):
            Completions.calls += 1
            if Completions.calls < 3:
                raise RateLimited()
            return "ok"

    client = NS(chat=NS(completions=Completions()))
    assert create_chat_completion(client, model="m", messages=[]) == "ok"
    assert sleeps == [5, 10]


def test_other_errors_are_not_retried(monkeypatch):
    from types import SimpleNamespace as NS
    from app.utils import openai_chat_compat

    monkeypatch.setattr(openai_chat_compat.time, "sleep", lambda s: pytest.fail("should not sleep"))

    class Completions:
        def create(self, **kwargs):
            raise ValueError("bad request")

    with pytest.raises(ValueError):
        create_chat_completion(NS(chat=NS(completions=Completions())), model="m", messages=[])


def test_dropped_streams_are_retried(monkeypatch):
    from types import SimpleNamespace as NS
    from app.utils import openai_chat_compat

    sleeps = []
    monkeypatch.setattr(openai_chat_compat.time, "sleep", sleeps.append)
    monkeypatch.setenv("LLM_STREAM", "true")

    class RemoteProtocolError(Exception):
        pass

    def broken():
        yield NS(model="m", usage=None, choices=[NS(delta=NS(content="{"), finish_reason=None)])
        raise RemoteProtocolError("peer closed connection")

    def ok():
        yield NS(model="m", usage=None, choices=[NS(delta=NS(content="{}"), finish_reason="stop")])

    streams = [broken(), broken(), ok()]

    class Completions:
        def create(self, **kwargs):
            return streams.pop(0)

    result = create_chat_completion(NS(chat=NS(completions=Completions())), model="m", messages=[])
    assert result.choices[0].message.content == "{}"
    assert sleeps == [10, 30]


def test_dropped_streams_give_up_after_retries(monkeypatch):
    from types import SimpleNamespace as NS
    from app.utils import openai_chat_compat

    monkeypatch.setattr(openai_chat_compat.time, "sleep", lambda s: None)
    monkeypatch.setenv("LLM_STREAM", "true")

    class APIConnectionError(Exception):
        pass

    class Completions:
        calls = 0

        def create(self, **kwargs):
            Completions.calls += 1
            raise APIConnectionError("down")

    with pytest.raises(APIConnectionError):
        create_chat_completion(NS(chat=NS(completions=Completions())), model="m", messages=[])
    assert Completions.calls == 3


def test_stalled_stream_is_closed_by_the_timer(monkeypatch):
    import threading
    import time as real_time
    from app.utils import openai_chat_compat

    monkeypatch.setenv("LLM_STREAM_MAX_SECONDS", "0.2")

    class StalledStream:
        """Yields nothing, like a relay sending only keep-alive comments."""

        def __init__(self):
            self.closed = threading.Event()

        def __iter__(self):
            if not self.closed.wait(5):
                raise AssertionError("timer did not close the stream")
            raise ConnectionError("stream closed")

        def close(self):
            self.closed.set()

    started = real_time.monotonic()
    with pytest.raises(openai_chat_compat.StreamTimeout):
        openai_chat_compat.collect_stream(StalledStream())
    assert real_time.monotonic() - started < 2


def test_runaway_reasoning_is_cut_off(monkeypatch):
    from types import SimpleNamespace as NS
    from app.utils import openai_chat_compat

    monkeypatch.setenv("LLM_MAX_REASONING_CHARS", "10")
    closed = []

    class Stream:
        def __iter__(self):
            while True:
                yield NS(model="m", usage=None, choices=[NS(delta=NS(content=None, reasoning_content="思考" * 3), finish_reason=None)])

        def close(self):
            closed.append(True)

    with pytest.raises(openai_chat_compat.StreamTimeout, match="reasoning"):
        openai_chat_compat.collect_stream(Stream())
    assert closed
