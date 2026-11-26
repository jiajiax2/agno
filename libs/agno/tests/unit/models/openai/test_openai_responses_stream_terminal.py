"""Verify that OpenAI Responses streams only succeed after a completed event."""

import json

import httpx
import pytest
from openai import AsyncOpenAI, OpenAI

from agno.agent import Agent
from agno.exceptions import ModelProviderError
from agno.models.message import Message
from agno.models.openai.responses import OpenAIResponses
from agno.run.agent import RunCompletedEvent, RunErrorEvent


pytestmark = pytest.mark.asyncio


def _response(status, *, error=None, incomplete_details=None):
    return {
        "id": "resp_terminal",
        "object": "response",
        "created_at": 0,
        "model": "gpt-5.6-luna",
        "status": status,
        "error": error,
        "incomplete_details": incomplete_details,
        "usage": None,
        "output": [],
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
    }


def _event(event_type, **fields):
    return {"type": event_type, "sequence_number": 0, **fields}


def _stream(*events):
    return "".join(f"data: {json.dumps(event)}\n\n" for event in events)


async def _invoke(stream, mode):
    def handle(_request):
        return httpx.Response(200, text=stream, headers={"content-type": "text/event-stream"})

    transport = httpx.MockTransport(handle)
    with OpenAI(api_key="test", http_client=httpx.Client(transport=transport)) as client:
        async with AsyncOpenAI(api_key="test", http_client=httpx.AsyncClient(transport=transport)) as async_client:
            model = OpenAIResponses(id="gpt-5.6-luna", client=client, async_client=async_client)
            messages = [Message(role="user", content="Hello")]
            assistant = Message(role="assistant")
            if mode == "sync":
                return list(model.invoke_stream(messages, assistant))
            return [chunk async for chunk in model.ainvoke_stream(messages, assistant)]


@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_completed_stream_publishes_response_id_at_completion(mode):
    created = _response("in_progress")
    completed = _response("completed")

    chunks = await _invoke(
        _stream(
            _event("response.created", response=created),
            _event("response.completed", response=completed),
        ),
        mode,
    )

    assert chunks[0].provider_data is None
    assert chunks[-1].provider_data == {"response_id": "resp_terminal"}


@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_failed_stream_raises_provider_error(mode):
    failed = _response("failed", error={"code": "server_error", "message": "Generation failed"})

    with pytest.raises(ModelProviderError, match="server_error: Generation failed") as exc_info:
        await _invoke(
            _stream(
                _event("response.created", response=_response("in_progress")),
                _event("response.failed", response=failed),
            ),
            mode,
        )

    assert exc_info.value.status_code == 502


async def test_failed_stream_marks_agent_run_as_error():
    failed = _response("failed", error={"code": "server_error", "message": "Generation failed"})
    stream = _stream(
        _event("response.created", response=_response("in_progress")),
        _event("response.failed", response=failed),
    )

    def handle(_request):
        return httpx.Response(200, text=stream, headers={"content-type": "text/event-stream"})

    transport = httpx.MockTransport(handle)
    with OpenAI(api_key="test", http_client=httpx.Client(transport=transport)) as client:
        model = OpenAIResponses(id="gpt-5.6-luna", client=client)
        agent = Agent(model=model, telemetry=False)
        events = list(agent.run("Hello", stream=True, stream_events=True))

    assert any(isinstance(event, RunErrorEvent) for event in events)
    assert not any(isinstance(event, RunCompletedEvent) for event in events)


@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_incomplete_stream_raises_non_retryable_error(mode):
    incomplete = _response("incomplete", incomplete_details={"reason": "max_output_tokens"})

    with pytest.raises(ModelProviderError, match="incomplete: max_output_tokens") as exc_info:
        await _invoke(
            _stream(
                _event("response.created", response=_response("in_progress")),
                _event("response.incomplete", response=incomplete),
            ),
            mode,
        )

    assert exc_info.value.status_code == 400


@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_error_event_raises_provider_error(mode):
    with pytest.raises(ModelProviderError, match="server_error: Stream failed"):
        await _invoke(
            _stream(
                _event("response.created", response=_response("in_progress")),
                _event("error", code="server_error", message="Stream failed", param=None),
            ),
            mode,
        )


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize(
    "stream",
    [
        "",
        _stream(_event("response.created", response=_response("in_progress"))),
    ],
    ids=["empty", "created-only"],
)
async def test_stream_without_terminal_event_raises_provider_error(mode, stream):
    with pytest.raises(ModelProviderError, match="ended without a terminal event"):
        await _invoke(stream, mode)
