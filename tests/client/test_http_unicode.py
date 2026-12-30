"""Tests for Unicode handling in streamable HTTP transport.

Verifies that Unicode text is correctly transmitted and received in both directions
(server→client and client→server) using the streamable HTTP transport.
"""

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, cast

import anyio
import httpx2
import mcp_types as types
import pytest
from mcp_types import INTERNAL_ERROR, JSONRPCRequest, TextContent, Tool
from starlette.applications import Starlette
from starlette.routing import Mount

from mcp.client.session import ClientRequestContext, ClientSession, ElicitationFnT
from mcp.client.streamable_http import streamable_http_client
from mcp.server import Server, ServerRequestContext
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.shared.exceptions import MCPError
from tests.interaction._connect import base_headers, initialize_via_http, mounted_app
from tests.interaction.transports import StreamingASGITransport
from tests.interaction.transports._event_store import SequencedEventStore

# The in-process app is mounted at this origin purely so URLs are well-formed; nothing listens here.
BASE_URL = "http://127.0.0.1:8000"

# Test constants with various Unicode characters
UNICODE_TEST_STRINGS = {
    "cyrillic": "Слой хранилища, где располагаются",
    "cyrillic_short": "Привет мир",
    "chinese": "你好世界 - 这是一个测试",
    "japanese": "こんにちは世界 - これはテストです",
    "korean": "안녕하세요 세계 - 이것은 테스트입니다",
    "arabic": "مرحبا بالعالم - هذا اختبار",
    "hebrew": "שלום עולם - זה מבחן",
    "greek": "Γεια σου κόσμε - αυτό είναι δοκιμή",
    "emoji": "Hello 👋 World 🌍 - Testing 🧪 Unicode ✨",
    "math": "∑ ∫ √ ∞ ≠ ≤ ≥ ∈ ∉ ⊆ ⊇",
    "accented": "Café, naïve, résumé, piñata, Zürich",
    "mixed": "Hello世界🌍Привет안녕مرحباשלום",
    "special": "Line\nbreak\ttab\r\nCRLF",
    "quotes": '«French» „German" "English" 「Japanese」',
    "currency": "€100 £50 ¥1000 ₹500 ₽200 ¢99",
}


async def handle_list_tools(
    ctx: ServerRequestContext, params: types.PaginatedRequestParams | None
) -> types.ListToolsResult:
    return types.ListToolsResult(
        tools=[
            Tool(
                name="echo_unicode",
                description="🔤 Echo Unicode text - Hello 👋 World 🌍 - Testing 🧪 Unicode ✨",
                input_schema={
                    "type": "object",
                    "properties": {
                        "text": {"type": "string", "description": "Text to echo back"},
                    },
                    "required": ["text"],
                },
            ),
        ]
    )


async def handle_call_tool(ctx: ServerRequestContext, params: types.CallToolRequestParams) -> types.CallToolResult:
    assert params.name == "echo_unicode"
    assert params.arguments is not None
    return types.CallToolResult(content=[TextContent(type="text", text=f"Echo: {params.arguments['text']}")])


async def handle_list_prompts(
    ctx: ServerRequestContext, params: types.PaginatedRequestParams | None
) -> types.ListPromptsResult:
    return types.ListPromptsResult(
        prompts=[
            types.Prompt(
                name="unicode_prompt",
                description="Unicode prompt - Слой хранилища, где располагаются",
                arguments=[],
            )
        ]
    )


async def handle_get_prompt(ctx: ServerRequestContext, params: types.GetPromptRequestParams) -> types.GetPromptResult:
    assert params.name == "unicode_prompt"
    return types.GetPromptResult(
        messages=[
            types.PromptMessage(
                role="user",
                content=types.TextContent(type="text", text="Hello世界🌍Привет안녕مرحباשלום"),
            )
        ]
    )


@asynccontextmanager
async def unicode_session() -> AsyncIterator[ClientSession]:
    """Yield an initialized ClientSession speaking streamable HTTP (SSE responses) to the
    Unicode test server, entirely in process."""
    server = Server(
        name="unicode_test_server",
        on_list_tools=handle_list_tools,
        on_call_tool=handle_call_tool,
        on_list_prompts=handle_list_prompts,
        on_get_prompt=handle_get_prompt,
    )
    # SSE response mode, so Unicode rides the SSE event encoding rather than a plain JSON body.
    session_manager = StreamableHTTPSessionManager(app=server, json_response=False)
    app = Starlette(routes=[Mount("/mcp", app=session_manager.handle_request)])

    async with (
        session_manager.run(),
        # Starlette's Mount 307-redirects the bare /mcp path to /mcp/; the transport follows that
        # same-origin redirect itself.
        httpx2.AsyncClient(transport=StreamingASGITransport(app), base_url=BASE_URL) as http_client,
        streamable_http_client(f"{BASE_URL}/mcp", http_client=http_client) as (read_stream, write_stream),
        ClientSession(read_stream, write_stream) as session,
    ):
        await session.initialize()
        yield session


@pytest.mark.anyio
async def test_streamable_http_client_unicode_tool_call() -> None:
    """Test that Unicode text is correctly handled in tool calls via streamable HTTP."""
    async with unicode_session() as session:
        # Test 1: List tools (server→client Unicode in descriptions)
        tools = await session.list_tools()
        assert len(tools.tools) == 1

        # Check Unicode in tool descriptions
        echo_tool = tools.tools[0]
        assert echo_tool.name == "echo_unicode"
        assert echo_tool.description is not None
        assert "🔤" in echo_tool.description
        assert "👋" in echo_tool.description

        # Test 2: Send Unicode text in tool call (client→server→client)
        for test_name, test_string in UNICODE_TEST_STRINGS.items():
            result = await session.call_tool("echo_unicode", arguments={"text": test_string})

            # Verify server correctly received and echoed back Unicode
            assert len(result.content) == 1
            content = result.content[0]
            assert content.type == "text"
            assert f"Echo: {test_string}" == content.text, f"Failed for {test_name}"


@pytest.mark.anyio
async def test_streamable_http_client_unicode_prompts() -> None:
    """Test that Unicode text is correctly handled in prompts via streamable HTTP."""
    async with unicode_session() as session:
        # Test 1: List prompts (server→client Unicode in descriptions)
        prompts = await session.list_prompts()
        assert len(prompts.prompts) == 1

        prompt = prompts.prompts[0]
        assert prompt.name == "unicode_prompt"
        assert prompt.description is not None
        assert "Слой хранилища, где располагаются" in prompt.description

        # Test 2: Get prompt with Unicode content (server→client)
        result = await session.get_prompt("unicode_prompt", arguments={})
        assert len(result.messages) == 1

        message = result.messages[0]
        assert message.role == "user"
        assert message.content.type == "text"
        assert message.content.text == "Hello世界🌍Привет안녕مرحباשלום"


async def handle_list_tools_with_unserializable(
    ctx: ServerRequestContext, params: types.PaginatedRequestParams | None
) -> types.ListToolsResult:
    return types.ListToolsResult(
        tools=[
            Tool(name="echo_unicode", input_schema={"type": "object", "properties": {"text": {"type": "string"}}}),
            Tool(name="bad_name", input_schema={"type": "object"}),
            Tool(name="ask", input_schema={"type": "object", "properties": {"mode": {"type": "string"}}}),
            Tool(name="ask_related", input_schema={"type": "object", "properties": {"mode": {"type": "string"}}}),
            Tool(name="report", input_schema={"type": "object"}),
            Tool(name="shout", input_schema={"type": "object"}),
        ]
    )


async def handle_call_tool_with_unserializable(
    ctx: ServerRequestContext, params: types.CallToolRequestParams
) -> types.CallToolResult:
    if params.name == "bad_name":
        # A lone surrogate, as produced by a non-UTF-8 filename: valid in a Python
        # string, impossible to encode as UTF-8 JSON.
        return types.CallToolResult(content=[TextContent(type="text", text="bad\udcffname")])
    if params.name == "ask":
        assert params.arguments is not None
        message = "bad\udcffname" if params.arguments["mode"] == "bad" else "Pick one."
        try:
            result = await ctx.session.elicit_form(
                message=message, requested_schema={"type": "object", "properties": {}}
            )
        except MCPError as exc:
            return types.CallToolResult(content=[TextContent(type="text", text=f"contained {exc.code}")])
        return types.CallToolResult(content=[TextContent(type="text", text=f"answered {result.action}")])
    if params.name == "ask_related":
        assert params.arguments is not None
        message = "bad\udcffname" if params.arguments["mode"] == "bad" else "Pick one."
        try:
            result = await ctx.session.elicit_form(
                message=message,
                requested_schema={"type": "object", "properties": {}},
                related_request_id=ctx.request_id,
            )
        except MCPError as exc:
            return types.CallToolResult(content=[TextContent(type="text", text=f"contained {exc.code}")])
        return types.CallToolResult(content=[TextContent(type="text", text=f"answered {result.action}")])
    if params.name == "report":
        token = (ctx.meta or {}).get("progress_token")
        assert token is not None
        await ctx.session.send_progress_notification(progress_token=token, progress=0.5, message="bad\udcffname")
        await ctx.session.send_progress_notification(progress_token=token, progress=1.0, message="clean")
        return types.CallToolResult(content=[TextContent(type="text", text="reported")])
    if params.name == "shout":
        # Unrelated to this call (a token nobody is tracking), so these ride the
        # standalone GET stream rather than the call's own stream.
        await ctx.session.send_progress_notification(progress_token="unrelated", progress=0.25, message="first")
        await ctx.session.send_progress_notification(progress_token="unrelated", progress=0.5, message="bad\udcffname")
        await ctx.session.send_progress_notification(progress_token="unrelated", progress=1.0, message="clean")
        return types.CallToolResult(content=[TextContent(type="text", text="shouted")])
    assert params.name == "echo_unicode"
    assert params.arguments is not None
    return types.CallToolResult(content=[TextContent(type="text", text=f"Echo: {params.arguments['text']}")])


@asynccontextmanager
async def unserializable_session(
    json_response: bool, elicitation_callback: ElicitationFnT | None = None
) -> AsyncIterator[ClientSession]:
    """Yield an initialized ClientSession to a server with unserializable messages."""
    server = Server(
        name="unserializable_test_server",
        on_list_tools=handle_list_tools_with_unserializable,
        on_call_tool=handle_call_tool_with_unserializable,
    )
    session_manager = StreamableHTTPSessionManager(app=server, json_response=json_response)
    app = Starlette(routes=[Mount("/mcp", app=session_manager.handle_request)])

    async with (
        session_manager.run(),
        httpx2.AsyncClient(transport=StreamingASGITransport(app), base_url=BASE_URL) as http_client,
        streamable_http_client(f"{BASE_URL}/mcp", http_client=http_client) as (read_stream, write_stream),
        ClientSession(read_stream, write_stream, elicitation_callback=elicitation_callback) as session,
    ):
        await session.initialize()
        yield session


@pytest.mark.anyio
async def test_streamable_http_sse_unserializable_tool_result_fails_the_call_not_the_session() -> None:
    """A tool result that cannot be serialised fails that call with an internal error; the session survives.

    SDK-defined containment for issue #3707 on the SSE response path.
    """
    async with unserializable_session(json_response=False) as session:
        with pytest.raises(MCPError) as excinfo:
            await session.call_tool("bad_name")
        assert excinfo.value.code == INTERNAL_ERROR

        result = await session.call_tool("echo_unicode", arguments={"text": "still alive"})
        content = result.content[0]
        assert isinstance(content, TextContent)
        assert content.text == "Echo: still alive"


@pytest.mark.anyio
async def test_streamable_http_json_unserializable_tool_result_fails_the_call_not_the_session() -> None:
    """A tool result that cannot be serialised fails that call with an internal error; the session survives.

    SDK-defined containment for issue #3707 on the plain JSON response path.
    """
    async with unserializable_session(json_response=True) as session:
        with pytest.raises(MCPError) as excinfo:
            await session.call_tool("bad_name")
        assert excinfo.value.code == INTERNAL_ERROR

        result = await session.call_tool("echo_unicode", arguments={"text": "still alive"})
        content = result.content[0]
        assert isinstance(content, TextContent)
        assert content.text == "Echo: still alive"


@pytest.mark.anyio
async def test_streamable_http_unserializable_request_fails_the_call_not_the_session() -> None:
    """A request that cannot be serialised fails locally with an internal error; the session survives.

    SDK-defined containment for issue #3707 on the client writer: the request never
    leaves the client, and the caller's wait ends instead of hanging.
    """
    async with unserializable_session(json_response=False) as session:
        with pytest.raises(MCPError) as excinfo:
            await session.call_tool("echo_unicode", arguments={"text": "bad\udcffname"})
        assert excinfo.value.code == INTERNAL_ERROR

        result = await session.call_tool("echo_unicode", arguments={"text": "still alive"})
        content = result.content[0]
        assert isinstance(content, TextContent)
        assert content.text == "Echo: still alive"


@pytest.mark.anyio
async def test_streamable_http_unserializable_elicitation_request_is_contained_at_the_server_writer() -> None:
    """An elicitation request that cannot be serialised fails the server's wait with an internal error.

    SDK-defined containment for issue #3707: the request never reaches the client, the
    handler's wait resolves with the containment error, and the session survives.
    """
    calls: list[types.ElicitRequestParams] = []

    async def elicitation_callback(
        context: ClientRequestContext, params: types.ElicitRequestParams
    ) -> types.ElicitResult:
        calls.append(params)
        return types.ElicitResult(action="accept", content={})

    async with unserializable_session(json_response=False, elicitation_callback=elicitation_callback) as session:
        result = await session.call_tool("ask", arguments={"mode": "bad"})
        content = result.content[0]
        assert isinstance(content, TextContent)
        assert content.text == f"contained {INTERNAL_ERROR}"
        assert calls == []

        # A clean elicitation still round-trips afterwards.
        result = await session.call_tool("ask", arguments={"mode": "clean"})
        content = result.content[0]
        assert isinstance(content, TextContent)
        assert content.text == "answered accept"
        assert len(calls) == 1

        result = await session.call_tool("echo_unicode", arguments={"text": "still alive"})
        content = result.content[0]
        assert isinstance(content, TextContent)
        assert content.text == "Echo: still alive"


@pytest.mark.anyio
async def test_streamable_http_unserializable_elicitation_response_is_replaced_with_an_internal_error() -> None:
    """An elicitation response that cannot be serialised reaches the server as an internal error.

    SDK-defined containment for issue #3707: the error reply stands in for the response
    on the wire, so the server's wait resolves and the session survives.
    """

    async def elicitation_callback(
        context: ClientRequestContext, params: types.ElicitRequestParams
    ) -> types.ElicitResult:
        return types.ElicitResult(action="accept", content={"name": "bad\udcffname"})

    async with unserializable_session(json_response=False, elicitation_callback=elicitation_callback) as session:
        result = await session.call_tool("ask", arguments={"mode": "clean"})
        content = result.content[0]
        assert isinstance(content, TextContent)
        assert content.text == f"contained {INTERNAL_ERROR}"

        result = await session.call_tool("echo_unicode", arguments={"text": "still alive"})
        content = result.content[0]
        assert isinstance(content, TextContent)
        assert content.text == "Echo: still alive"


@pytest.mark.anyio
async def test_streamable_http_unserializable_progress_notification_is_dropped() -> None:
    """A progress notification that cannot be serialised is dropped; later progress still arrives.

    SDK-defined containment for issue #3707: nobody waits on a notification, so the
    writer drops it and carries on with the next message.
    """
    messages: list[str | None] = []

    async def collect(progress: float, total: float | None, message: str | None) -> None:
        messages.append(message)

    async with unserializable_session(json_response=False) as session:
        result = await session.call_tool("report", progress_callback=collect)
        content = result.content[0]
        assert isinstance(content, TextContent)
        assert content.text == "reported"
        assert messages == ["clean"]


@pytest.mark.anyio
async def test_streamable_http_unserializable_client_notification_is_dropped() -> None:
    """A client notification that cannot be serialised is dropped; the session survives.

    SDK-defined containment for issue #3707 on the client writer.
    """
    async with unserializable_session(json_response=False) as session:
        await session.send_notification(
            types.ProgressNotification(
                params=types.ProgressNotificationParams(progress_token="bad\udcfftoken", progress=0.5)
            )
        )

        result = await session.call_tool("echo_unicode", arguments={"text": "still alive"})
        content = result.content[0]
        assert isinstance(content, TextContent)
        assert content.text == "Echo: still alive"


@pytest.mark.anyio
async def test_streamable_http_unserializable_related_request_is_contained_on_the_request_stream() -> None:
    """An elicitation bound to the call's stream that cannot be serialised fails the server's wait.

    SDK-defined containment for issue #3707 on the per-request SSE writer: the request
    never reaches the client, the handler's wait resolves with the containment error,
    and the session survives.
    """
    calls: list[types.ElicitRequestParams] = []

    async def elicitation_callback(
        context: ClientRequestContext, params: types.ElicitRequestParams
    ) -> types.ElicitResult:
        calls.append(params)
        return types.ElicitResult(action="accept", content={})

    async with unserializable_session(json_response=False, elicitation_callback=elicitation_callback) as session:
        result = await session.call_tool("ask_related", arguments={"mode": "bad"})
        content = result.content[0]
        assert isinstance(content, TextContent)
        assert content.text == f"contained {INTERNAL_ERROR}"
        assert calls == []

        # A clean related elicitation still round-trips afterwards.
        result = await session.call_tool("ask_related", arguments={"mode": "clean"})
        content = result.content[0]
        assert isinstance(content, TextContent)
        assert content.text == "answered accept"
        assert len(calls) == 1

        result = await session.call_tool("echo_unicode", arguments={"text": "still alive"})
        content = result.content[0]
        assert isinstance(content, TextContent)
        assert content.text == "Echo: still alive"


async def _post_shout(http: httpx2.AsyncClient, session_id: str, request_id: int) -> None:
    """POST a tools/call for the `shout` tool and drain its response stream.

    The call's notifications ride the standalone GET stream, so this stream
    carries only the response; reading it to its end also exercises
    `_read_until_clean`'s stream-closed path.
    """
    body = JSONRPCRequest(
        jsonrpc="2.0", id=request_id, method="tools/call", params={"name": "shout", "arguments": {}}
    ).model_dump_json(by_alias=True, exclude_none=True)
    async with http.stream("POST", "/mcp", content=body, headers=base_headers(session_id=session_id)) as response:
        seen = await _read_until_clean(response)
    assert len(seen) == 1
    _event_id, payload = seen[0]
    assert payload["id"] == request_id
    assert "result" in payload


def _is_clean(payload: dict[str, Any]) -> bool:
    params = payload.get("params")
    if not isinstance(params, dict):
        return False
    params = cast("dict[str, Any]", params)
    return payload.get("method") == "notifications/progress" and params.get("message") == "clean"


async def _read_until_clean(response: httpx2.Response) -> list[tuple[str | None, Any]]:
    """Read SSE events until the `clean` progress notification arrives or the stream ends.

    Returns the (id, payload) pairs read. Priming events carry no data and are
    skipped, as the SDK's own parsers skip them. Payloads are compared as JSON
    dicts because these tests assert wire content.
    """
    seen: list[tuple[str | None, Any]] = []
    async for event in httpx2.EventSource(response):
        if not event.data:
            continue
        payload = json.loads(event.data)
        seen.append((event.id, payload))
        if _is_clean(payload):
            break
    return seen


@pytest.mark.anyio
async def test_streamable_http_replay_skips_an_event_that_cannot_be_serialized() -> None:
    """A stored event that cannot be serialised is skipped when its stream is replayed.

    SDK-defined containment for issue #3707 in the resumability path: the event was
    stored before its first send failed, so the replay must drop it instead of dying
    on it. Driven over raw HTTP because the assertion is about which events arrive
    on a resumed wire.
    """
    server = Server(
        name="unserializable_test_server",
        on_list_tools=handle_list_tools_with_unserializable,
        on_call_tool=handle_call_tool_with_unserializable,
    )
    first = {
        "jsonrpc": "2.0",
        "method": "notifications/progress",
        "params": {"progressToken": "unrelated", "progress": 0.25, "message": "first"},
    }
    clean = {
        "jsonrpc": "2.0",
        "method": "notifications/progress",
        "params": {"progressToken": "unrelated", "progress": 1.0, "message": "clean"},
    }

    async with mounted_app(server, event_store=SequencedEventStore(), retry_interval=0) as (http, _manager):
        session_id = await initialize_via_http(http)
        with anyio.fail_after(5):
            async with http.stream("GET", "/mcp", headers=base_headers(session_id=session_id)) as get_response:
                await _post_shout(http, session_id, 1)
                # The bad notification was dropped at first send; its neighbours arrive.
                seen = await _read_until_clean(get_response)
                assert [payload for _id, payload in seen] == [first, clean]
                first_id = seen[0][0]
                assert first_id is not None

            # Resume from the first notification's id: the replay walks over the
            # stored bad event and delivers only the clean one.
            resume_headers = base_headers(session_id=session_id) | {"last-event-id": first_id}
            async with http.stream("GET", "/mcp", headers=resume_headers) as resumed:  # pragma: no branch
                replayed = await _read_until_clean(resumed)
                assert [payload for _id, payload in replayed] == [clean]


@pytest.mark.anyio
async def test_streamable_http_resumed_stream_skips_a_live_event_that_cannot_be_serialized() -> None:
    """A live event that cannot be serialised is skipped on a resumed stream's live tail.

    SDK-defined containment for issue #3707 in the resumability path: after the
    replay, the resumed stream forwards new events for its stream, and the same
    containment applies to them. Driven over raw HTTP because the assertion is
    about which events arrive on a resumed wire.
    """
    server = Server(
        name="unserializable_test_server",
        on_list_tools=handle_list_tools_with_unserializable,
        on_call_tool=handle_call_tool_with_unserializable,
    )
    first = {
        "jsonrpc": "2.0",
        "method": "notifications/progress",
        "params": {"progressToken": "unrelated", "progress": 0.25, "message": "first"},
    }
    clean = {
        "jsonrpc": "2.0",
        "method": "notifications/progress",
        "params": {"progressToken": "unrelated", "progress": 1.0, "message": "clean"},
    }

    async with mounted_app(server, event_store=SequencedEventStore(), retry_interval=0) as (http, _manager):
        session_id = await initialize_via_http(http)
        with anyio.fail_after(5):
            async with http.stream("GET", "/mcp", headers=base_headers(session_id=session_id)) as get_response:
                await _post_shout(http, session_id, 1)
                seen = await _read_until_clean(get_response)
                assert [payload for _id, payload in seen] == [first, clean]
                clean_id = seen[-1][0]
                assert clean_id is not None

            resume_headers = base_headers(session_id=session_id) | {"last-event-id": clean_id}
            async with http.stream("GET", "/mcp", headers=resume_headers) as resumed:  # pragma: no branch
                await _post_shout(http, session_id, 2)
                live = await _read_until_clean(resumed)
                assert [payload for _id, payload in live] == [first, clean]
