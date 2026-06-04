import asyncio
import base64
import json
import os
import tempfile
from types import SimpleNamespace
from pathlib import Path

import pytest
from fastapi import HTTPException

_test_db = Path(tempfile.gettempdir()) / "odysseus_chatgpt_codex_test.db"
os.environ.setdefault("DATABASE_URL", f"sqlite:///{_test_db.as_posix()}")

import services.chatgpt_codex as chatgpt_codex
from src import endpoint_resolver, llm_core


def _jwt(payload):
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    encoded = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
    return f"header.{encoded}.signature"


def test_internal_url_round_trips_endpoint_id():
    url = chatgpt_codex.internal_url_for_endpoint("ep_123")

    assert url == "odysseus://chatgpt-codex/ep_123"
    assert chatgpt_codex.is_internal_url(url) is True
    assert chatgpt_codex.endpoint_id_from_internal_url(url) == "ep_123"
    assert chatgpt_codex.endpoint_id_from_internal_url("https://api.openai.com/v1") == ""


def test_chatgpt_claims_parse_account_plan_and_fedramp():
    token = _jwt({
        "email": "user@example.com",
        "https://api.openai.com/auth": {
            "chatgpt_account_id": "acct_abc",
            "chatgpt_user_id": "user_abc",
            "chatgpt_plan_type": {"known": "plus"},
            "chatgpt_account_is_fedramp": True,
        },
    })

    claims = chatgpt_codex._parse_chatgpt_claims(token)

    assert claims == {
        "email": "user@example.com",
        "account_id": "acct_abc",
        "chatgpt_user_id": "user_abc",
        "plan_type": "plus",
        "fedramp": True,
    }


def test_codex_token_columns_are_encrypted():
    from core.database import ChatgptCodexCredential, EncryptedText

    assert isinstance(ChatgptCodexCredential.__table__.c.access_token.type, EncryptedText)
    assert isinstance(ChatgptCodexCredential.__table__.c.refresh_token.type, EncryptedText)
    assert isinstance(ChatgptCodexCredential.__table__.c.id_token.type, EncryptedText)


def test_responses_payload_maps_chat_messages():
    payload = chatgpt_codex.build_responses_payload(
        "gpt-5.3-codex",
        [
            {"role": "system", "content": "Be terse."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
            {"role": "tool", "tool_call_id": "call_1", "content": "tool output"},
        ],
        stream=True,
    )

    assert payload["model"] == "gpt-5.3-codex"
    assert payload["instructions"] == "Be terse."
    assert payload["input"][0]["role"] == "user"
    assert payload["input"][0]["content"] == [{"type": "input_text", "text": "Hello"}]
    assert payload["input"][1]["role"] == "assistant"
    assert payload["input"][1]["content"] == [{"type": "output_text", "text": "Hi"}]
    assert payload["input"][2]["role"] == "user"
    assert "Tool result (call_1):" in payload["input"][2]["content"][0]["text"]
    assert payload["stream"] is True
    assert payload["client_metadata"]["odysseus_provider"] == chatgpt_codex.PROVIDER_TYPE


def test_parse_model_ids_accepts_codex_shapes_and_dedupes():
    data = {
        "models": [{"slug": "gpt-5.3-codex"}, {"id": "codex-mini-latest"}],
        "data": [{"id": "gpt-5.3-codex"}, {"model": "gpt-5-codex"}],
    }

    assert chatgpt_codex._parse_model_ids(data) == [
        "gpt-5.3-codex",
        "codex-mini-latest",
        "gpt-5-codex",
    ]


def test_auth_headers_include_codex_client_metadata():
    runtime = chatgpt_codex.RuntimeAuth(
        endpoint_id="ep_123",
        credential_id="cred_123",
        access_token="access",
        account_id="acct_123",
        fedramp=True,
        codex_base_url="https://chatgpt.com/backend-api/codex",
    )

    headers = chatgpt_codex.auth_headers_from_runtime(runtime)

    assert headers["Authorization"] == "Bearer access"
    assert headers["ChatGPT-Account-ID"] == "acct_123"
    assert headers["X-OpenAI-Fedramp"] == "true"
    assert headers["version"] == chatgpt_codex.CODEX_CLIENT_VERSION


def test_list_model_ids_sends_client_version(monkeypatch):
    seen = {}

    class _Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {"models": [{"slug": "gpt-5.5"}]}

    def fake_get(url, headers=None, params=None, timeout=None):
        seen.update({"url": url, "headers": headers, "params": params, "timeout": timeout})
        return _Response()

    monkeypatch.setattr(chatgpt_codex.httpx, "get", fake_get)
    runtime = chatgpt_codex.RuntimeAuth(
        endpoint_id="ep_123",
        credential_id="cred_123",
        access_token="access",
        account_id="acct_123",
        fedramp=False,
        codex_base_url="https://chatgpt.com/backend-api/codex",
    )

    assert chatgpt_codex.list_model_ids_with_auth(runtime, timeout=17) == ["gpt-5.5"]
    assert seen["url"] == "https://chatgpt.com/backend-api/codex/models"
    assert seen["params"] == {"client_version": chatgpt_codex.CODEX_CLIENT_VERSION}
    assert seen["headers"]["version"] == chatgpt_codex.CODEX_CLIENT_VERSION
    assert seen["timeout"] == 17


def test_strict_model_discovery_raises_instead_of_falling_back(monkeypatch):
    def fake_get(*args, **kwargs):
        raise chatgpt_codex.httpx.RequestError("network down")

    monkeypatch.setattr(chatgpt_codex.httpx, "get", fake_get)
    runtime = chatgpt_codex.RuntimeAuth(
        endpoint_id="ep_123",
        credential_id="cred_123",
        access_token="access",
        account_id="acct_123",
        fedramp=False,
        codex_base_url="https://chatgpt.com/backend-api/codex",
    )

    with pytest.raises(HTTPException) as exc:
        chatgpt_codex.list_model_ids_with_auth(runtime, strict=True)

    assert exc.value.status_code == 502


def test_non_strict_empty_model_response_returns_empty_list(monkeypatch):
    class _Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {"models": []}

    monkeypatch.setattr(chatgpt_codex.httpx, "get", lambda *args, **kwargs: _Response())
    runtime = chatgpt_codex.RuntimeAuth(
        endpoint_id="ep_123",
        credential_id="cred_123",
        access_token="access",
        account_id="acct_123",
        fedramp=False,
        codex_base_url="https://chatgpt.com/backend-api/codex",
    )

    assert chatgpt_codex.list_model_ids_with_auth(runtime) == []


def test_internal_model_discovery_forwards_strict(monkeypatch):
    runtime = chatgpt_codex.RuntimeAuth(
        endpoint_id="ep_123",
        credential_id="cred_123",
        access_token="access",
        account_id="acct_123",
        fedramp=False,
        codex_base_url="https://chatgpt.com/backend-api/codex",
    )
    seen = {}

    def fake_auth(url):
        seen["url"] = url
        return runtime

    def fake_list(auth, timeout=30, strict=False):
        seen.update({"auth": auth, "timeout": timeout, "strict": strict})
        return ["gpt-5.5"]

    monkeypatch.setattr(chatgpt_codex, "runtime_auth_for_internal_url", fake_auth)
    monkeypatch.setattr(chatgpt_codex, "list_model_ids_with_auth", fake_list)

    assert chatgpt_codex.list_model_ids_for_internal_url(
        "odysseus://chatgpt-codex/ep_123",
        timeout=9,
        strict=True,
    ) == ["gpt-5.5"]
    assert seen == {
        "url": "odysseus://chatgpt-codex/ep_123",
        "auth": runtime,
        "timeout": 9,
        "strict": True,
    }


def test_llm_core_list_model_ids_uses_cached_codex_catalog(monkeypatch):
    from core import database as core_database

    endpoint = SimpleNamespace(cached_models=json.dumps(["gpt-5.5", "gpt-5.4"]))

    class _Query:
        def filter(self, *args):
            return self

        def first(self):
            return endpoint

    class _Db:
        def query(self, model):
            return _Query()

        def close(self):
            pass

    monkeypatch.setattr(core_database, "SessionLocal", lambda: _Db())
    monkeypatch.setattr(
        chatgpt_codex,
        "list_model_ids_for_internal_url",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("live Codex probe")),
    )

    assert llm_core.list_model_ids("odysseus://chatgpt-codex/ep_123") == ["gpt-5.5", "gpt-5.4"]


def test_owner_status_requires_enabled_endpoint_for_connected(monkeypatch):
    credential = SimpleNamespace(
        id="cred_123",
        owner="alice",
        is_active=True,
        email="alice@example.com",
        account_id="acct_123",
        plan_type="plus",
        last_refresh_at=None,
        last_error=None,
    )
    endpoint = SimpleNamespace(
        id="ep_123",
        provider_type=chatgpt_codex.PROVIDER_TYPE,
        credential_id="cred_123",
        is_enabled=False,
        cached_models=json.dumps(["gpt-5.5"]),
    )

    class _Query:
        def __init__(self, value):
            self.value = value

        def filter(self, *args):
            return self

        def first(self):
            return self.value

    class _Db:
        def query(self, model):
            if model is chatgpt_codex.ChatgptCodexCredential:
                return _Query(credential)
            return _Query(endpoint)

        def close(self):
            pass

    monkeypatch.setattr(chatgpt_codex, "SessionLocal", _Db)

    status = chatgpt_codex.owner_status("alice")

    assert status["credential_connected"] is True
    assert status["connected"] is False
    assert status["endpoint_enabled"] is False
    assert status["endpoint_id"] == "ep_123"
    assert status["models"] == []


def test_disconnect_owner_returns_disabled_endpoint_ids(monkeypatch):
    credential = SimpleNamespace(id="cred_123", owner="alice", is_active=True, updated_at=None)
    endpoint = SimpleNamespace(
        id="ep_123",
        is_enabled=True,
        cached_models=json.dumps(["gpt-5.5"]),
        hidden_models=json.dumps(["old-hidden"]),
        updated_at=None,
    )

    class _Query:
        def __init__(self, values):
            self.values = values

        def filter(self, *args):
            return self

        def all(self):
            return list(self.values)

    class _Db:
        def query(self, model):
            if model is chatgpt_codex.ChatgptCodexCredential:
                return _Query([credential])
            return _Query([endpoint])

        def commit(self):
            pass

        def close(self):
            pass

    monkeypatch.setattr(chatgpt_codex, "SessionLocal", _Db)

    result = chatgpt_codex.disconnect_owner("alice")

    assert result == {"credentials": 1, "endpoints": 1, "endpoint_ids": ["ep_123"]}
    assert credential.is_active is False
    assert endpoint.is_enabled is False
    assert endpoint.cached_models is None
    assert endpoint.hidden_models is None


def test_refresh_route_uses_strict_model_discovery(monkeypatch):
    import routes.chatgpt_codex_routes as codex_routes

    endpoint = SimpleNamespace(id="ep_123", cached_models=None)
    invalidated = []
    seen = {}

    class _Query:
        def filter(self, *args):
            return self

        def first(self):
            return endpoint

    class _Db:
        def query(self, model):
            return _Query()

        def commit(self):
            pass

        def close(self):
            pass

    def fake_models(url, timeout=30, strict=False):
        seen.update({"url": url, "timeout": timeout, "strict": strict})
        return ["gpt-5.5"]

    monkeypatch.setattr(codex_routes, "require_user", lambda request: "alice")
    monkeypatch.setattr(
        codex_routes.chatgpt_codex,
        "owner_status",
        lambda owner: {"connected": True, "endpoint_id": "ep_123"},
    )
    monkeypatch.setattr(codex_routes.chatgpt_codex, "list_model_ids_for_internal_url", fake_models)
    monkeypatch.setattr(codex_routes, "SessionLocal", _Db)
    monkeypatch.setattr(codex_routes, "invalidate_model_endpoint_cache", lambda: invalidated.append(True))

    router = codex_routes.setup_chatgpt_codex_routes()
    refresh = next(route.endpoint for route in router.routes if route.path.endswith("/refresh"))

    assert refresh(SimpleNamespace()) == {
        "models": ["gpt-5.5"],
        "connected": True,
        "endpoint_id": "ep_123",
    }
    assert seen == {
        "url": "odysseus://chatgpt-codex/ep_123",
        "timeout": 20,
        "strict": True,
    }
    assert json.loads(endpoint.cached_models) == ["gpt-5.5"]
    assert invalidated == [True]


def test_disconnect_route_clears_disabled_endpoint_references(monkeypatch):
    import routes.chatgpt_codex_routes as codex_routes

    cleaned = []
    invalidated = []

    monkeypatch.setattr(codex_routes, "require_user", lambda request: "alice")
    monkeypatch.setattr(
        codex_routes.chatgpt_codex,
        "disconnect_owner",
        lambda owner: {"credentials": 1, "endpoints": 2, "endpoint_ids": ["ep_a", "ep_b"]},
    )

    def fake_cleanup(endpoint_id, include_speech=True):
        cleaned.append((endpoint_id, include_speech))
        return {
            "cleared_settings": [f"settings:{endpoint_id}"],
            "cleared_user_preferences": 1,
        }

    monkeypatch.setattr(codex_routes, "clear_model_endpoint_references", fake_cleanup)
    monkeypatch.setattr(codex_routes, "invalidate_model_endpoint_cache", lambda: invalidated.append(True))

    router = codex_routes.setup_chatgpt_codex_routes()
    disconnect = next(route.endpoint for route in router.routes if route.path.endswith("/disconnect"))

    assert disconnect(SimpleNamespace()) == {
        "disconnected": True,
        "credentials": 1,
        "endpoints": 2,
        "endpoint_ids": ["ep_a", "ep_b"],
        "cleared_settings": ["settings:ep_a", "settings:ep_b"],
        "cleared_user_preferences": 2,
        "deleted_endpoint_rows": 0,
        "cleared_tasks": 0,
        "paused_tasks": 0,
    }
    assert cleaned == [("ep_a", True), ("ep_b", True)]
    assert invalidated == [True]


def test_disconnect_deletes_chatgpt_codex_endpoint_rows(monkeypatch):
    import core.database as core_db
    import routes.chatgpt_codex_routes as codex_routes

    class _Predicate:
        def __init__(self, check):
            self._check = check

        def __call__(self, row):
            return self._check(row)

    class _Column:
        def __init__(self, name):
            self.name = name

        def __eq__(self, value):
            return _Predicate(lambda row: getattr(row, self.name) == value)

        def in_(self, values):
            allowed = set(values)
            return _Predicate(lambda row: getattr(row, self.name) in allowed)

    class _ModelEndpoint:
        id = _Column("id")
        provider_type = _Column("provider_type")

    rows = [
        SimpleNamespace(id="ep_a", provider_type=chatgpt_codex.PROVIDER_TYPE),
        SimpleNamespace(id="ep_b", provider_type=chatgpt_codex.PROVIDER_TYPE),
        SimpleNamespace(id="regular", provider_type="openai_compat"),
    ]
    commits = []

    class _Query:
        def __init__(self, rows):
            self.rows = rows
            self._predicates = []

        def filter(self, *predicates):
            self._predicates.extend(p for p in predicates if callable(p))
            return self

        def delete(self, synchronize_session=False):
            kept = []
            deleted = 0
            for row in self.rows:
                if all(predicate(row) for predicate in self._predicates):
                    deleted += 1
                else:
                    kept.append(row)
            self.rows[:] = kept
            return deleted

    class _Db:
        def query(self, model):
            assert model is _ModelEndpoint
            return _Query(rows)

        def commit(self):
            commits.append(True)

        def close(self):
            pass

    monkeypatch.setattr(core_db, "ModelEndpoint", _ModelEndpoint)
    monkeypatch.setattr(codex_routes, "SessionLocal", lambda: _Db())

    assert codex_routes._delete_endpoint_rows(["ep_a", "missing"]) == 1
    assert [row.id for row in rows] == ["ep_b", "regular"]
    assert commits == [True]


def test_disconnect_ownerless_mode_clears_null_owner_tasks(monkeypatch):
    import core.database as core_db
    import routes.chatgpt_codex_routes as codex_routes

    class _Predicate:
        def __init__(self, check):
            self._check = check

        def __call__(self, row):
            return self._check(row)

    class _Column:
        def __init__(self, name):
            self.name = name

        def __eq__(self, value):
            return _Predicate(lambda row: getattr(row, self.name) == value)

        def in_(self, values):
            allowed = set(values)
            return _Predicate(lambda row: getattr(row, self.name) in allowed)

    class _ScheduledTask:
        owner = _Column("owner")
        endpoint_url = _Column("endpoint_url")

    task = SimpleNamespace(
        owner=None,
        endpoint_url="odysseus://chatgpt-codex/ep_a",
        model="gpt-5.5",
        status="active",
        updated_at=None,
    )
    commits = []

    class _Query:
        def __init__(self, rows):
            self.rows = list(rows)

        def filter(self, *predicates):
            for predicate in predicates:
                if callable(predicate):
                    self.rows = [row for row in self.rows if predicate(row)]
            return self

        def all(self):
            return list(self.rows)

    class _Db:
        def query(self, model):
            assert model is _ScheduledTask
            return _Query([task])

        def commit(self):
            commits.append(True)

        def close(self):
            pass

    monkeypatch.setattr(core_db, "ScheduledTask", _ScheduledTask)
    monkeypatch.setattr(codex_routes, "SessionLocal", lambda: _Db())

    assert codex_routes._clear_tasks_for_endpoints("", ["ep_a"]) == {
        "cleared_tasks": 1,
        "paused_tasks": 1,
    }
    assert task.endpoint_url is None
    assert task.model is None
    assert task.status == "paused"
    assert commits == [True]


def test_chatgpt_codex_routes_reject_api_token_callers(monkeypatch):
    import routes.chatgpt_codex_routes as codex_routes

    monkeypatch.setattr(
        codex_routes.chatgpt_codex,
        "owner_status",
        lambda owner: pytest.fail("API token caller must not reach credential status"),
    )

    router = codex_routes.setup_chatgpt_codex_routes()
    status = next(route.endpoint for route in router.routes if route.path.endswith("/status"))
    request = SimpleNamespace(
        state=SimpleNamespace(
            current_user="api",
            api_token=True,
            api_token_owner="alice",
        )
    )

    with pytest.raises(HTTPException) as exc:
        status(request)

    assert exc.value.status_code == 403


def test_complete_device_flow_does_not_save_tokens_until_models_are_verified(monkeypatch):
    flow_id = "flow_test"
    chatgpt_codex._DEVICE_FLOWS[flow_id] = {
        "owner": "alice",
        "device_auth_id": "device_123",
        "user_code": "CODE-123",
        "interval": 1,
        "created_at": chatgpt_codex.time.time(),
        "issuer": "https://auth.openai.com",
    }

    class _Response:
        def __init__(self, data, status_code=200):
            self._data = data
            self.status_code = status_code
            self.is_success = 200 <= status_code < 300

        def json(self):
            return self._data

    def fake_post(url, **kwargs):
        if url.endswith("/api/accounts/deviceauth/token"):
            return _Response({"authorization_code": "auth_code", "code_verifier": "verifier"})
        if url.endswith("/oauth/token"):
            return _Response({
                "access_token": _jwt({"https://api.openai.com/auth": {"chatgpt_account_id": "acct_123"}}),
                "refresh_token": "refresh",
                "id_token": _jwt({"https://api.openai.com/auth": {"chatgpt_account_id": "acct_123"}}),
            })
        raise AssertionError(f"unexpected POST {url}")

    monkeypatch.setattr(chatgpt_codex.httpx, "post", fake_post)
    monkeypatch.setattr(
        chatgpt_codex,
        "list_model_ids_with_auth",
        lambda *args, **kwargs: (_ for _ in ()).throw(HTTPException(502, "models failed")),
    )
    monkeypatch.setattr(
        chatgpt_codex,
        "save_tokens_for_owner",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("tokens were saved before verification")),
    )

    try:
        with pytest.raises(HTTPException) as exc:
            chatgpt_codex.complete_device_flow_sync("alice", flow_id)
    finally:
        chatgpt_codex._DEVICE_FLOWS.pop(flow_id, None)

    assert exc.value.status_code == 502


def test_chatgpt_codex_async_call_skips_thinking_deltas(monkeypatch):
    async def fake_stream(url, model, messages, **kwargs):
        yield 'data: {"delta": "internal", "thinking": true}\n\n'
        yield 'data: {"delta": "answer"}\n\n'
        yield "data: [DONE]\n\n"

    monkeypatch.setattr(chatgpt_codex, "stream_chatgpt_codex_llm", fake_stream)

    result = asyncio.run(chatgpt_codex.chatgpt_codex_llm_call(
        "odysseus://chatgpt-codex/ep_123",
        "gpt-5.5",
        [{"role": "user", "content": "hi"}],
    ))

    assert result == "answer"


def test_chatgpt_codex_sync_call_does_not_duplicate_final_output_item(monkeypatch):
    runtime = chatgpt_codex.RuntimeAuth(
        endpoint_id="ep_123",
        credential_id="cred_123",
        access_token="access",
        account_id="acct_123",
        fedramp=False,
        codex_base_url="https://chatgpt.com/backend-api/codex",
    )
    monkeypatch.setattr(chatgpt_codex, "runtime_auth_for_internal_url", lambda url: runtime)

    class _StreamResponse:
        status_code = 200

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def iter_lines(self):
            return iter([
                'data: {"type": "response.output_text.delta", "delta": "OK"}',
                'data: {"type": "response.output_item.done", "item": {"type": "message", "content": [{"type": "output_text", "text": "OK"}]}}',
                'data: {"type": "response.completed", "response": {}}',
            ])

    class _Client:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def stream(self, *args, **kwargs):
            return _StreamResponse()

    monkeypatch.setattr(chatgpt_codex.httpx, "Client", _Client)

    result = chatgpt_codex.chatgpt_codex_llm_call_sync(
        "odysseus://chatgpt-codex/ep_123",
        "gpt-5.5",
        [{"role": "user", "content": "hi"}],
    )

    assert result == "OK"


def test_chatgpt_codex_sync_call_rejects_stream_eof_before_completion(monkeypatch):
    runtime = chatgpt_codex.RuntimeAuth(
        endpoint_id="ep_123",
        credential_id="cred_123",
        access_token="access",
        account_id="acct_123",
        fedramp=False,
        codex_base_url="https://chatgpt.com/backend-api/codex",
    )
    monkeypatch.setattr(chatgpt_codex, "runtime_auth_for_internal_url", lambda url: runtime)

    class _StreamResponse:
        status_code = 200

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def iter_lines(self):
            return iter(['data: {"type": "response.output_text.delta", "delta": "partial"}'])

    class _Client:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def stream(self, *args, **kwargs):
            return _StreamResponse()

    monkeypatch.setattr(chatgpt_codex.httpx, "Client", _Client)

    with pytest.raises(HTTPException) as exc:
        chatgpt_codex.chatgpt_codex_llm_call_sync(
            "odysseus://chatgpt-codex/ep_123",
            "gpt-5.5",
            [{"role": "user", "content": "hi"}],
        )

    assert exc.value.status_code == 502
    assert "ended before completion" in str(exc.value.detail)


def test_chatgpt_codex_async_stream_reports_eof_before_completion(monkeypatch):
    runtime = chatgpt_codex.RuntimeAuth(
        endpoint_id="ep_123",
        credential_id="cred_123",
        access_token="access",
        account_id="acct_123",
        fedramp=False,
        codex_base_url="https://chatgpt.com/backend-api/codex",
    )
    monkeypatch.setattr(chatgpt_codex, "runtime_auth_for_internal_url", lambda url: runtime)

    class _StreamResponse:
        status_code = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def aiter_lines(self):
            yield 'data: {"type": "response.output_text.delta", "delta": "partial"}'

    class _AsyncClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        def stream(self, *args, **kwargs):
            return _StreamResponse()

    monkeypatch.setattr(chatgpt_codex.httpx, "AsyncClient", _AsyncClient)

    async def collect():
        return [
            chunk async for chunk in chatgpt_codex.stream_chatgpt_codex_llm(
                "odysseus://chatgpt-codex/ep_123",
                "gpt-5.5",
                [{"role": "user", "content": "hi"}],
            )
        ]

    chunks = asyncio.run(collect())

    assert chunks[0] == 'data: {"delta": "partial"}\n\n'
    assert chunks[1].startswith("event: error")
    assert "ended before completion" in chunks[1]


def test_runtime_auth_rejects_endpoint_credential_owner_mismatch(monkeypatch):
    endpoint = SimpleNamespace(
        id="ep_123",
        is_enabled=True,
        provider_type=chatgpt_codex.PROVIDER_TYPE,
        credential_id="cred_123",
        owner="alice",
        provider_config="{}",
    )
    credential = SimpleNamespace(
        id="cred_123",
        owner="bob",
        is_active=True,
        access_token="access",
        account_id="acct",
        scopes="{}",
    )

    class _Query:
        def __init__(self, value):
            self.value = value

        def filter(self, *args):
            return self

        def first(self):
            return self.value

    class _Db:
        def __init__(self):
            self.calls = 0

        def query(self, model):
            self.calls += 1
            return _Query(endpoint if self.calls == 1 else credential)

        def close(self):
            pass

    monkeypatch.setattr(chatgpt_codex, "SessionLocal", _Db)

    with pytest.raises(HTTPException) as exc:
        chatgpt_codex._runtime_auth_for_endpoint_sync("ep_123")

    assert exc.value.status_code == 403


def test_codex_endpoint_visibility_is_not_shared_for_signed_in_users():
    shared_codex = SimpleNamespace(provider_type=chatgpt_codex.PROVIDER_TYPE, owner=None)
    alice_codex = SimpleNamespace(provider_type=chatgpt_codex.PROVIDER_TYPE, owner="alice")
    shared_openai = SimpleNamespace(provider_type="openai_compat", owner=None)

    assert chatgpt_codex.endpoint_visible_to_owner(shared_openai, "alice") is True
    assert chatgpt_codex.endpoint_visible_to_owner(alice_codex, "alice") is True
    assert chatgpt_codex.endpoint_visible_to_owner(alice_codex, "bob") is False
    assert chatgpt_codex.endpoint_visible_to_owner(shared_codex, "alice") is False
    assert chatgpt_codex.endpoint_visible_to_owner(shared_codex, "") is True


def test_endpoint_resolver_rejects_shared_codex_endpoint_for_signed_owner(monkeypatch):
    endpoint = SimpleNamespace(
        id="ep_123",
        is_enabled=True,
        provider_type=chatgpt_codex.PROVIDER_TYPE,
        owner=None,
        cached_models=json.dumps(["gpt-5.5"]),
        hidden_models=None,
    )

    class _Query:
        def filter(self, *args):
            return self

        def first(self):
            return endpoint

    class _Db:
        def query(self, model):
            return _Query()

        def close(self):
            pass

    monkeypatch.setattr(endpoint_resolver, "SessionLocal", _Db)

    assert endpoint_resolver.resolve_endpoint_by_id("ep_123", "gpt-5.5", owner="alice") is None
    assert endpoint_resolver.resolve_endpoint_by_id("ep_123", "gpt-5.5", owner="") == (
        "odysseus://chatgpt-codex/ep_123",
        "gpt-5.5",
        {},
    )


def test_endpoint_resolver_leaves_internal_codex_url_unmodified():
    url = "odysseus://chatgpt-codex/ep_123"

    assert endpoint_resolver.build_chat_url(url) == url
    assert endpoint_resolver.build_models_url(url) == url
    assert endpoint_resolver.build_headers("secret", url) == {}


def test_llm_call_async_dispatches_to_codex_provider(monkeypatch):
    seen = {}

    async def fake_call(url, model, messages, **kwargs):
        seen.update({"url": url, "model": model, "messages": messages, "kwargs": kwargs})
        return "provider answer"

    monkeypatch.setattr(chatgpt_codex, "chatgpt_codex_llm_call", fake_call)

    result = asyncio.run(llm_core.llm_call_async(
        "odysseus://chatgpt-codex/ep_123",
        "gpt-5.3-codex",
        [{"role": "user", "content": "hi"}],
        timeout=42,
    ))

    assert result == "provider answer"
    assert seen["url"] == "odysseus://chatgpt-codex/ep_123"
    assert seen["model"] == "gpt-5.3-codex"
    assert seen["kwargs"]["timeout"] == 42


def test_stream_llm_dispatches_to_codex_provider(monkeypatch):
    async def fake_stream(url, model, messages, **kwargs):
        yield 'data: {"delta": "hello"}\n\n'
        yield "data: [DONE]\n\n"

    monkeypatch.setattr(chatgpt_codex, "stream_chatgpt_codex_llm", fake_stream)

    async def run():
        out = []
        async for chunk in llm_core.stream_llm(
            "odysseus://chatgpt-codex/ep_123",
            "gpt-5.3-codex",
            [{"role": "user", "content": "hi"}],
        ):
            out.append(chunk)
        return out

    assert asyncio.run(run()) == ['data: {"delta": "hello"}\n\n', "data: [DONE]\n\n"]
