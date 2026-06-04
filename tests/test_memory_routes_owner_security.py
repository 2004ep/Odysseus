import asyncio
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from routes import memory_routes
import services.chatgpt_codex as chatgpt_codex


class _MemoryManager:
    def load(self, owner=None):
        return [{"id": "mem_1", "text": "remember this", "category": "fact", "owner": owner}]

    def load_all(self):
        return []

    def extract_memory_from_chat(self, history, session):
        return []


class _SessionManager:
    def __init__(self):
        self.sessions = {}
        self.get_calls = []

    def get_session(self, session_id):
        self.get_calls.append(session_id)
        return SimpleNamespace(
            id=session_id,
            name="Victim",
            endpoint_url="odysseus://chatgpt-codex/victim_ep",
            model="gpt-5.5",
            headers={},
            history=[],
            get_context_messages=lambda: [{"role": "user", "content": "victim secret"}],
        )


def _request(user="alice"):
    return SimpleNamespace(
        state=SimpleNamespace(current_user=user, api_token=False),
        app=SimpleNamespace(state=SimpleNamespace(auth_manager=None)),
        client=SimpleNamespace(host="127.0.0.1"),
    )


def _route_endpoint(router, suffix):
    return next(route.endpoint for route in router.routes if route.path.endswith(suffix))


def test_memory_extract_rejects_unowned_session_before_llm(monkeypatch):
    import routes.session_routes as session_routes

    session_manager = _SessionManager()
    router = memory_routes.setup_memory_routes(_MemoryManager(), session_manager)
    extract = _route_endpoint(router, "/extract")

    def reject(request, session_id, session_manager=None):
        raise HTTPException(404, "Session not found")

    monkeypatch.setattr(session_routes, "_verify_session_owner", reject)
    monkeypatch.setattr(
        memory_routes,
        "llm_call_async",
        lambda *args, **kwargs: pytest.fail("LLM should not be called for an unowned session"),
    )

    with pytest.raises(HTTPException) as exc:
        asyncio.run(extract(_request("alice"), session="victim_session"))

    assert exc.value.status_code == 404
    assert session_manager.get_calls == []


def test_memory_audit_resolves_default_with_request_owner(monkeypatch):
    session_manager = _SessionManager()
    router = memory_routes.setup_memory_routes(_MemoryManager(), session_manager)
    audit = _route_endpoint(router, "/audit")
    seen = {}

    def fake_resolve(prefix, owner=None, **kwargs):
        seen["resolve"] = (prefix, owner)
        return "odysseus://chatgpt-codex/alice_ep", "gpt-5.5", {}

    async def fake_audit(memory_manager, memory_vector, endpoint_url, model, headers, owner=None):
        seen["audit"] = (endpoint_url, model, headers, owner)
        return {"before": 1, "after": 1}

    monkeypatch.setattr(memory_routes, "resolve_endpoint", fake_resolve)
    monkeypatch.setattr(memory_routes, "audit_memories", fake_audit)
    monkeypatch.setattr(
        memory_routes,
        "SessionLocal",
        lambda: pytest.fail("audit should use resolve_endpoint instead of querying ModelEndpoint directly"),
    )

    result = asyncio.run(audit(_request("alice")))

    assert result["ok"] is True
    assert seen["resolve"] == ("default", "alice")
    assert seen["audit"] == ("odysseus://chatgpt-codex/alice_ep", "gpt-5.5", {}, "alice")


def test_disconnect_owner_without_active_local_credential_does_not_disable_all_endpoints(monkeypatch):
    endpoints = [
        SimpleNamespace(id="local_ep", owner=None, is_enabled=True, updated_at=None),
        SimpleNamespace(id="alice_ep", owner="alice", is_enabled=True, updated_at=None),
    ]

    class _Query:
        def __init__(self, values, model):
            self.values = values
            self.model = model

        def filter(self, *args):
            if self.model is chatgpt_codex.ModelEndpoint and args:
                expr = str(args[0])
                if "owner IS NULL" in expr:
                    self.values = [ep for ep in self.values if ep.owner is None]
            return self

        def all(self):
            return list(self.values)

    class _Db:
        def query(self, model):
            if model is chatgpt_codex.ChatgptCodexCredential:
                return _Query([], model)
            return _Query(endpoints, model)

        def commit(self):
            pass

        def close(self):
            pass

    monkeypatch.setattr(chatgpt_codex, "SessionLocal", _Db)

    result = chatgpt_codex.disconnect_owner("")

    assert result["endpoint_ids"] == ["local_ep"]
    assert endpoints[0].is_enabled is False
    assert endpoints[1].is_enabled is True
