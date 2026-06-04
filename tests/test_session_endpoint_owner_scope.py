from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

# Import the route helper during collection so sibling session tests that use
# partial import stubs do not become the first loader of core.session_manager.
import routes.session_routes as session_routes
from routes.session_routes import _reject_raw_endpoint_url_for_non_admin


def _request(user, *, admin=False):
    auth_manager = SimpleNamespace(is_admin=lambda username: bool(admin))
    return SimpleNamespace(
        state=SimpleNamespace(current_user=user),
        app=SimpleNamespace(state=SimpleNamespace(auth_manager=auth_manager)),
    )


def test_non_admin_session_create_rejects_raw_endpoint_url_without_endpoint_id():
    with pytest.raises(HTTPException) as exc:
        _reject_raw_endpoint_url_for_non_admin(
            _request("alice", admin=False),
            "alice",
            "",
            "http://169.254.169.254/latest/meta-data",
        )

    assert exc.value.status_code == 403


def test_session_create_rejects_raw_codex_internal_url_without_endpoint_id():
    with pytest.raises(HTTPException) as exc:
        _reject_raw_endpoint_url_for_non_admin(
            _request(None, admin=False),
            None,
            "",
            "odysseus://chatgpt-codex/ep_123",
        )

    assert exc.value.status_code == 403


def test_admin_and_registered_endpoint_can_use_endpoint_url():
    _reject_raw_endpoint_url_for_non_admin(
        _request("alice", admin=False),
        "alice",
        "endpoint-id",
        "http://127.0.0.1:8000/v1/chat/completions",
    )
    _reject_raw_endpoint_url_for_non_admin(
        _request("admin", admin=True),
        "admin",
        "",
        "http://127.0.0.1:8000/v1/chat/completions",
    )


def test_session_list_includes_endpoint_id_for_chatgpt_codex_url(monkeypatch):
    session = SimpleNamespace(
        id="sid_123",
        name="Codex chat",
        model="gpt-5.5",
        endpoint_url="odysseus://chatgpt-codex/ep_123",
        rag=False,
        archived=False,
    )
    endpoint = SimpleNamespace(
        id="ep_123",
        owner="alice",
        provider_type="chatgpt_codex",
        is_enabled=True,
        base_url="odysseus://chatgpt-codex/ep_123",
    )

    class _Query:
        def __init__(self, rows):
            self.rows = rows

        def filter(self, *args):
            return self

        def distinct(self):
            return self

        def all(self):
            return list(self.rows)

    class _Db:
        def query(self, *args):
            first = args[0] if args else None
            if getattr(first, "__name__", "") == "ModelEndpoint":
                return _Query([endpoint])
            if len(args) > 1:
                return _Query([
                    SimpleNamespace(
                        id="sid_123",
                        folder=None,
                        total_input_tokens=0,
                        total_output_tokens=0,
                        is_important=False,
                        created_at=None,
                        updated_at=None,
                        last_message_at=None,
                        mode=None,
                        message_count=0,
                    )
                ])
            return _Query([])

        def close(self):
            pass

    manager = SimpleNamespace(get_sessions_for_user=lambda user: {"sid_123": session})
    monkeypatch.setattr(session_routes, "SessionLocal", lambda: _Db())

    router = session_routes.setup_session_routes(manager, {})
    list_sessions = next(
        route.endpoint for route in router.routes if route.endpoint.__name__ == "list_sessions"
    )

    result = list_sessions(_request("alice"))

    assert result[0]["endpoint_id"] == "ep_123"


def test_api_token_session_create_cannot_use_admin_raw_url_bypass():
    request = SimpleNamespace(
        state=SimpleNamespace(
            current_user="api",
            api_token=True,
            api_token_owner="admin",
        ),
        app=SimpleNamespace(state=SimpleNamespace(
            auth_manager=SimpleNamespace(is_admin=lambda username: username == "admin")
        )),
    )
    manager = SimpleNamespace()
    router = session_routes.setup_session_routes(manager, {})
    create_session = next(
        route.endpoint for route in router.routes if route.endpoint.__name__ == "create_session"
    )

    with pytest.raises(HTTPException) as exc:
        create_session(
            request,
            name="token raw",
            endpoint_url="http://169.254.169.254/latest/meta-data",
            model="gpt-test",
            skip_validation="true",
            endpoint_id="",
        )

    assert exc.value.status_code == 403


def test_chat_endpoint_recovery_paths_are_owner_scoped():
    root = Path(__file__).resolve().parents[1]
    chat_routes = (root / "routes" / "chat_routes.py").read_text(encoding="utf-8")
    chat_helpers = (root / "routes" / "chat_helpers.py").read_text(encoding="utf-8")

    assert "from src.auth_helpers import effective_user, get_current_user" in chat_routes
    assert "owner = effective_user(request)" in chat_routes
    assert "def _clear_orphaned_session_endpoint(sess, owner:" in chat_routes
    assert "def _recover_empty_session_model(sess, session_id: str, owner:" in chat_routes
    assert "q = owner_filter(q, ModelEndpoint, owner)" in chat_routes
    assert "resolve_session_auth(sess, session, owner=owner)" in chat_routes
    assert "def resolve_session_auth(sess, session_id: str, owner:" in chat_helpers
    assert "user = effective_user(request)" in chat_helpers
    assert "update_q = update_q.filter(DBSession.owner == owner)" in chat_helpers
