import asyncio
import importlib
import json
import sys
import types
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from routes import compare_routes
from routes import chat_helpers
from routes import chat_routes
from routes import model_routes
from routes import task_routes
import services.chatgpt_codex as chatgpt_codex
from src import ai_interaction
from src import database as db_mod


class _Query:
    def __init__(self, rows):
        self.rows = rows

    def filter(self, *args):
        return self

    def all(self):
        return list(self.rows)

    def first(self):
        return self.rows[0] if self.rows else None


class _Db:
    def __init__(self, rows):
        self.rows = rows

    def query(self, model):
        return _Query(self.rows)

    def close(self):
        pass


def _patch_src_database_session(monkeypatch, rows=None):
    factory = lambda: _Db(rows or [])
    active_db_mod = importlib.import_module("src.database")
    monkeypatch.setattr(db_mod, "SessionLocal", factory, raising=False)
    monkeypatch.setattr(active_db_mod, "SessionLocal", factory, raising=False)


def _import_webhook_routes():
    src_db = sys.modules.get("src.database")
    if src_db is not None and not hasattr(src_db, "Webhook"):
        setattr(src_db, "Webhook", object)
    if "src.webhook_manager" not in sys.modules:
        wm = types.ModuleType("src.webhook_manager")
        wm.WebhookManager = object
        wm.validate_webhook_url = lambda url: url
        wm.validate_events = lambda events: events
        sys.modules["src.webhook_manager"] = wm
    return importlib.import_module("routes.webhook_routes")


def test_ai_model_resolver_does_not_probe_shared_codex_for_signed_owner(monkeypatch):
    endpoints = [
        SimpleNamespace(
            id="shared_ep",
            name="Shared Codex",
            owner=None,
            provider_type=chatgpt_codex.PROVIDER_TYPE,
            api_key=None,
            cached_models=json.dumps(["gpt-5.5"]),
        ),
        SimpleNamespace(
            id="alice_ep",
            name="Alice Codex",
            owner="alice",
            provider_type=chatgpt_codex.PROVIDER_TYPE,
            api_key=None,
            cached_models=json.dumps(["gpt-5.5"]),
        ),
    ]

    _patch_src_database_session(monkeypatch, endpoints)
    monkeypatch.setattr(
        chatgpt_codex,
        "list_model_ids_for_internal_url",
        lambda *args, **kwargs: pytest.fail("AI resolver should use cached Codex models"),
    )

    url, model, headers = ai_interaction._resolve_model("gpt-5.5", owner="alice")

    assert url == "odysseus://chatgpt-codex/alice_ep"
    assert model == "gpt-5.5"
    assert headers == {}


def test_ai_list_models_does_not_enumerate_shared_codex_for_signed_owner(monkeypatch):
    endpoints = [
        SimpleNamespace(
            id="shared_ep",
            name="Shared Codex",
            owner=None,
            provider_type=chatgpt_codex.PROVIDER_TYPE,
            api_key=None,
            cached_models=json.dumps(["gpt-5.5"]),
        ),
        SimpleNamespace(
            id="alice_ep",
            name="Alice Codex",
            owner="alice",
            provider_type=chatgpt_codex.PROVIDER_TYPE,
            api_key=None,
            cached_models=json.dumps(["gpt-5.5"]),
        ),
    ]

    _patch_src_database_session(monkeypatch, endpoints)
    monkeypatch.setattr(
        chatgpt_codex,
        "list_model_ids_for_internal_url",
        lambda *args, **kwargs: pytest.fail("list_models should use cached Codex models"),
    )

    result = asyncio.run(ai_interaction.do_list_models("", owner="alice"))

    assert "Alice Codex" in result["results"]
    assert "Shared Codex" not in result["results"]


def test_send_to_session_requires_target_session_owner(monkeypatch):
    class _SessionManager:
        def get_session(self, sid):
            raise AssertionError("must not load unauthorized in-memory session")

    class _Query:
        def filter(self, *args):
            return self

        def first(self):
            return SimpleNamespace(id="victim_sid", owner="bob")

    class _Db:
        def query(self, model):
            return _Query()

        def close(self):
            pass

    _patch_src_database_session(monkeypatch)
    monkeypatch.setattr(ai_interaction, "_session_manager", _SessionManager())

    result = asyncio.run(ai_interaction.do_send_to_session("victim_sid\nhello", owner="alice"))

    assert result == {"error": "Session 'victim_sid' not found"}


def test_webhook_fallback_skips_shared_codex_for_signed_token_owner():
    webhook_routes = _import_webhook_routes()
    rows = [
        SimpleNamespace(
            id="shared_codex",
            owner=None,
            provider_type=chatgpt_codex.PROVIDER_TYPE,
            is_enabled=True,
            cached_models=json.dumps(["gpt-5.5"]),
        ),
        SimpleNamespace(
            id="alice_regular",
            owner="alice",
            provider_type="openai_compat",
            is_enabled=True,
        ),
    ]

    assert webhook_routes._first_enabled_endpoint(_Db(rows), "alice").id == "alice_regular"


def test_compare_rejects_shared_codex_internal_url_for_signed_owner(monkeypatch):
    endpoint = SimpleNamespace(
        id="shared_ep",
        owner=None,
        provider_type=chatgpt_codex.PROVIDER_TYPE,
        is_enabled=True,
    )
    monkeypatch.setattr(compare_routes, "SessionLocal", lambda: _Db([endpoint]))

    with pytest.raises(HTTPException) as exc:
        compare_routes._assert_chatgpt_codex_compare_endpoint_visible(
            "odysseus://chatgpt-codex/shared_ep",
            "alice",
        )

    assert exc.value.status_code == 403


def test_compare_allows_ownerless_codex_internal_url_in_ownerless_mode(monkeypatch):
    endpoint = SimpleNamespace(
        id="shared_ep",
        owner=None,
        provider_type=chatgpt_codex.PROVIDER_TYPE,
        is_enabled=True,
    )
    monkeypatch.setattr(compare_routes, "SessionLocal", lambda: _Db([endpoint]))

    compare_routes._assert_chatgpt_codex_compare_endpoint_visible(
        "odysseus://chatgpt-codex/shared_ep",
        "",
    )


def test_compare_start_does_not_copy_other_owner_api_key(monkeypatch):
    endpoint = SimpleNamespace(
        id="bob_ep",
        owner="bob",
        provider_type="openai_compat",
        is_enabled=True,
        base_url="https://api.example.com/v1",
        api_key="bob-secret",
    )

    class _Query:
        def __init__(self, rows):
            self.rows = list(rows)

        def filter(self, *args):
            return self

        def first(self):
            return self.rows[0] if self.rows else None

        def add(self, obj):
            pass

    class _Db:
        def query(self, model):
            return _Query([endpoint])

        def add(self, obj):
            pass

        def commit(self):
            pass

        def close(self):
            pass

    class _SessionManager:
        def __init__(self):
            self.sessions = {}

        def create_session(self, session_id, **kwargs):
            sess = SimpleNamespace(id=session_id, headers={})
            self.sessions[session_id] = sess
            return sess

    def scoped_owner_filter(query, model_cls, user, *, include_shared=True):
        query.rows = [
            row for row in query.rows
            if getattr(row, "owner", None) == user
            or (include_shared and getattr(row, "owner", None) is None)
        ]
        return query

    manager = _SessionManager()
    monkeypatch.setattr(compare_routes, "SessionLocal", lambda: _Db())
    monkeypatch.setattr(compare_routes, "owner_filter", scoped_owner_filter)

    router = compare_routes.setup_compare_routes(manager)
    start = next(route.endpoint for route in router.routes if route.path == "/api/compare/start")
    start(
        SimpleNamespace(state=SimpleNamespace(current_user="alice")),
        prompt="compare",
        model_a="model-a",
        model_b="model-b",
        endpoint_a="https://api.example.com/v1/chat/completions",
        endpoint_b="https://api.example.com/v1/chat/completions",
    )

    assert all(sess.headers == {} for sess in manager.sessions.values())


def test_compare_vote_and_record_use_api_token_owner(monkeypatch):
    comp = SimpleNamespace(
        id="cmp",
        owner="alice",
        winner=None,
        blind_mapping=json.dumps({"left": "a", "right": "b"}),
        model_a="model-a",
        model_b="model-b",
        voted_at=None,
    )
    added = []

    class _CompareDb:
        def query(self, model):
            return _Query([comp])

        def add(self, obj):
            added.append(obj)

        def commit(self):
            pass

        def close(self):
            pass

    monkeypatch.setattr(compare_routes, "SessionLocal", lambda: _CompareDb())
    router = compare_routes.setup_compare_routes(SimpleNamespace())
    vote = [route.endpoint for route in router.routes if route.path == "/api/compare/{comp_id}/vote"][-1]
    record = [route.endpoint for route in router.routes if route.path == "/api/compare/record"][-1]
    request = SimpleNamespace(state=SimpleNamespace(
        current_user="api",
        api_token=True,
        api_token_owner="alice",
    ))

    result = vote(request, comp_id="cmp", winner="left")
    record(request, compare_routes.RecordVoteRequest(
        prompt="prompt",
        models=["model-a", "model-b"],
        winner="tie",
    ))

    assert result["winner"] == "a"
    assert added[-1].owner == "alice"


@pytest.mark.asyncio
async def test_task_create_uses_api_token_owner_for_codex_endpoint(monkeypatch):
    endpoint = SimpleNamespace(
        id="alice_ep",
        owner="alice",
        provider_type=chatgpt_codex.PROVIDER_TYPE,
        is_enabled=True,
        base_url="odysseus://chatgpt-codex/alice_ep",
    )
    created = []

    class _TaskDb:
        def query(self, model):
            return _Query([endpoint])

        def add(self, obj):
            created.append(obj)

        def commit(self):
            pass

        def refresh(self, obj):
            pass

        def close(self):
            pass

    monkeypatch.setattr(task_routes, "SessionLocal", lambda: _TaskDb())
    router = task_routes.setup_task_routes(SimpleNamespace())
    create = [route.endpoint for route in router.routes if route.path == "/api/tasks"][-1]
    request = SimpleNamespace(state=SimpleNamespace(
        current_user="api",
        api_token=True,
        api_token_owner="alice",
    ))

    result = await create(request, task_routes.TaskCreate(
        name="Alice task",
        prompt="Do the thing",
        trigger_type="event",
        trigger_event="session_created",
        trigger_count=1,
        model="gpt-5.5",
        endpoint_id="alice_ep",
    ))

    assert created[-1].owner == "alice"
    assert created[-1].endpoint_url == "odysseus://chatgpt-codex/alice_ep"
    assert result["endpoint_url"] == "odysseus://chatgpt-codex/alice_ep"


def test_task_endpoint_override_rejects_raw_codex_internal_url():
    with pytest.raises(HTTPException) as exc:
        task_routes._resolve_task_endpoint_override(
            _Db([]),
            owner="alice",
            endpoint_id="",
            endpoint_url="odysseus://chatgpt-codex/victim_ep",
        )

    assert exc.value.status_code == 403


def test_task_endpoint_override_resolves_visible_codex_endpoint_id(monkeypatch):
    endpoint = SimpleNamespace(
        id="alice_ep",
        owner="alice",
        provider_type=chatgpt_codex.PROVIDER_TYPE,
        is_enabled=True,
        base_url="odysseus://chatgpt-codex/alice_ep",
    )

    assert task_routes._resolve_task_endpoint_override(
        _Db([endpoint]),
        owner="alice",
        endpoint_id="alice_ep",
        endpoint_url="odysseus://chatgpt-codex/alice_ep",
    ) == "odysseus://chatgpt-codex/alice_ep"


def test_task_run_endpoint_resolution_does_not_leak_other_owner_codex_url():
    endpoint = SimpleNamespace(
        id="victim_ep",
        owner="victim",
        provider_type=chatgpt_codex.PROVIDER_TYPE,
        is_enabled=True,
        base_url="odysseus://chatgpt-codex/victim_ep",
        cached_models=json.dumps(["gpt-5.5"]),
    )
    task = SimpleNamespace(
        owner="alice",
        endpoint_url="",
        session_id="",
        model="gpt-5.5",
    )
    run = SimpleNamespace(model="gpt-5.5")

    assert task_routes._resolve_run_endpoint(_Db([endpoint]), task, run) == ""


def test_task_run_endpoint_resolution_prefers_recorded_run_endpoint():
    task = SimpleNamespace(
        owner="alice",
        endpoint_url="https://new.example/v1/chat/completions",
        session_id="",
        model="gpt-5.5",
    )
    run = SimpleNamespace(
        model="gpt-5.5",
        endpoint_url="https://old.example/v1/chat/completions",
    )

    assert task_routes._resolve_run_endpoint(_Db([]), task, run) == "https://old.example/v1/chat/completions"


def test_task_run_history_uses_visible_resolved_endpoint_url():
    src = open(task_routes.__file__, encoding="utf-8").read()
    list_runs_block = src[src.index("@router.get(\"/{task_id}/runs\")"):src.index("@router.get(\"/meta/output-targets\")")]

    assert "\"endpoint_url\": _resolve_run_endpoint(db, task, r)" in list_runs_block


def test_api_models_uses_api_token_owner_for_codex_rows(monkeypatch):
    endpoints = [
        SimpleNamespace(
            id="shared_ep",
            name="Shared Codex",
            owner=None,
            provider_type=chatgpt_codex.PROVIDER_TYPE,
            is_enabled=True,
            base_url="odysseus://chatgpt-codex/shared_ep",
            cached_models=json.dumps(["gpt-shared"]),
            hidden_models=None,
            model_type="llm",
        ),
        SimpleNamespace(
            id="alice_ep",
            name="Alice Codex",
            owner="alice",
            provider_type=chatgpt_codex.PROVIDER_TYPE,
            is_enabled=True,
            base_url="odysseus://chatgpt-codex/alice_ep",
            cached_models=json.dumps(["gpt-5.5"]),
            hidden_models=None,
            model_type="llm",
        ),
    ]

    def scoped_owner_filter(query, model_cls, user, *, include_shared=True):
        query.rows = [
            row for row in query.rows
            if getattr(row, "owner", None) == user
            or (include_shared and getattr(row, "owner", None) is None)
        ]
        return query

    monkeypatch.setattr(model_routes, "SessionLocal", lambda: _Db(endpoints))
    monkeypatch.setattr(model_routes, "owner_filter", scoped_owner_filter)
    router = model_routes.setup_model_routes(model_discovery=None)
    api_models = [route.endpoint for route in router.routes if route.path == "/api/models"][-1]
    request = SimpleNamespace(
        state=SimpleNamespace(current_user="api", api_token=True, api_token_owner="alice"),
        app=SimpleNamespace(state=SimpleNamespace(
            auth_manager=SimpleNamespace(is_configured=True, is_admin=lambda user: False),
        )),
    )

    result = api_models(request, refresh=True)

    assert [item["endpoint_name"] for item in result["items"]] == ["Alice Codex"]


def test_default_chat_uses_api_token_owner_preferences(monkeypatch):
    endpoint = SimpleNamespace(
        id="alice_ep",
        name="Alice Codex",
        owner="alice",
        provider_type=chatgpt_codex.PROVIDER_TYPE,
        is_enabled=True,
        base_url="odysseus://chatgpt-codex/alice_ep",
        cached_models=json.dumps(["gpt-5.5"]),
        hidden_models=None,
    )

    def scoped_owner_filter(query, model_cls, user, *, include_shared=True):
        query.rows = [
            row for row in query.rows
            if getattr(row, "owner", None) == user
            or (include_shared and getattr(row, "owner", None) is None)
        ]
        return query

    import routes.prefs_routes as prefs_routes

    monkeypatch.setattr(model_routes, "SessionLocal", lambda: _Db([endpoint]))
    monkeypatch.setattr(model_routes, "owner_filter", scoped_owner_filter)
    monkeypatch.setattr(model_routes, "_load_settings", lambda: {})
    monkeypatch.setattr(
        prefs_routes,
        "_load_for_user",
        lambda user: {
            "default_endpoint_id": "alice_ep",
            "default_model": "gpt-5.5",
        } if user == "alice" else {},
    )
    router = model_routes.setup_model_routes(model_discovery=None)
    default_chat = [route.endpoint for route in router.routes if route.path == "/api/default-chat"][-1]
    request = SimpleNamespace(
        state=SimpleNamespace(current_user="api", api_token=True, api_token_owner="alice"),
        app=SimpleNamespace(state=SimpleNamespace(
            auth_manager=SimpleNamespace(is_configured=True, is_admin=lambda user: False),
        )),
    )

    result = default_chat(request)

    assert result == {
        "endpoint_id": "alice_ep",
        "endpoint_url": "odysseus://chatgpt-codex/alice_ep",
        "model": "gpt-5.5",
    }


def test_chat_model_cache_normalizer_skips_other_owner_codex_endpoint(monkeypatch):
    endpoints = [
        SimpleNamespace(
            id="victim_ep",
            owner="victim",
            provider_type=chatgpt_codex.PROVIDER_TYPE,
            is_enabled=True,
            base_url="odysseus://chatgpt-codex/victim_ep",
            cached_models=json.dumps(["gpt-victim"]),
        ),
        SimpleNamespace(
            id="alice_ep",
            owner="alice",
            provider_type=chatgpt_codex.PROVIDER_TYPE,
            is_enabled=True,
            base_url="odysseus://chatgpt-codex/alice_ep",
            cached_models=json.dumps(["gpt-alice"]),
        ),
    ]
    monkeypatch.setattr(chat_helpers, "SessionLocal", lambda: _Db(endpoints))

    sess = SimpleNamespace(
        endpoint_url="odysseus://chatgpt-codex/alice_ep",
        model="gpt-alice",
    )

    assert chat_helpers._normalize_model_id_from_cache(sess, owner="alice") == "gpt-alice"


def test_chat_orphan_guard_clears_ownerless_codex_session_for_signed_owner(monkeypatch):
    endpoint = SimpleNamespace(
        id="shared_ep",
        owner=None,
        provider_type=chatgpt_codex.PROVIDER_TYPE,
        is_enabled=True,
        base_url="odysseus://chatgpt-codex/shared_ep",
    )
    db_session = SimpleNamespace(
        id="sid",
        endpoint_url="odysseus://chatgpt-codex/shared_ep",
        model="gpt-5.5",
        updated_at=None,
    )
    commits = []

    class _Query:
        def __init__(self, rows):
            self.rows = list(rows)

        def filter(self, *args):
            return self

        def all(self):
            return list(self.rows)

        def first(self):
            return self.rows[0] if self.rows else None

    class _Db:
        def query(self, model):
            if model is chat_routes.ModelEndpoint:
                return _Query([endpoint])
            return _Query([db_session])

        def commit(self):
            commits.append(True)

        def rollback(self):
            pass

        def close(self):
            pass

    sess = SimpleNamespace(
        id="sid",
        endpoint_url="odysseus://chatgpt-codex/shared_ep",
        model="gpt-5.5",
        headers={"Authorization": "Bearer stale"},
    )
    monkeypatch.setattr(chat_routes, "SessionLocal", lambda: _Db())

    assert chat_routes._clear_orphaned_session_endpoint(sess, owner="alice") is True
    assert sess.endpoint_url == ""
    assert sess.model == ""
    assert sess.headers == {}
    assert db_session.endpoint_url == ""
    assert db_session.model == ""
    assert commits == [True]


def test_chat_search_and_rewrite_use_effective_owner_and_codex_url_guard():
    src = open(chat_routes.__file__, encoding="utf-8").read()
    search_block = src[src.index("@router.get(\"/api/search\")"):src.index("# ------------------------------------------------------------------ #", src.index("@router.get(\"/api/search\")") + 1)]
    rewrite_block = src[src.index("@router.post(\"/api/rewrite\")"):src.index("return StreamingResponse", src.index("@router.post(\"/api/rewrite\")"))]

    assert "_user = effective_user(request)" in search_block
    assert "_user = get_current_user(request)" not in search_block
    assert "owner = effective_user(request)" in rewrite_block
    assert "_assert_chatgpt_codex_url_visible(sess.endpoint_url, owner)" in rewrite_block


def test_session_compaction_uses_effective_owner_and_codex_url_guard():
    from routes import session_routes

    src = open(session_routes.__file__, encoding="utf-8").read()
    compact_block = src[src.index("@router.post(\"/session/{session_id}/compact\")"):src.index("@router.post(\"/sessions/auto-sort\")")]

    assert "user = effective_user(request)" in compact_block
    assert "resolve_endpoint(\"utility\", owner=user)" in compact_block
    assert "_assert_chatgpt_codex_url_visible(url, user)" in compact_block
    assert "owner=get_current_user(request)" not in compact_block
