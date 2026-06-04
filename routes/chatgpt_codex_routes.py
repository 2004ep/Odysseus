"""Routes for connecting a user's ChatGPT account to the Codex backend."""

from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from core.database import SessionLocal
from src.auth_helpers import effective_user, require_user
from services import chatgpt_codex
from routes.model_routes import clear_model_endpoint_references, invalidate_model_endpoint_cache


class DeviceCompleteRequest(BaseModel):
    flow_id: str


def _clear_tasks_for_endpoints(owner: str, endpoint_ids: list[str]) -> Dict[str, int]:
    endpoint_ids = [
        str(endpoint_id or "").strip()
        for endpoint_id in (endpoint_ids or [])
        if str(endpoint_id or "").strip()
    ]
    if not endpoint_ids:
        return {"cleared_tasks": 0, "paused_tasks": 0}
    urls = {chatgpt_codex.internal_url_for_endpoint(endpoint_id) for endpoint_id in endpoint_ids}
    db = SessionLocal()
    cleared = 0
    paused = 0
    try:
        from core.database import ScheduledTask
        from datetime import datetime

        q = db.query(ScheduledTask).filter(ScheduledTask.endpoint_url.in_(list(urls)))
        if owner:
            q = q.filter(ScheduledTask.owner == owner)
        else:
            q = q.filter(ScheduledTask.owner == None)  # noqa: E711
        rows = q.all()
        for task in rows:
            task.endpoint_url = None
            task.model = None
            if getattr(task, "status", None) == "active":
                task.status = "paused"
                paused += 1
            task.updated_at = datetime.utcnow()
            cleared += 1
        if cleared:
            db.commit()
    finally:
        db.close()
    return {"cleared_tasks": cleared, "paused_tasks": paused}


def _delete_endpoint_rows(endpoint_ids: list[str]) -> int:
    endpoint_ids = [
        str(endpoint_id or "").strip()
        for endpoint_id in (endpoint_ids or [])
        if str(endpoint_id or "").strip()
    ]
    if not endpoint_ids:
        return 0
    db = SessionLocal()
    try:
        from core.database import ModelEndpoint

        deleted = (
            db.query(ModelEndpoint)
            .filter(ModelEndpoint.provider_type == chatgpt_codex.PROVIDER_TYPE)
            .filter(ModelEndpoint.id.in_(endpoint_ids))
            .delete(synchronize_session=False)
        )
        if deleted:
            db.commit()
        return int(deleted or 0)
    finally:
        db.close()


def setup_chatgpt_codex_routes() -> APIRouter:
    router = APIRouter(prefix="/api/chatgpt-codex", tags=["chatgpt-codex"])

    def _browser_owner(request: Request) -> str:
        owner = require_user(request)
        state = getattr(request, "state", None)
        if getattr(state, "api_token", False):
            raise HTTPException(403, "ChatGPT/Codex account management requires browser login")
        try:
            return effective_user(request) or owner or ""
        except Exception:
            return owner or ""

    def _refresh_models_for_owner(owner: str) -> Dict[str, Any]:
        status = chatgpt_codex.owner_status(owner)
        endpoint_id = status.get("endpoint_id")
        if not endpoint_id:
            return {"models": [], "connected": False}
        models = chatgpt_codex.list_model_ids_for_internal_url(
            chatgpt_codex.internal_url_for_endpoint(endpoint_id),
            timeout=20,
            strict=True,
        )
        db = SessionLocal()
        try:
            from core.database import ModelEndpoint
            import json

            ep = db.query(ModelEndpoint).filter(ModelEndpoint.id == endpoint_id).first()
            if ep:
                ep.cached_models = json.dumps(models)
                db.commit()
                invalidate_model_endpoint_cache()
        finally:
            db.close()
        return {"models": models, "connected": True, "endpoint_id": endpoint_id}

    @router.get("/status")
    def status(request: Request) -> Dict[str, Any]:
        owner = _browser_owner(request)
        return chatgpt_codex.owner_status(owner)

    @router.post("/device/start")
    def start_device_login(request: Request) -> Dict[str, Any]:
        owner = _browser_owner(request)
        return chatgpt_codex.start_device_flow_sync(owner)

    @router.post("/device/complete")
    def complete_device_login(request: Request, body: DeviceCompleteRequest) -> Dict[str, Any]:
        owner = _browser_owner(request)
        if not body.flow_id.strip():
            raise HTTPException(400, "flow_id is required")
        result = chatgpt_codex.complete_device_flow_sync(owner, body.flow_id.strip())
        invalidate_model_endpoint_cache()
        return result

    @router.get("/models")
    def list_models(request: Request) -> Dict[str, Any]:
        owner = _browser_owner(request)
        return _refresh_models_for_owner(owner)

    @router.post("/refresh")
    def refresh(request: Request) -> Dict[str, Any]:
        owner = _browser_owner(request)
        return _refresh_models_for_owner(owner)

    @router.post("/disconnect")
    def disconnect(request: Request) -> Dict[str, Any]:
        owner = _browser_owner(request)
        result = chatgpt_codex.disconnect_owner(owner)
        cleared_settings = []
        cleared_user_preferences = 0
        endpoint_ids = result.get("endpoint_ids") or []
        task_cleanup = _clear_tasks_for_endpoints(owner, endpoint_ids)
        for endpoint_id in endpoint_ids:
            cleanup = clear_model_endpoint_references(endpoint_id, include_speech=True)
            cleared_settings.extend(cleanup.get("cleared_settings") or [])
            cleared_user_preferences += int(cleanup.get("cleared_user_preferences") or 0)
        deleted_endpoint_rows = _delete_endpoint_rows(endpoint_ids)
        invalidate_model_endpoint_cache()
        return {
            "disconnected": True,
            **result,
            "cleared_settings": cleared_settings,
            "cleared_user_preferences": cleared_user_preferences,
            "deleted_endpoint_rows": deleted_endpoint_rows,
            **task_cleanup,
        }

    return router
