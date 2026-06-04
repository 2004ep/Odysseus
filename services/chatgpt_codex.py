"""ChatGPT/Codex provider integration.

This module keeps ChatGPT OAuth credentials separate from ordinary
OpenAI-compatible API-key endpoints. Model endpoints that use this provider are
resolved to an internal ``odysseus://`` URL and are dispatched here by
``src.llm_core``.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, AsyncGenerator, Dict, List, Optional

import httpx
from fastapi import HTTPException

from core.database import ChatgptCodexCredential, ModelEndpoint, SessionLocal

logger = logging.getLogger(__name__)

PROVIDER_TYPE = "chatgpt_codex"
INTERNAL_URL_PREFIX = "odysseus://chatgpt-codex/"
LOCAL_CREDENTIAL_OWNER = "__local__"

DEFAULT_CHATGPT_BACKEND_BASE_URL = "https://chatgpt.com/backend-api"
DEFAULT_CHATGPT_CODEX_BASE_URL = DEFAULT_CHATGPT_BACKEND_BASE_URL + "/codex"
DEFAULT_AUTH_ISSUER = "https://auth.openai.com"
CLIENT_ID = "app_EMoamEEZ73f0CkXaXp7hrann"
CODEX_CLIENT_VERSION = os.getenv("CHATGPT_CODEX_CLIENT_VERSION", "0.0.0")
DEVICE_LOGIN_EXPIRES_SECONDS = 15 * 60
TOKEN_REFRESH_WINDOW = timedelta(minutes=5)

_DEVICE_FLOWS: Dict[str, Dict[str, Any]] = {}


@dataclass(frozen=True)
class RuntimeAuth:
    endpoint_id: str
    credential_id: str
    access_token: str
    account_id: str
    fedramp: bool
    codex_base_url: str


def credential_owner(owner: str | None) -> str:
    return (owner or "").strip() or LOCAL_CREDENTIAL_OWNER


def endpoint_owner(owner: str | None) -> Optional[str]:
    owner = (owner or "").strip()
    return owner or None


def internal_url_for_endpoint(endpoint_id: str) -> str:
    return INTERNAL_URL_PREFIX + (endpoint_id or "").strip()


def is_internal_url(url: str | None) -> bool:
    return (url or "").strip().startswith(INTERNAL_URL_PREFIX)


def endpoint_visible_to_owner(endpoint, owner: str | None = "") -> bool:
    """Whether a ChatGPT/Codex endpoint may be exposed to this caller.

    Ordinary API-key endpoints keep the app's existing shared/null-owner
    behavior. ChatGPT/Codex endpoints carry per-user OAuth credentials, so a
    null-owner row is only valid in ownerless single-user mode and must not be
    treated as shared in signed-in multi-user flows.
    """
    if getattr(endpoint, "provider_type", "openai_compat") != PROVIDER_TYPE:
        return True
    ep_owner = (getattr(endpoint, "owner", None) or "").strip()
    owner_key = (owner or "").strip()
    if owner_key:
        return ep_owner == owner_key
    return ep_owner == ""


def endpoint_id_from_internal_url(url: str | None) -> str:
    value = (url or "").strip()
    if not value.startswith(INTERNAL_URL_PREFIX):
        return ""
    return value[len(INTERNAL_URL_PREFIX):].strip().strip("/")


def codex_base_url(config: Optional[Dict[str, Any]] = None) -> str:
    if isinstance(config, dict):
        configured = (config.get("codex_base_url") or config.get("backend_base_url") or "").strip()
        if configured:
            return configured.rstrip("/")
    return os.getenv("CHATGPT_CODEX_BASE_URL", DEFAULT_CHATGPT_CODEX_BASE_URL).rstrip("/")


def auth_issuer() -> str:
    return os.getenv("CHATGPT_CODEX_AUTH_ISSUER", DEFAULT_AUTH_ISSUER).rstrip("/")


def _json_loads(raw: str | None, default):
    if not raw:
        return default
    try:
        value = json.loads(raw)
    except Exception:
        return default
    return value if value is not None else default


def _jwt_payload(jwt: str | None) -> Dict[str, Any]:
    if not jwt:
        return {}
    parts = jwt.split(".")
    if len(parts) < 2 or not parts[1]:
        return {}
    payload = parts[1]
    padding = "=" * (-len(payload) % 4)
    try:
        decoded = base64.urlsafe_b64decode((payload + padding).encode("ascii"))
        value = json.loads(decoded.decode("utf-8"))
    except Exception:
        return {}
    return value if isinstance(value, dict) else {}


def _jwt_expiration(jwt: str | None) -> Optional[datetime]:
    exp = _jwt_payload(jwt).get("exp")
    try:
        return datetime.utcfromtimestamp(int(exp)) if exp else None
    except Exception:
        return None


def _parse_chatgpt_claims(id_token: str | None, access_token: str | None = None) -> Dict[str, Any]:
    claims = _jwt_payload(id_token) or _jwt_payload(access_token)
    profile = claims.get("https://api.openai.com/profile") or {}
    auth = claims.get("https://api.openai.com/auth") or {}
    if not isinstance(profile, dict):
        profile = {}
    if not isinstance(auth, dict):
        auth = {}
    plan = auth.get("chatgpt_plan_type")
    if isinstance(plan, dict):
        plan = plan.get("known") or plan.get("unknown") or plan.get("value")
    return {
        "email": claims.get("email") or profile.get("email"),
        "account_id": auth.get("chatgpt_account_id"),
        "chatgpt_user_id": auth.get("chatgpt_user_id") or auth.get("user_id"),
        "plan_type": str(plan) if plan else None,
        "fedramp": bool(auth.get("chatgpt_account_is_fedramp")),
    }


def _credential_meta(cred: ChatgptCodexCredential) -> Dict[str, Any]:
    raw = getattr(cred, "scopes", None)
    value = _json_loads(raw, {})
    if isinstance(value, dict):
        return value
    if isinstance(value, list):
        return {"scopes": value}
    return {}


def auth_headers_from_runtime(auth: RuntimeAuth) -> Dict[str, str]:
    headers = {
        "Authorization": f"Bearer {auth.access_token}",
        "Content-Type": "application/json",
        "version": CODEX_CLIENT_VERSION,
    }
    if auth.account_id:
        headers["ChatGPT-Account-ID"] = auth.account_id
    if auth.fedramp:
        headers["X-OpenAI-Fedramp"] = "true"
    return headers


def _parse_model_ids(data: Dict[str, Any]) -> List[str]:
    models: List[str] = []
    raw_models = data.get("models")
    if isinstance(raw_models, list):
        for item in raw_models:
            if isinstance(item, dict):
                mid = item.get("slug") or item.get("id") or item.get("name") or item.get("model")
            else:
                mid = item
            if mid:
                models.append(str(mid))
    raw_data = data.get("data")
    if isinstance(raw_data, list):
        for item in raw_data:
            if isinstance(item, dict):
                mid = item.get("id") or item.get("slug") or item.get("name") or item.get("model")
            else:
                mid = item
            if mid:
                models.append(str(mid))
    seen = set()
    out = []
    for mid in models:
        if mid not in seen:
            seen.add(mid)
            out.append(mid)
    return out


def _needs_refresh(cred: ChatgptCodexCredential) -> bool:
    expires_at = getattr(cred, "expires_at", None)
    if not expires_at:
        # If the access token is a JWT, recover its expiry before refreshing.
        exp = _jwt_expiration(getattr(cred, "access_token", None))
        if exp:
            cred.expires_at = exp
            expires_at = exp
    if not expires_at:
        return False
    return datetime.utcnow() + TOKEN_REFRESH_WINDOW >= expires_at


def _refresh_failure_code(body: str) -> str:
    try:
        data = json.loads(body or "{}")
    except Exception:
        return ""
    err = data.get("error")
    if isinstance(err, dict):
        return str(err.get("code") or "")
    if isinstance(err, str):
        return err
    return str(data.get("code") or "")


def refresh_credential_sync(db, cred: ChatgptCodexCredential, *, force: bool = False) -> bool:
    if not force and not _needs_refresh(cred):
        return False
    if not cred.refresh_token:
        cred.last_error = "Missing refresh token"
        cred.is_active = False
        db.commit()
        raise HTTPException(401, "ChatGPT credential is missing a refresh token")

    payload = {
        "client_id": CLIENT_ID,
        "grant_type": "refresh_token",
        "refresh_token": cred.refresh_token,
    }
    try:
        response = httpx.post(
            os.getenv("CHATGPT_CODEX_REFRESH_TOKEN_URL", auth_issuer() + "/oauth/token"),
            json=payload,
            headers={"Content-Type": "application/json"},
            timeout=20,
        )
    except httpx.RequestError as exc:
        cred.last_error = f"Token refresh failed: {exc}"
        db.commit()
        raise HTTPException(502, "Could not refresh ChatGPT credential")

    if not response.is_success:
        body = response.text
        code = _refresh_failure_code(body).lower()
        cred.last_error = body[:500]
        if code in {"refresh_token_expired", "refresh_token_reused", "refresh_token_invalidated"}:
            cred.is_active = False
        db.commit()
        raise HTTPException(401, "ChatGPT credential could not be refreshed")

    data = response.json()
    if data.get("access_token"):
        cred.access_token = data["access_token"]
        cred.expires_at = _jwt_expiration(data["access_token"]) or cred.expires_at
    if data.get("refresh_token"):
        cred.refresh_token = data["refresh_token"]
    if data.get("id_token"):
        cred.id_token = data["id_token"]
        claims = _parse_chatgpt_claims(data["id_token"], cred.access_token)
        cred.email = claims.get("email") or cred.email
        cred.account_id = claims.get("account_id") or cred.account_id
        cred.chatgpt_user_id = claims.get("chatgpt_user_id") or cred.chatgpt_user_id
        cred.plan_type = claims.get("plan_type") or cred.plan_type
        meta = _credential_meta(cred)
        meta["fedramp"] = bool(claims.get("fedramp"))
        cred.scopes = json.dumps(meta)
    cred.last_refresh_at = datetime.utcnow()
    cred.last_error = None
    db.commit()
    return True


def save_tokens_for_owner(
    db,
    *,
    owner: str | None,
    access_token: str,
    refresh_token: str,
    id_token: str | None = None,
    scopes: Optional[List[str]] = None,
) -> ChatgptCodexCredential:
    owner_key = credential_owner(owner)
    claims = _parse_chatgpt_claims(id_token, access_token)
    expires_at = _jwt_expiration(access_token)
    active = (
        db.query(ChatgptCodexCredential)
        .filter(
            ChatgptCodexCredential.owner == owner_key,
            ChatgptCodexCredential.is_active == True,
        )
        .first()
    )
    if not active:
        active = ChatgptCodexCredential(id=str(uuid.uuid4())[:12], owner=owner_key)
        db.add(active)

    active.email = claims.get("email")
    active.account_id = claims.get("account_id")
    active.chatgpt_user_id = claims.get("chatgpt_user_id")
    active.plan_type = claims.get("plan_type")
    active.access_token = access_token
    active.refresh_token = refresh_token
    active.id_token = id_token
    active.expires_at = expires_at
    active.scopes = json.dumps({"scopes": scopes or [], "fedramp": bool(claims.get("fedramp"))})
    active.last_error = None
    active.is_active = True
    active.updated_at = datetime.utcnow()

    (
        db.query(ChatgptCodexCredential)
        .filter(ChatgptCodexCredential.owner == owner_key)
        .filter(ChatgptCodexCredential.id != active.id)
        .update({"is_active": False, "updated_at": datetime.utcnow()})
    )
    db.commit()
    db.refresh(active)
    return active


def owner_status(owner: str | None) -> Dict[str, Any]:
    owner_key = credential_owner(owner)
    db = SessionLocal()
    try:
        cred = (
            db.query(ChatgptCodexCredential)
            .filter(
                ChatgptCodexCredential.owner == owner_key,
                ChatgptCodexCredential.is_active == True,
            )
            .first()
        )
        endpoint = None
        if cred:
            endpoint = (
                db.query(ModelEndpoint)
                .filter(
                    ModelEndpoint.provider_type == PROVIDER_TYPE,
                    ModelEndpoint.credential_id == cred.id,
                )
                .first()
            )
        endpoint_enabled = bool(endpoint and getattr(endpoint, "is_enabled", False))
        return {
            "connected": bool(cred and endpoint_enabled),
            "credential_connected": bool(cred),
            "credential_id": getattr(cred, "id", None),
            "endpoint_id": getattr(endpoint, "id", None),
            "endpoint_enabled": endpoint_enabled,
            "email": getattr(cred, "email", None),
            "account_id": getattr(cred, "account_id", None),
            "plan_type": getattr(cred, "plan_type", None),
            "last_refresh_at": getattr(cred, "last_refresh_at", None).isoformat() if getattr(cred, "last_refresh_at", None) else None,
            "last_error": getattr(cred, "last_error", None),
            "models": _json_loads(getattr(endpoint, "cached_models", None), []) if endpoint_enabled else [],
        }
    finally:
        db.close()


def create_or_update_endpoint_for_credential(
    db,
    *,
    owner: str | None,
    cred: ChatgptCodexCredential,
    models: Optional[List[str]] = None,
) -> ModelEndpoint:
    ep = (
        db.query(ModelEndpoint)
        .filter(
            ModelEndpoint.provider_type == PROVIDER_TYPE,
            ModelEndpoint.credential_id == cred.id,
        )
        .first()
    )
    if not ep:
        ep_id = str(uuid.uuid4())[:8]
        ep = ModelEndpoint(
            id=ep_id,
            name="ChatGPT Codex",
            base_url=internal_url_for_endpoint(ep_id),
            api_key=None,
            is_enabled=True,
            model_type="llm",
            supports_tools=False,
            owner=endpoint_owner(owner),
            provider_type=PROVIDER_TYPE,
            credential_id=cred.id,
            provider_config=json.dumps({"codex_base_url": DEFAULT_CHATGPT_CODEX_BASE_URL}),
        )
        db.add(ep)
    ep.name = "ChatGPT Codex"
    ep.base_url = internal_url_for_endpoint(ep.id)
    ep.api_key = None
    ep.is_enabled = True
    ep.model_type = "llm"
    ep.supports_tools = False
    ep.owner = endpoint_owner(owner)
    ep.provider_type = PROVIDER_TYPE
    ep.credential_id = cred.id
    ep.provider_config = json.dumps({"codex_base_url": codex_base_url(_json_loads(ep.provider_config, {}))})
    if models:
        ep.cached_models = json.dumps(models)
    elif models is not None:
        ep.cached_models = None
    ep.hidden_models = None
    ep.updated_at = datetime.utcnow()
    db.commit()
    db.refresh(ep)
    return ep


def disconnect_owner(owner: str | None) -> Dict[str, int]:
    owner_key = credential_owner(owner)
    ep_owner = endpoint_owner(owner)
    db = SessionLocal()
    try:
        creds = (
            db.query(ChatgptCodexCredential)
            .filter(ChatgptCodexCredential.owner == owner_key)
            .all()
        )
        cred_ids = [c.id for c in creds]
        for cred in creds:
            cred.is_active = False
            cred.updated_at = datetime.utcnow()
        q = db.query(ModelEndpoint).filter(ModelEndpoint.provider_type == PROVIDER_TYPE)
        if cred_ids:
            q = q.filter(ModelEndpoint.credential_id.in_(cred_ids))
        else:
            q = q.filter(ModelEndpoint.owner == ep_owner)
        endpoints = q.all()
        endpoint_ids = [ep.id for ep in endpoints]
        for ep in endpoints:
            ep.is_enabled = False
            ep.cached_models = None
            ep.hidden_models = None
            ep.updated_at = datetime.utcnow()
        db.commit()
        return {"credentials": len(creds), "endpoints": len(endpoints), "endpoint_ids": endpoint_ids}
    finally:
        db.close()


def _runtime_auth_for_endpoint_sync(endpoint_id: str) -> RuntimeAuth:
    db = SessionLocal()
    try:
        ep = (
            db.query(ModelEndpoint)
            .filter(ModelEndpoint.id == endpoint_id, ModelEndpoint.provider_type == PROVIDER_TYPE)
            .first()
        )
        if not ep or not ep.is_enabled:
            raise HTTPException(404, "ChatGPT Codex endpoint is not enabled")
        cred = (
            db.query(ChatgptCodexCredential)
            .filter(
                ChatgptCodexCredential.id == ep.credential_id,
                ChatgptCodexCredential.is_active == True,
            )
            .first()
        )
        if not cred:
            raise HTTPException(401, "ChatGPT Codex credential is not connected")
        if getattr(cred, "owner", "") != credential_owner(getattr(ep, "owner", None)):
            raise HTTPException(403, "ChatGPT Codex credential does not belong to this endpoint")
        refresh_credential_sync(db, cred)
        config = _json_loads(ep.provider_config, {})
        meta = _credential_meta(cred)
        return RuntimeAuth(
            endpoint_id=ep.id,
            credential_id=cred.id,
            access_token=cred.access_token,
            account_id=cred.account_id or "",
            fedramp=bool(meta.get("fedramp")),
            codex_base_url=codex_base_url(config),
        )
    finally:
        db.close()


def runtime_auth_for_internal_url(url: str) -> RuntimeAuth:
    endpoint_id = endpoint_id_from_internal_url(url)
    if not endpoint_id:
        raise HTTPException(400, "Invalid ChatGPT Codex endpoint URL")
    return _runtime_auth_for_endpoint_sync(endpoint_id)


def list_model_ids_for_internal_url(url: str, timeout: int = 30, *, strict: bool = False) -> List[str]:
    auth = runtime_auth_for_internal_url(url)
    return list_model_ids_with_auth(auth, timeout=timeout, strict=strict)


def list_model_ids_with_auth(auth: RuntimeAuth, timeout: int = 30, *, strict: bool = False) -> List[str]:
    try:
        response = httpx.get(
            auth.codex_base_url.rstrip("/") + "/models",
            headers=auth_headers_from_runtime(auth),
            params={"client_version": CODEX_CLIENT_VERSION},
            timeout=timeout,
        )
        response.raise_for_status()
        models = _parse_model_ids(response.json())
        if models:
            return models
        if strict:
            raise HTTPException(502, "ChatGPT Codex did not return any usable models")
        return []
    except HTTPException:
        raise
    except httpx.HTTPStatusError as exc:
        logger.warning("ChatGPT Codex model discovery failed: %s", exc)
        if strict:
            raise HTTPException(exc.response.status_code, "Could not discover ChatGPT Codex models")
        return []
    except Exception as exc:
        logger.warning("ChatGPT Codex model discovery failed: %s", exc)
        if strict:
            raise HTTPException(502, "Could not discover ChatGPT Codex models")
        return []


def _content_to_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif isinstance(item.get("content"), str):
                    parts.append(item["content"])
                elif item.get("type") == "image_url":
                    image = item.get("image_url") or {}
                    url = image.get("url") if isinstance(image, dict) else image
                    if url:
                        parts.append(f"[Image: {url}]")
        return "\n".join(p for p in parts if p)
    return str(content)


def build_responses_payload(
    model: str,
    messages: List[Dict[str, Any]],
    *,
    stream: bool = True,
) -> Dict[str, Any]:
    instructions: List[str] = []
    input_items: List[Dict[str, Any]] = []
    for message in messages or []:
        role = (message.get("role") or "user").strip().lower()
        text = _content_to_text(message.get("content"))
        if not text and role not in {"assistant", "user"}:
            continue
        if role == "system":
            if text:
                instructions.append(text)
            continue
        if role == "tool":
            tool_id = message.get("tool_call_id") or "tool"
            input_items.append(
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": f"Tool result ({tool_id}):\n{text}"}],
                }
            )
            continue
        if role == "assistant":
            input_items.append(
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": text}],
                }
            )
            continue
        input_items.append(
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": text}],
            }
        )
    return {
        "model": model,
        "instructions": "\n\n".join(instructions),
        "input": input_items,
        "tools": [],
        "tool_choice": "auto",
        "parallel_tool_calls": False,
        "reasoning": None,
        "store": False,
        "stream": stream,
        "include": [],
        "client_metadata": {"odysseus_provider": PROVIDER_TYPE},
    }


def _extract_output_text_from_item(item: Dict[str, Any]) -> str:
    if not isinstance(item, dict) or item.get("type") != "message":
        return ""
    parts: List[str] = []
    for content in item.get("content") or []:
        if isinstance(content, dict) and content.get("type") == "output_text":
            text = content.get("text")
            if text:
                parts.append(str(text))
    return "".join(parts)


def _usage_from_completed(response: Dict[str, Any]) -> Optional[Dict[str, int]]:
    usage = response.get("usage") if isinstance(response, dict) else None
    if not isinstance(usage, dict):
        return None
    return {
        "input_tokens": int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0),
        "output_tokens": int(usage.get("output_tokens") or usage.get("completion_tokens") or 0),
    }


def _error_message_from_response_failed(event: Dict[str, Any]) -> str:
    response = event.get("response") if isinstance(event, dict) else None
    error = response.get("error") if isinstance(response, dict) else None
    if isinstance(error, dict):
        return str(error.get("message") or error.get("code") or "ChatGPT Codex request failed")
    if isinstance(error, str):
        return error
    return "ChatGPT Codex request failed"


async def stream_chatgpt_codex_llm(
    url: str,
    model: str,
    messages: List[Dict[str, Any]],
    *,
    timeout: int = 300,
    **_: Any,
) -> AsyncGenerator[str, None]:
    try:
        auth = await _to_thread(runtime_auth_for_internal_url, url)
    except HTTPException as exc:
        yield f'event: error\ndata: {json.dumps({"error": exc.detail, "status": exc.status_code})}\n\n'
        return
    except Exception as exc:
        yield f'event: error\ndata: {json.dumps({"error": str(exc), "status": 502})}\n\n'
        return

    payload = build_responses_payload(model, messages, stream=True)
    target_url = auth.codex_base_url.rstrip("/") + "/responses"
    request_timeout = httpx.Timeout(connect=5.0, read=float(timeout), write=30.0, pool=5.0)
    event_type = ""
    saw_output_delta = False
    saw_done = False
    try:
        async with httpx.AsyncClient() as client:
            async with client.stream(
                "POST",
                target_url,
                headers=auth_headers_from_runtime(auth),
                json=payload,
                timeout=request_timeout,
            ) as response:
                if response.status_code != 200:
                    raw = (await response.aread()).decode(errors="replace")
                    yield f'event: error\ndata: {json.dumps({"status": response.status_code, "text": raw[:500]})}\n\n'
                    return
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    if line.startswith("event:"):
                        event_type = line.split(":", 1)[1].strip()
                        continue
                    if not line.startswith("data:"):
                        continue
                    data = line.split(":", 1)[1].strip()
                    if not data:
                        continue
                    if data == "[DONE]":
                        saw_done = True
                        yield "data: [DONE]\n\n"
                        return
                    try:
                        event = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    kind = event.get("type") or event_type
                    if kind == "response.output_text.delta":
                        delta = event.get("delta") or ""
                        if delta:
                            saw_output_delta = True
                            yield f"data: {json.dumps({'delta': delta})}\n\n"
                    elif kind in {"response.reasoning_summary_text.delta", "response.reasoning_text.delta"}:
                        delta = event.get("delta") or ""
                        if delta:
                            yield f"data: {json.dumps({'delta': delta, 'thinking': True})}\n\n"
                    elif kind == "response.output_item.done":
                        text = _extract_output_text_from_item(event.get("item") or {})
                        if text and not saw_output_delta:
                            yield f"data: {json.dumps({'delta': text})}\n\n"
                    elif kind == "response.completed":
                        usage = _usage_from_completed(event.get("response") or {})
                        if usage:
                            yield f"data: {json.dumps({'type': 'usage', 'data': usage})}\n\n"
                        saw_done = True
                        yield "data: [DONE]\n\n"
                        return
                    elif kind in {"response.failed", "response.incomplete"}:
                        yield f'event: error\ndata: {json.dumps({"error": _error_message_from_response_failed(event), "status": 502})}\n\n'
                        return
        if not saw_done:
            yield f'event: error\ndata: {json.dumps({"error": "ChatGPT Codex stream ended before completion", "status": 502})}\n\n'
    except httpx.ReadTimeout:
        yield f'event: error\ndata: {json.dumps({"error": "Read timeout", "status": 504})}\n\n'
    except httpx.RequestError as exc:
        yield f'event: error\ndata: {json.dumps({"error": str(exc), "status": 502})}\n\n'
    except Exception as exc:
        logger.error("ChatGPT Codex stream error: %s", exc)
        yield f'event: error\ndata: {json.dumps({"error": str(exc), "status": 502})}\n\n'


async def chatgpt_codex_llm_call(
    url: str,
    model: str,
    messages: List[Dict[str, Any]],
    *,
    timeout: int = 300,
    **kwargs: Any,
) -> str:
    chunks: List[str] = []
    async for chunk in stream_chatgpt_codex_llm(url, model, messages, timeout=timeout, **kwargs):
        if chunk.startswith("event: error"):
            try:
                payload = json.loads(chunk.split("data:", 1)[1].strip())
                raise HTTPException(payload.get("status") or 502, payload.get("error") or payload.get("text") or "ChatGPT Codex request failed")
            except HTTPException:
                raise
            except Exception:
                raise HTTPException(502, "ChatGPT Codex request failed")
        if chunk.strip() == "data: [DONE]":
            break
        if chunk.startswith("data:"):
            try:
                payload = json.loads(chunk.split("data:", 1)[1].strip())
            except Exception:
                continue
            if payload.get("delta"):
                if payload.get("thinking"):
                    continue
                chunks.append(str(payload["delta"]))
    return "".join(chunks)


def chatgpt_codex_llm_call_sync(
    url: str,
    model: str,
    messages: List[Dict[str, Any]],
    *,
    timeout: int = 300,
    **_: Any,
) -> str:
    auth = runtime_auth_for_internal_url(url)
    payload = build_responses_payload(model, messages, stream=True)
    target_url = auth.codex_base_url.rstrip("/") + "/responses"
    request_timeout = httpx.Timeout(connect=5.0, read=float(timeout), write=30.0, pool=5.0)
    chunks: List[str] = []
    event_type = ""
    saw_output_delta = False
    saw_done = False
    try:
        with httpx.Client() as client:
            with client.stream(
                "POST",
                target_url,
                headers=auth_headers_from_runtime(auth),
                json=payload,
                timeout=request_timeout,
            ) as response:
                if response.status_code != 200:
                    raw = response.read().decode(errors="replace")
                    raise HTTPException(response.status_code, raw[:500])
                for line in response.iter_lines():
                    if not line:
                        continue
                    if line.startswith("event:"):
                        event_type = line.split(":", 1)[1].strip()
                        continue
                    if not line.startswith("data:"):
                        continue
                    data = line.split(":", 1)[1].strip()
                    if not data or data == "[DONE]":
                        if data == "[DONE]":
                            saw_done = True
                            break
                        continue
                    try:
                        event = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    kind = event.get("type") or event_type
                    if kind == "response.output_text.delta":
                        if event.get("delta"):
                            saw_output_delta = True
                            chunks.append(str(event["delta"]))
                    elif kind in {"response.reasoning_summary_text.delta", "response.reasoning_text.delta"}:
                        continue
                    elif kind == "response.output_item.done":
                        text = _extract_output_text_from_item(event.get("item") or {})
                        if text and not saw_output_delta:
                            chunks.append(text)
                    elif kind in {"response.failed", "response.incomplete"}:
                        raise HTTPException(502, _error_message_from_response_failed(event))
                    elif kind == "response.completed":
                        saw_done = True
                        break
    except HTTPException:
        raise
    except httpx.RequestError as exc:
        raise HTTPException(502, f"ChatGPT Codex request failed: {exc}")
    if not saw_done:
        raise HTTPException(502, "ChatGPT Codex stream ended before completion")
    return "".join(chunks)


async def _to_thread(func, *args, **kwargs):
    import asyncio

    return await asyncio.to_thread(func, *args, **kwargs)


def start_device_flow_sync(owner: str | None) -> Dict[str, Any]:
    issuer = auth_issuer()
    response = httpx.post(
        issuer + "/api/accounts/deviceauth/usercode",
        json={"client_id": CLIENT_ID},
        headers={"Content-Type": "application/json"},
        timeout=20,
    )
    if not response.is_success:
        raise HTTPException(response.status_code, "Could not start ChatGPT device login")
    data = response.json()
    user_code = data.get("user_code") or data.get("usercode")
    device_auth_id = data.get("device_auth_id")
    if not user_code or not device_auth_id:
        raise HTTPException(502, "Unexpected ChatGPT device login response")
    try:
        interval = int(data.get("interval") or 5)
    except Exception:
        interval = 5
    flow_id = str(uuid.uuid4())
    _DEVICE_FLOWS[flow_id] = {
        "owner": credential_owner(owner),
        "device_auth_id": device_auth_id,
        "user_code": user_code,
        "interval": interval,
        "created_at": time.time(),
        "issuer": issuer,
    }
    return {
        "flow_id": flow_id,
        "verification_url": issuer + "/codex/device",
        "user_code": user_code,
        "interval": interval,
        "expires_in": DEVICE_LOGIN_EXPIRES_SECONDS,
    }


def complete_device_flow_sync(owner: str | None, flow_id: str) -> Dict[str, Any]:
    flow = _DEVICE_FLOWS.get(flow_id)
    if not flow or flow.get("owner") != credential_owner(owner):
        raise HTTPException(404, "ChatGPT device login flow not found")
    if time.time() - float(flow.get("created_at") or 0) > DEVICE_LOGIN_EXPIRES_SECONDS:
        _DEVICE_FLOWS.pop(flow_id, None)
        raise HTTPException(410, "ChatGPT device login flow expired")
    issuer = flow["issuer"]
    poll = httpx.post(
        issuer + "/api/accounts/deviceauth/token",
        json={"device_auth_id": flow["device_auth_id"], "user_code": flow["user_code"]},
        headers={"Content-Type": "application/json"},
        timeout=20,
    )
    if poll.status_code in {403, 404}:
        return {"authorized": False, "interval": flow["interval"]}
    if not poll.is_success:
        raise HTTPException(poll.status_code, "ChatGPT device login failed")
    code_data = poll.json()
    token = httpx.post(
        issuer + "/oauth/token",
        data={
            "grant_type": "authorization_code",
            "code": code_data.get("authorization_code"),
            "redirect_uri": issuer + "/deviceauth/callback",
            "client_id": CLIENT_ID,
            "code_verifier": code_data.get("code_verifier"),
        },
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        timeout=20,
    )
    if not token.is_success:
        raise HTTPException(token.status_code, "Could not exchange ChatGPT device code")
    token_data = token.json()
    access_token = token_data.get("access_token")
    refresh_token = token_data.get("refresh_token")
    if not access_token or not refresh_token:
        raise HTTPException(502, "ChatGPT token exchange did not return usable tokens")

    claims = _parse_chatgpt_claims(token_data.get("id_token"), access_token)
    runtime = RuntimeAuth(
        endpoint_id="",
        credential_id="",
        access_token=access_token,
        account_id=claims.get("account_id") or "",
        fedramp=bool(claims.get("fedramp")),
        codex_base_url=DEFAULT_CHATGPT_CODEX_BASE_URL,
    )
    models = list_model_ids_with_auth(runtime, timeout=20, strict=True)

    db = SessionLocal()
    try:
        cred = save_tokens_for_owner(
            db,
            owner=owner,
            access_token=access_token,
            refresh_token=refresh_token,
            id_token=token_data.get("id_token"),
        )
        ep = create_or_update_endpoint_for_credential(db, owner=owner, cred=cred, models=models)
        _DEVICE_FLOWS.pop(flow_id, None)
        return {
            "authorized": True,
            "connected": True,
            "credential_id": cred.id,
            "endpoint_id": ep.id,
            "email": cred.email,
            "account_id": cred.account_id,
            "plan_type": cred.plan_type,
            "models": models,
        }
    finally:
        db.close()
