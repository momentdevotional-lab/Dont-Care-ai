"""DON'T CARE FastAPI router: local auth, 10-profile models, 5 agent roles, NVIDIA orchestration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Header, HTTPException, Request
from pydantic import BaseModel, Field

from ..agent.roles import AgentRoleError, AgentRoleStore
from ..auth.local_auth import (
    LOCAL_IDENTIFIER_NOTICE,
    AccountLockedError,
    AuthError,
    LocalAccountStore,
)
from ..llm.model_profiles import (
    MAX_PROFILES_PER_USER,
    PROVIDER_LIMITS_NOTICE,
    ModelProfileError,
    ModelProfileStore,
)
from ..llm.nvidia_orchestrator import (
    NVIDIA_DEFAULT_BASE_URL,
    NVIDIA_MODEL_CATALOG,
    NvidiaConfig,
    NvidiaOrchestrationError,
    NvidiaOrchestrator,
)


class RegisterBody(BaseModel):
    email: str
    password: str
    display_name: str | None = None


class LoginBody(BaseModel):
    email: str
    password: str


class ChangePasswordBody(BaseModel):
    current_password: str
    new_password: str


class DeleteAccountBody(BaseModel):
    password: str


class ModelProfileCreateBody(BaseModel):
    name: str
    provider: str
    model_id: str
    api_base: str = ""
    api_key: str = ""
    is_default: bool = False
    supports_tools: bool = True
    supports_reasoning: bool = False
    temperature: float | None = None
    max_tokens: int | None = None


class ModelProfileUpdateBody(BaseModel):
    name: str | None = None
    provider: str | None = None
    model_id: str | None = None
    api_base: str | None = None
    api_key: str | None = None
    clear_api_key: bool = False
    is_default: bool | None = None
    supports_tools: bool | None = None
    supports_reasoning: bool | None = None
    temperature: float | None = None
    max_tokens: int | None = None


class AgentRoleUpdateBody(BaseModel):
    model_profile_id: str | None = None
    system_instructions: str | None = None
    enabled: bool | None = None
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)


class NvidiaKeyBody(BaseModel):
    api_key: str
    base_url: str = NVIDIA_DEFAULT_BASE_URL


class NvidiaRouteBody(BaseModel):
    model_ids: list[str]


class NvidiaOrchestrateBody(BaseModel):
    role: str = "chat_control"
    messages: list[dict[str, Any]]
    temperature: float = 0.2
    max_tokens: int = 1024


def _load_nvidia_store(user_dir: Path) -> NvidiaConfig:
    path = user_dir / "nvidia_config.json"
    if not path.exists():
        return NvidiaConfig()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return NvidiaConfig()
    cfg = NvidiaConfig(
        api_key=str(raw.get("api_key", "")),
        base_url=str(raw.get("base_url", NVIDIA_DEFAULT_BASE_URL)),
    )
    routes = raw.get("role_routes")
    if isinstance(routes, dict):
        for role, models in routes.items():
            if isinstance(models, list) and models:
                cfg.role_routes[str(role)] = [str(m) for m in models]
    return cfg


def _save_nvidia_store(user_dir: Path, cfg: NvidiaConfig) -> None:
    path = user_dir / "nvidia_config.json"
    payload = {
        "api_key": cfg.api_key,
        "base_url": cfg.base_url,
        "role_routes": cfg.role_routes,
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def create_dontcare_router(data_dir: Path) -> APIRouter:
    """Create the DON'T CARE independent API router bound to ``data_dir``."""
    router = APIRouter(prefix="/api")
    auth_store = LocalAccountStore(Path(data_dir) / "dontcare_local")

    def _extract_token(authorization: str | None, request: Request) -> str | None:
        if authorization and authorization.lower().startswith("bearer "):
            return authorization[7:].strip()
        cookie = request.cookies.get("dc_session")
        if cookie:
            return cookie.strip()
        return None

    def _require_user(authorization: str | None, request: Request):  # noqa: ANN202
        token = _extract_token(authorization, request)
        user = auth_store.resolve_session(token)
        if user is None:
            raise HTTPException(status_code=401, detail="Local authentication required.")
        return user

    # ── Independent Local Account System ────────────────────────────────────
    @router.get("/local-auth/status")
    async def local_auth_status() -> dict[str, Any]:
        return {
            "app_name": "DON'T CARE",
            "local_only": True,
            "sync_enabled": False,
            "email_verification": False,
            "has_accounts": auth_store.has_accounts(),
            "notice": LOCAL_IDENTIFIER_NOTICE,
            "allowances_enabled": False,
            "subscriptions_enabled": False,
            "max_model_profiles": MAX_PROFILES_PER_USER,
        }

    @router.post("/local-auth/register")
    async def local_register(body: RegisterBody) -> dict[str, Any]:
        try:
            session = auth_store.register(body.email, body.password, body.display_name)
        except AuthError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "token": session.token,
            "expires_at": session.expires_at,
            "user": session.user.to_public_dict(),
        }

    @router.post("/local-auth/login")
    async def local_login(body: LoginBody) -> dict[str, Any]:
        try:
            session = auth_store.login(body.email, body.password)
        except AccountLockedError as exc:
            raise HTTPException(
                status_code=429,
                detail=str(exc),
                headers={"Retry-After": str(int(exc.retry_after_seconds) + 1)},
            ) from exc
        except AuthError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc
        return {
            "token": session.token,
            "expires_at": session.expires_at,
            "user": session.user.to_public_dict(),
        }

    @router.post("/local-auth/logout")
    async def local_logout(
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        token = _extract_token(authorization, request)
        auth_store.logout(token)
        return {"ok": True}

    @router.get("/local-auth/me")
    async def local_me(
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        user = _require_user(authorization, request)
        return user.to_public_dict()

    @router.post("/local-auth/change-password")
    async def local_change_password(
        body: ChangePasswordBody,
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        user = _require_user(authorization, request)
        try:
            auth_store.change_password(user.user_id, body.current_password, body.new_password)
        except AuthError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True}

    @router.delete("/local-auth/account")
    async def local_delete_account(
        body: DeleteAccountBody,
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        user = _require_user(authorization, request)
        try:
            auth_store.delete_account(user.user_id, body.password)
        except AuthError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True, "deleted": True}

    # ── Model Profiles (Up to 10 per user) ──────────────────────────────────
    @router.get("/models/profiles")
    async def list_model_profiles(
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        user = _require_user(authorization, request)
        return ModelProfileStore(user.data_dir / "models").list_public()

    @router.post("/models/profiles")
    async def create_model_profile(
        body: ModelProfileCreateBody,
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        user = _require_user(authorization, request)
        store = ModelProfileStore(user.data_dir / "models")
        try:
            profile = store.add_profile(**body.model_dump())
        except ModelProfileError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"profile": profile.to_public_dict(), "notice": PROVIDER_LIMITS_NOTICE}

    @router.put("/models/profiles/{profile_id}")
    async def update_model_profile(
        profile_id: str,
        body: ModelProfileUpdateBody,
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        user = _require_user(authorization, request)
        store = ModelProfileStore(user.data_dir / "models")
        updates = {k: v for k, v in body.model_dump().items() if v is not None}
        try:
            profile = store.update_profile(profile_id, updates)
        except ModelProfileError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"profile": profile.to_public_dict()}

    @router.post("/models/profiles/{profile_id}/default")
    async def set_default_model_profile(
        profile_id: str,
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        user = _require_user(authorization, request)
        store = ModelProfileStore(user.data_dir / "models")
        try:
            profile = store.set_default(profile_id)
        except ModelProfileError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"profile": profile.to_public_dict()}

    @router.delete("/models/profiles/{profile_id}")
    async def delete_model_profile(
        profile_id: str,
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        user = _require_user(authorization, request)
        store = ModelProfileStore(user.data_dir / "models")
        if not store.remove_profile(profile_id):
            raise HTTPException(status_code=404, detail="Model profile not found.")
        return {"ok": True}

    # ── Five Specialized Agent Roles ────────────────────────────────────────
    @router.get("/agents/roles")
    async def list_agent_roles(
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        user = _require_user(authorization, request)
        roles = AgentRoleStore(user.data_dir / "agents").list_roles()
        return {"roles": [r.to_dict() for r in roles], "count": len(roles)}

    @router.put("/agents/roles/{role_id}")
    async def update_agent_role(
        role_id: str,
        body: AgentRoleUpdateBody,
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        user = _require_user(authorization, request)
        if body.model_profile_id:
            mp = ModelProfileStore(user.data_dir / "models").get_profile(body.model_profile_id)
            if mp is None:
                raise HTTPException(
                    status_code=400, detail=f"Model profile '{body.model_profile_id}' not found."
                )
        store = AgentRoleStore(user.data_dir / "agents")
        try:
            updated = store.update_role(role_id, body.model_dump(exclude_unset=True))
        except AgentRoleError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"role": updated.to_dict()}

    @router.post("/agents/roles/reset")
    async def reset_agent_roles(
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        user = _require_user(authorization, request)
        roles = AgentRoleStore(user.data_dir / "agents").reset_defaults()
        return {"roles": [r.to_dict() for r in roles]}

    # ── NVIDIA API Orchestration ────────────────────────────────────────────
    @router.get("/nvidia/catalog")
    async def nvidia_catalog() -> dict[str, Any]:
        return {"base_url": NVIDIA_DEFAULT_BASE_URL, "models": NVIDIA_MODEL_CATALOG}

    @router.get("/nvidia/status")
    async def nvidia_status(
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        user = _require_user(authorization, request)
        cfg = _load_nvidia_store(user.data_dir / "models")
        return NvidiaOrchestrator(cfg).status_summary()

    @router.put("/nvidia/config")
    async def nvidia_configure(
        body: NvidiaKeyBody,
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        user = _require_user(authorization, request)
        models_dir = user.data_dir / "models"
        cfg = _load_nvidia_store(models_dir)
        if body.api_key.strip():
            cfg.api_key = body.api_key.strip()
        if body.base_url.strip():
            cfg.base_url = body.base_url.strip()
        _save_nvidia_store(models_dir, cfg)
        return NvidiaOrchestrator(cfg).status_summary()

    @router.put("/nvidia/routes/{role_id}")
    async def nvidia_update_route(
        role_id: str,
        body: NvidiaRouteBody,
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        user = _require_user(authorization, request)
        models_dir = user.data_dir / "models"
        cfg = _load_nvidia_store(models_dir)
        orch = NvidiaOrchestrator(cfg)
        try:
            route = orch.set_route(role_id, body.model_ids)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        _save_nvidia_store(models_dir, cfg)
        return {"role_id": role_id, "route": route}

    @router.post("/nvidia/orchestrate")
    async def nvidia_orchestrate(
        body: NvidiaOrchestrateBody,
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        user = _require_user(authorization, request)
        cfg = _load_nvidia_store(user.data_dir / "models")
        orch = NvidiaOrchestrator(cfg)
        try:
            result = orch.chat_completion(
                role=body.role,
                messages=body.messages,
                temperature=body.temperature,
                max_tokens=body.max_tokens,
            )
        except NvidiaOrchestrationError as exc:
            raise HTTPException(
                status_code=502,
                detail={"error": str(exc), "attempts": exc.attempts},
            ) from exc
        return {
            "model_used": result.model_used,
            "role": result.role,
            "content": result.content,
            "latency_ms": result.latency_ms,
            "attempts": result.attempts,
        }

    return router
