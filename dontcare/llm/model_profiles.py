"""Per-user model profile manager supporting up to 10 configurable profiles.

Preserves all existing providers from ``nanomuse/llm/providers.json`` (including Qwen/Bailian,
DeepSeek, OpenAI, Anthropic, Gemini, Groq, Mistral, Ollama, LM Studio, vLLM, Custom) and adds
NVIDIA NIM orchestration support.

Security:
- API keys are stored per local user on disk and NEVER returned in plaintext from public views.
- External provider limits, quotas, and billing remain controlled by each provider.
"""

from __future__ import annotations

import json
import secrets
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

MAX_PROFILES_PER_USER = 10

PROVIDER_LIMITS_NOTICE = (
    "External API usage is governed by each provider's own quotas, rate limits, and pricing. "
    "DON'T CARE does not impose internal token allowances or subscriptions."
)


class ModelProfileError(ValueError):
    """Raised when a model profile operation fails validation or hits limits."""


def _mask_key(key: str) -> str:
    cleaned = key.strip()
    if not cleaned:
        return ""
    if len(cleaned) <= 8:
        return "*" * len(cleaned)
    return f"{cleaned[:4]}...{cleaned[-4:]}"


@dataclass
class ModelProfile:
    id: str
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
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def to_public_dict(self) -> dict[str, Any]:
        """Return safe dictionary with API key masked."""
        return {
            "id": self.id,
            "name": self.name,
            "provider": self.provider,
            "model_id": self.model_id,
            "api_base": self.api_base,
            "has_api_key": bool(self.api_key.strip()),
            "api_key_masked": _mask_key(self.api_key),
            "is_default": self.is_default,
            "supports_tools": self.supports_tools,
            "supports_reasoning": self.supports_reasoning,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class ModelProfileStore:
    """Stores up to 10 model profiles per local user in a JSON file inside user_dir."""

    def __init__(self, user_dir: Path) -> None:
        self.user_dir = Path(user_dir)
        self.user_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.user_dir / "model_profiles.json"

    def _load(self) -> list[ModelProfile]:
        if not self.path.exists():
            return []
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return []
        items = raw.get("profiles", []) if isinstance(raw, dict) else []
        out: list[ModelProfile] = []
        for entry in items:
            if not isinstance(entry, dict) or not entry.get("id"):
                continue
            out.append(
                ModelProfile(
                    id=str(entry["id"]),
                    name=str(entry.get("name", entry.get("model_id", "Model"))),
                    provider=str(entry.get("provider", "custom")),
                    model_id=str(entry.get("model_id", "")),
                    api_base=str(entry.get("api_base", "")),
                    api_key=str(entry.get("api_key", "")),
                    is_default=bool(entry.get("is_default", False)),
                    supports_tools=bool(entry.get("supports_tools", True)),
                    supports_reasoning=bool(entry.get("supports_reasoning", False)),
                    temperature=entry.get("temperature"),
                    max_tokens=entry.get("max_tokens"),
                    created_at=float(entry.get("created_at", time.time())),
                    updated_at=float(entry.get("updated_at", time.time())),
                )
            )
        return out

    def _save(self, profiles: list[ModelProfile]) -> None:
        payload = {
            "version": 1,
            "max_profiles": MAX_PROFILES_PER_USER,
            "profiles": [asdict(p) for p in profiles],
        }
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def list_profiles(self) -> list[ModelProfile]:
        return self._load()

    def list_public(self) -> dict[str, Any]:
        profiles = self._load()
        return {
            "profiles": [p.to_public_dict() for p in profiles],
            "count": len(profiles),
            "max_profiles": MAX_PROFILES_PER_USER,
            "notice": PROVIDER_LIMITS_NOTICE,
        }

    def get_profile(self, profile_id: str) -> ModelProfile | None:
        for p in self._load():
            if p.id == profile_id:
                return p
        return None

    def get_default(self) -> ModelProfile | None:
        profiles = self._load()
        for p in profiles:
            if p.is_default:
                return p
        return profiles[0] if profiles else None

    def add_profile(
        self,
        *,
        name: str,
        provider: str,
        model_id: str,
        api_base: str = "",
        api_key: str = "",
        is_default: bool = False,
        supports_tools: bool = True,
        supports_reasoning: bool = False,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ModelProfile:
        profiles = self._load()
        if len(profiles) >= MAX_PROFILES_PER_USER:
            raise ModelProfileError(
                f"Maximum of {MAX_PROFILES_PER_USER} model profiles per user reached. "
                "Remove an existing profile before adding another."
            )
        if not name.strip():
            raise ModelProfileError("Profile name is required.")
        if not provider.strip():
            raise ModelProfileError("Provider is required.")
        if not model_id.strip():
            raise ModelProfileError("Model ID is required.")

        now = time.time()
        make_default = is_default or len(profiles) == 0
        if make_default:
            for p in profiles:
                p.is_default = False

        profile = ModelProfile(
            id=f"mp_{secrets.token_hex(6)}",
            name=name.strip(),
            provider=provider.strip().lower(),
            model_id=model_id.strip(),
            api_base=api_base.strip(),
            api_key=api_key.strip(),
            is_default=make_default,
            supports_tools=supports_tools,
            supports_reasoning=supports_reasoning,
            temperature=temperature,
            max_tokens=max_tokens,
            created_at=now,
            updated_at=now,
        )
        profiles.append(profile)
        self._save(profiles)
        return profile

    def update_profile(self, profile_id: str, updates: dict[str, Any]) -> ModelProfile:
        profiles = self._load()
        target: ModelProfile | None = None
        for p in profiles:
            if p.id == profile_id:
                target = p
                break
        if target is None:
            raise ModelProfileError(f"Model profile '{profile_id}' not found.")

        for key in ("name", "provider", "model_id", "api_base"):
            if key in updates and updates[key] is not None:
                val = str(updates[key]).strip()
                if key in ("name", "provider", "model_id") and not val:
                    raise ModelProfileError(f"Field '{key}' cannot be empty.")
                setattr(target, key, val.lower() if key == "provider" else val)

        # Only overwrite api_key when explicitly provided as a non-empty string
        # or explicit empty string when clear_api_key=True.
        if updates.get("clear_api_key"):
            target.api_key = ""
        elif "api_key" in updates and updates["api_key"] is not None:
            new_key = str(updates["api_key"]).strip()
            if new_key:
                target.api_key = new_key

        for bkey in ("supports_tools", "supports_reasoning"):
            if bkey in updates and updates[bkey] is not None:
                setattr(target, bkey, bool(updates[bkey]))

        if "temperature" in updates:
            target.temperature = updates["temperature"]
        if "max_tokens" in updates:
            target.max_tokens = updates["max_tokens"]

        if updates.get("is_default"):
            for p in profiles:
                p.is_default = p.id == profile_id

        target.updated_at = time.time()
        self._save(profiles)
        return target

    def set_default(self, profile_id: str) -> ModelProfile:
        return self.update_profile(profile_id, {"is_default": True})

    def remove_profile(self, profile_id: str) -> bool:
        profiles = self._load()
        remaining = [p for p in profiles if p.id != profile_id]
        if len(remaining) == len(profiles):
            return False
        if remaining and not any(p.is_default for p in remaining):
            remaining[0].is_default = True
        self._save(remaining)
        return True
