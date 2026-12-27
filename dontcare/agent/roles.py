"""Exactly five specialized, configurable AI agent roles for DON'T CARE.

Roles:
1. Chat Control Agent (``chat_control``)
2. Terminal Control Agent (``terminal_control``)
3. Coding Agent (``coding``)
4. Research Agent (``research``)
5. Automation Agent (``automation``)

Security invariants:
- Each role has an explicit least-privilege tool allowlist.
- Terminal Control Agent and Automation Agent keep Sentinel approval checks active for
  potentially destructive operations.
- Each role can bind independently to any of the user's up to 10 model profiles (or share
  the same profile across multiple roles).
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

ROLE_ORDER = (
    "chat_control",
    "terminal_control",
    "coding",
    "research",
    "automation",
)


@dataclass
class AgentRoleConfig:
    role_id: str
    name: str
    description: str
    model_profile_id: str | None
    system_instructions: str
    allowed_tools: list[str]
    requires_sentinel_approval: bool
    enabled: bool = True
    temperature: float = 0.2
    status: str = "idle"
    last_error: str | None = None
    updated_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def default_agent_roles() -> list[AgentRoleConfig]:
    """Return the exact five default specialized agent role configurations."""
    now = time.time()
    return [
        AgentRoleConfig(
            role_id="chat_control",
            name="Chat Control Agent",
            description="Conversational coordinator, intent routing, memory recall, and user responses.",
            model_profile_id=None,
            system_instructions=(
                "You are the Chat Control Agent for DON'T CARE. Answer clearly, recall relevant "
                "local memory when helpful, and route specialized work (terminal, coding, research, "
                "automation) to the appropriate agent role."
            ),
            allowed_tools=["memory_search", "memory_save", "dispatch_role", "ask_user"],
            requires_sentinel_approval=False,
            enabled=True,
            temperature=0.4,
            updated_at=now,
        ),
        AgentRoleConfig(
            role_id="terminal_control",
            name="Terminal Control Agent",
            description="Shell commands, system inspection, and package operations with Sentinel checks.",
            model_profile_id=None,
            system_instructions=(
                "You are the Terminal Control Agent for DON'T CARE. Propose minimal, auditable shell "
                "commands. Never bypass Sentinel security checks or execute destructive commands "
                "without explicit user approval."
            ),
            allowed_tools=["shell_exec", "read_file", "list_dir", "process_status"],
            requires_sentinel_approval=True,
            enabled=True,
            temperature=0.1,
            updated_at=now,
        ),
        AgentRoleConfig(
            role_id="coding",
            name="Coding Agent",
            description="Code generation, debugging, refactoring, diff review, and test execution.",
            model_profile_id=None,
            system_instructions=(
                "You are the Coding Agent for DON'T CARE. Inspect existing code before modifying it, "
                "make minimal targeted edits, preserve repository conventions, and run tests to verify."
            ),
            allowed_tools=["read_file", "write_file", "edit_file", "list_dir", "search_code", "run_tests"],
            requires_sentinel_approval=True,
            enabled=True,
            temperature=0.15,
            updated_at=now,
        ),
        AgentRoleConfig(
            role_id="research",
            name="Research Agent",
            description="Web research, documentation reading, source verification, and synthesis.",
            model_profile_id=None,
            system_instructions=(
                "You are the Research Agent for DON'T CARE. Verify claims against primary sources, "
                "cite URLs or file references accurately, and distinguish verified facts from estimates."
            ),
            allowed_tools=["web_search", "web_browse", "read_file", "memory_search"],
            requires_sentinel_approval=False,
            enabled=True,
            temperature=0.2,
            updated_at=now,
        ),
        AgentRoleConfig(
            role_id="automation",
            name="Automation Agent",
            description="Scheduled routines, MCP workflows, triggers, and approved app integrations.",
            model_profile_id=None,
            system_instructions=(
                "You are the Automation Agent for DON'T CARE. Coordinate approved MCP tools, local "
                "reminders, and OAuth-authorized integrations. Request user confirmation before any "
                "external write or irreversible action."
            ),
            allowed_tools=["mcp_call", "oauth_action", "schedule_task", "goal_update", "memory_search"],
            requires_sentinel_approval=True,
            enabled=True,
            temperature=0.2,
            updated_at=now,
        ),
    ]


class AgentRoleError(ValueError):
    """Raised when an invalid agent role operation is requested."""


class AgentRoleStore:
    """Persists the five specialized agent role configurations per local user."""

    def __init__(self, user_dir: Path) -> None:
        self.user_dir = Path(user_dir)
        self.user_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.user_dir / "agent_roles.json"

    def _load_map(self) -> dict[str, AgentRoleConfig]:
        defaults = {r.role_id: r for r in default_agent_roles()}
        if not self.path.exists():
            return defaults
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return defaults
        items = raw.get("roles", []) if isinstance(raw, dict) else []
        for entry in items:
            if not isinstance(entry, dict):
                continue
            rid = str(entry.get("role_id", ""))
            if rid not in defaults:
                continue
            base = defaults[rid]
            defaults[rid] = AgentRoleConfig(
                role_id=rid,
                name=str(entry.get("name", base.name)),
                description=str(entry.get("description", base.description)),
                model_profile_id=entry.get("model_profile_id"),
                system_instructions=str(entry.get("system_instructions", base.system_instructions)),
                allowed_tools=list(entry.get("allowed_tools", base.allowed_tools)),
                # Safety floor: terminal_control always requires Sentinel approval
                requires_sentinel_approval=True
                if rid == "terminal_control"
                else bool(entry.get("requires_sentinel_approval", base.requires_sentinel_approval)),
                enabled=bool(entry.get("enabled", base.enabled)),
                temperature=float(entry.get("temperature", base.temperature)),
                status=str(entry.get("status", "idle")),
                last_error=entry.get("last_error"),
                updated_at=float(entry.get("updated_at", base.updated_at)),
            )
        return defaults

    def _save_map(self, role_map: dict[str, AgentRoleConfig]) -> None:
        payload = {
            "version": 1,
            "roles": [role_map[rid].to_dict() for rid in ROLE_ORDER],
        }
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def list_roles(self) -> list[AgentRoleConfig]:
        role_map = self._load_map()
        return [role_map[rid] for rid in ROLE_ORDER]

    def get_role(self, role_id: str) -> AgentRoleConfig:
        role_map = self._load_map()
        if role_id not in role_map:
            raise AgentRoleError(f"Unknown agent role '{role_id}'. Valid roles: {', '.join(ROLE_ORDER)}.")
        return role_map[role_id]

    def update_role(self, role_id: str, updates: dict[str, Any]) -> AgentRoleConfig:
        role_map = self._load_map()
        if role_id not in role_map:
            raise AgentRoleError(f"Unknown agent role '{role_id}'.")
        role = role_map[role_id]
        if "model_profile_id" in updates:
            val = updates["model_profile_id"]
            role.model_profile_id = str(val).strip() if val else None
        if "system_instructions" in updates and updates["system_instructions"] is not None:
            role.system_instructions = str(updates["system_instructions"]).strip()
        if "enabled" in updates and updates["enabled"] is not None:
            role.enabled = bool(updates["enabled"])
        if "temperature" in updates and updates["temperature"] is not None:
            t = float(updates["temperature"])
            if not (0.0 <= t <= 2.0):
                raise AgentRoleError("Temperature must be between 0.0 and 2.0.")
            role.temperature = t
        if "status" in updates and updates["status"] is not None:
            role.status = str(updates["status"])
        if "last_error" in updates:
            role.last_error = str(updates["last_error"]) if updates["last_error"] else None
        # Safety invariant: terminal_control can never disable Sentinel approval
        if role_id == "terminal_control":
            role.requires_sentinel_approval = True
        role.updated_at = time.time()
        self._save_map(role_map)
        return role

    def can_use_tool(self, role_id: str, tool_name: str) -> bool:
        role = self.get_role(role_id)
        return role.enabled and tool_name in role.allowed_tools

    def reset_defaults(self) -> list[AgentRoleConfig]:
        defaults = {r.role_id: r for r in default_agent_roles()}
        self._save_map(defaults)
        return [defaults[rid] for rid in ROLE_ORDER]
