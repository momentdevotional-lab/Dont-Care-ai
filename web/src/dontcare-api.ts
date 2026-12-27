/**
 * Typed client for DON'T CARE independent backend endpoints:
 * - /api/local-auth/* (local email+password, no external server, no email verification)
 * - /api/models/profiles/* (up to 10 model profiles per local user)
 * - /api/agents/roles/* (exactly 5 specialized configurable agent roles)
 * - /api/nvidia/* (NVIDIA NIM API orchestration with role-based fallback)
 */

const TOKEN_STORAGE_KEY = "dontcare_local_session_token";

export interface LocalUser {
  user_id: string;
  email: string;
  display_name: string;
  created_at: number;
  email_verified: false;
  local_only: true;
  sync_enabled: false;
  notice: string;
}

export interface ModelProfile {
  id: string;
  name: string;
  provider: string;
  model_id: string;
  api_base: string;
  has_api_key: boolean;
  api_key_masked: string;
  is_default: boolean;
  supports_tools: boolean;
  supports_reasoning: boolean;
  temperature: number | null;
  max_tokens: number | null;
}

export interface AgentRoleConfig {
  role_id: "chat_control" | "terminal_control" | "coding" | "research" | "automation";
  name: string;
  description: string;
  model_profile_id: string | null;
  system_instructions: string;
  allowed_tools: string[];
  requires_sentinel_approval: boolean;
  enabled: boolean;
  temperature: number;
  status: string;
  last_error: string | null;
}

export interface NvidiaModelEntry {
  id: string;
  label: string;
  recommended_roles: string[];
  supports_tools: boolean;
  supports_reasoning: boolean;
  context_window: number;
}

export interface NvidiaStatus {
  configured: boolean;
  api_key_masked: string;
  base_url: string;
  catalog: NvidiaModelEntry[];
  role_routes: Record<string, string[]>;
  notice: string;
}

export function getStoredSessionToken(): string | null {
  try {
    return localStorage.getItem(TOKEN_STORAGE_KEY);
  } catch {
    return null;
  }
}

export function setStoredSessionToken(token: string | null): void {
  try {
    if (token) localStorage.setItem(TOKEN_STORAGE_KEY, token);
    else localStorage.removeItem(TOKEN_STORAGE_KEY);
  } catch {
    // ignore storage errors
  }
}

async function dcFetch<T>(path: string, init: RequestInit = {}): Promise<T> {
  const token = getStoredSessionToken();
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
    ...(init.headers as Record<string, string> | undefined),
  };
  if (token) headers["Authorization"] = `Bearer ${token}`;
  const res = await fetch(path, { ...init, headers });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = typeof data?.detail === "string" ? data.detail : JSON.stringify(data?.detail || res.statusText);
    throw new Error(detail);
  }
  return data as T;
}

export const dontCareApi = {
  authStatus: () => dcFetch<{
    app_name: string;
    local_only: boolean;
    sync_enabled: boolean;
    email_verification: boolean;
    has_accounts: boolean;
    notice: string;
    max_model_profiles: number;
  }>("/api/local-auth/status"),

  register: async (email: string, password: string, display_name?: string) => {
    const res = await dcFetch<{ token: string; expires_at: number; user: LocalUser }>(
      "/api/local-auth/register",
      { method: "POST", body: JSON.stringify({ email, password, display_name }) },
    );
    setStoredSessionToken(res.token);
    return res;
  },

  login: async (email: string, password: string) => {
    const res = await dcFetch<{ token: string; expires_at: number; user: LocalUser }>(
      "/api/local-auth/login",
      { method: "POST", body: JSON.stringify({ email, password }) },
    );
    setStoredSessionToken(res.token);
    return res;
  },

  logout: async () => {
    await dcFetch<{ ok: boolean }>("/api/local-auth/logout", { method: "POST" }).catch(() => ({ ok: true }));
    setStoredSessionToken(null);
  },

  me: () => dcFetch<LocalUser>("/api/local-auth/me"),

  deleteAccount: async (password: string) => {
    const res = await dcFetch<{ ok: boolean; deleted: boolean }>("/api/local-auth/account", {
      method: "DELETE",
      body: JSON.stringify({ password }),
    });
    setStoredSessionToken(null);
    return res;
  },

  listProfiles: () =>
    dcFetch<{ profiles: ModelProfile[]; count: number; max_profiles: number; notice: string }>(
      "/api/models/profiles",
    ),

  createProfile: (payload: {
    name: string;
    provider: string;
    model_id: string;
    api_base?: string;
    api_key?: string;
    is_default?: boolean;
    supports_tools?: boolean;
    supports_reasoning?: boolean;
  }) =>
    dcFetch<{ profile: ModelProfile; notice: string }>("/api/models/profiles", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  deleteProfile: (id: string) =>
    dcFetch<{ ok: boolean }>(`/api/models/profiles/${encodeURIComponent(id)}`, { method: "DELETE" }),

  setDefaultProfile: (id: string) =>
    dcFetch<{ profile: ModelProfile }>(`/api/models/profiles/${encodeURIComponent(id)}/default`, {
      method: "POST",
    }),

  listRoles: () => dcFetch<{ roles: AgentRoleConfig[]; count: number }>("/api/agents/roles"),

  updateRole: (roleId: string, updates: Partial<Pick<AgentRoleConfig, "model_profile_id" | "system_instructions" | "enabled" | "temperature">>) =>
    dcFetch<{ role: AgentRoleConfig }>(`/api/agents/roles/${encodeURIComponent(roleId)}`, {
      method: "PUT",
      body: JSON.stringify(updates),
    }),

  resetRoles: () => dcFetch<{ roles: AgentRoleConfig[] }>("/api/agents/roles/reset", { method: "POST" }),

  nvidiaStatus: () => dcFetch<NvidiaStatus>("/api/nvidia/status"),

  nvidiaConfigure: (api_key: string, base_url = "https://integrate.api.nvidia.com/v1") =>
    dcFetch<NvidiaStatus>("/api/nvidia/config", {
      method: "PUT",
      body: JSON.stringify({ api_key, base_url }),
    }),

  nvidiaUpdateRoute: (roleId: string, model_ids: string[]) =>
    dcFetch<{ role_id: string; route: string[] }>(`/api/nvidia/routes/${encodeURIComponent(roleId)}`, {
      method: "PUT",
      body: JSON.stringify({ model_ids }),
    }),
};
