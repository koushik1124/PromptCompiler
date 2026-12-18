import type {
  EngineerRequest,
  EngineerResponse,
  RunRequest,
  RunResponse,
  TechniquesResponse,
} from "../types/api";

export class ApiError extends Error {
  status: number;
  detail: string;
  kind: "network" | "timeout" | "aborted" | "http";

  constructor(
    message: string,
    options: {
      status?: number;
      detail?: string;
      kind?: "network" | "timeout" | "aborted" | "http";
    } = {},
  ) {
    super(message);
    this.name = "ApiError";
    this.status = options.status ?? 0;
    this.detail = options.detail ?? message;
    this.kind = options.kind ?? "http";
  }
}

export function getApiBaseUrl(): string {
  const configured = import.meta.env.VITE_API_BASE_URL as string | undefined;
  if (!configured) {
    return "";
  }
  const base = configured.trim().replace(/\/+$/, "");
  if (import.meta.env.PROD && !/^https:\/\/[\w.-]+(:\d+)?$/.test(base)) {
    throw new ApiError("Invalid production API URL.");
  }
  return base;
}

function buildUrl(path: string): string {
  const base = getApiBaseUrl();
  return base ? `${base}${path}` : path;
}

async function parseErrorDetail(res: Response): Promise<string> {
  try {
    const data = (await res.json()) as { detail?: unknown };
    if (typeof data.detail === "string" && data.detail.trim()) {
      return data.detail;
    }
    if (Array.isArray(data.detail)) {
      return data.detail
        .map((item) =>
          typeof item === "object" && item && "msg" in item
            ? String((item as { msg: unknown }).msg)
            : JSON.stringify(item),
        )
        .join("; ");
    }
  } catch {
    // Non-JSON error body
  }
  return res.statusText || `HTTP ${res.status}`;
}

function record(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function strings(value: unknown) {
  return Array.isArray(value) && value.every((v) => typeof v === "string");
}

function validRun(value: unknown) {
  return record(value) && typeof value.execution_status === "string" &&
    (value.response === null || typeof value.response === "string") &&
    typeof value.provider_calls === "number" && typeof value.latency_seconds === "number" &&
    strings(value.executed_stages) && record(value.reported_usage);
}

export function compatible(path: string, data: unknown): boolean {
  if (!record(data)) return false;
  if (path === "/health") return data.status === "ok";
  if (path.endsWith("/techniques")) return Array.isArray(data.techniques);
  if (!record(data.engineering_usage) || !strings(data.limitations) ||
      !strings(data.selected_techniques) || !record(data.detected_intent)) return false;
  if (path.endsWith("/run")) return validRun(data) &&
    (data.baseline_comparison == null || validRun(data.baseline_comparison));
  const intent = data.detected_intent;
  return record(data.timings) && record(data.selection_reasons) &&
    strings(intent.clarification_questions) && strings(data.optional_clarifications) &&
    record(intent.characteristics) && Array.isArray(data.expected_provider_calls) &&
    (data.engineered_prompt === null || typeof data.engineered_prompt === "string");
}

async function requestJson<T>(
  path: string,
  init: RequestInit = {},
): Promise<T> {
  let response: Response;
  try {
    const signal = AbortSignal.timeout?.(150000);
    response = await fetch(buildUrl(path), {
      ...init,
      signal: init.signal && signal && AbortSignal.any
        ? AbortSignal.any([init.signal, signal])
        : init.signal ?? signal,
    });
  } catch (err) {
    if (err instanceof DOMException && err.name === "TimeoutError") {
      throw new ApiError("Server took too long. Wait before retrying.", {kind: "timeout"});
    }
    if (err instanceof DOMException && err.name === "AbortError") {
      throw new ApiError("Request was cancelled.", { kind: "aborted" });
    }
    throw new ApiError(
      "Could not reach the PromptCompiler backend. Check your connection or wait for the server to wake up.",
      { kind: "network" },
    );
  }

  if (!response.ok) {
    const retry = response.headers.get("Retry-After");
    const detail = response.status === 429 && retry && /^\d+$/.test(retry)
      ? "Usage limit reached. Retry in " + retry + " seconds."
      : await parseErrorDetail(response);
    const kind = response.status === 504 ? "timeout" : "http";
    throw new ApiError(detail, { status: response.status, detail, kind });
  }

  try {
    const data: unknown = await response.json();
    if (!compatible(path, data)) throw new ApiError("Incompatible backend response. Check the deployed versions.");
    return data as T;
  } catch (error) {
    if (error instanceof ApiError) throw error;
    throw new ApiError("Backend returned malformed JSON.", {
      status: response.status,
      kind: "http",
    });
  }
}

export async function checkHealth(
  signal?: AbortSignal,
): Promise<{ status: string }> {
  return requestJson<{ status: string }>("/health", { method: "GET", signal });
}

export async function fetchTechniques(
  signal?: AbortSignal,
): Promise<TechniquesResponse> {
  return requestJson<TechniquesResponse>("/api/v1/techniques", {
    method: "GET",
    signal,
  });
}

export async function engineerPrompt(
  payload: EngineerRequest,
  signal?: AbortSignal,
): Promise<EngineerResponse> {
  return requestJson<EngineerResponse>("/api/v1/engineer", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  });
}

export async function runEngineeredPrompt(
  payload: RunRequest,
  signal?: AbortSignal,
): Promise<RunResponse> {
  return requestJson<RunResponse>("/api/v1/run", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  });
}
