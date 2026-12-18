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
  return configured.replace(/\/+$/, "");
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

async function requestJson<T>(
  path: string,
  init: RequestInit = {},
): Promise<T> {
  let response: Response;
  try {
    response = await fetch(buildUrl(path), init);
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      throw new ApiError("Request was cancelled.", { kind: "aborted" });
    }
    throw new ApiError(
      "Could not reach the PromptCompiler backend. Verify the FastAPI server is running.",
      { kind: "network" },
    );
  }

  if (!response.ok) {
    const detail = await parseErrorDetail(response);
    const kind = response.status === 504 ? "timeout" : "http";
    throw new ApiError(detail, { status: response.status, detail, kind });
  }

  try {
    return (await response.json()) as T;
  } catch {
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
