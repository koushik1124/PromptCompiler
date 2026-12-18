import { afterEach, expect, it, vi } from "vitest";
import { checkHealth, engineerPrompt, getApiBaseUrl } from "../lib/api";
import { loadHistory, saveHistory } from "../lib/storage";

afterEach(() => {
  vi.unstubAllGlobals();
  vi.unstubAllEnvs();
  vi.restoreAllMocks();
  localStorage.clear();
});

it("uses the configured origin and rejects incompatible responses", async () => {
  vi.stubEnv("VITE_API_BASE_URL", "https://example.org/");
  expect(getApiBaseUrl()).toBe("https://example.org");
  const fetchMock = vi.fn().mockResolvedValue(new Response("{}"));
  vi.stubGlobal("fetch", fetchMock);
  await expect(engineerPrompt({ prompt: "hello", use_llm_analysis: false })).rejects.toThrow(/Incompatible/);
  expect(fetchMock).toHaveBeenCalledWith("https://example.org/api/v1/engineer", expect.anything());
  expect(fetchMock).toHaveBeenCalledTimes(1);
});

it("explains retry delays and offline failures without replaying requests", async () => {
  const fetchMock = vi.fn().mockResolvedValueOnce(new Response("", {status:429,headers:{"Retry-After":"12"}}))
    .mockRejectedValueOnce(new TypeError("offline"));
  vi.stubGlobal("fetch",fetchMock);
  await expect(checkHealth()).rejects.toThrow(/12 seconds/);
  await expect(checkHealth()).rejects.toThrow(/connection/);
  expect(fetchMock).toHaveBeenCalledTimes(2);
});

it("ignores damaged history and reports quota errors without overwriting storage", () => {
  localStorage.setItem("promptcompiler.history.v1", '[{"id":"x","title":"saved","originalPrompt":"hello"}]');
  expect(loadHistory()).toEqual([]);
  const write = vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {throw new Error("quota");});
  expect(saveHistory([])).toBe(false);
  expect(write).toHaveBeenCalledTimes(1);
});
