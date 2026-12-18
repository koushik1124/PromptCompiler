import { cleanup, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "../App";
import type { EngineerResponse, RunResponse } from "../types/api";

function makeSmartEngineerResponse(
  overrides: Partial<EngineerResponse> = {},
): EngineerResponse {
  return {
    original_prompt:
      "Design a backend that handles thousands of requests during database outages.",
    detected_intent: {
      original_prompt:
        "Design a backend that handles thousands of requests during database outages.",
      primary_objective:
        "Design a resilient backend handling high throughput during database outages.",
      task_category: "software_engineering",
      task_complexity: "complex",
      expected_output: "Architecture specification",
      available_context: [],
      essential_constraints: ["No single point of failure"],
      missing_information: [],
      clarification_questions: [],
      optional_clarifications: [
        "Technology stack is unspecified.",
        "Target request rate (RPS) and latency SLAs are unspecified.",
      ],
      clarification_required: false,
      characteristics: {
        multi_step_reasoning: true,
        sequential_dependencies: false,
        structured_output: false,
        creative_generation: false,
        has_negative_constraints: false,
        has_examples: false,
        needs_verification: false,
        needs_external_facts: false,
        already_clear_and_effective: false,
      },
      analysis_source: "llm_analyzer",
    },
    task_category: "software_engineering",
    selected_techniques: ["plan_and_solve"],
    selection_reasons: {
      plan_and_solve:
        "Map failure modes before choosing recovery mechanisms.",
    },
    engineered_prompt:
      "### Architecture Plan\n\n1. Define outage boundaries.\n2. Outline circuit-breaker and read-cache degradation.\n\n- Preserve **No single point of failure**.",
    execution_strategy: {
      mode: "multi_stage_execution",
      primary_technique: "plan_and_solve",
      stages: ["ps_create_plan", "ps_execute_plan"],
      expected_provider_calls: [2, 2],
      executed: false,
      summary: "Multi-stage Plan-and-Solve blueprint.",
    },
    expected_provider_calls: [2, 2],
    limitations: [
      "plan_and_solve is a multi-stage methodology; prompt generation did not execute those stages yet.",
    ],
    optional_clarifications: [
      "Technology stack is unspecified.",
      "Target request rate (RPS) and latency SLAs are unspecified.",
    ],
    analysis_source: "llm_analyzer",
    construction_source: "llm_constructor",
    engineering_usage: {
      analysis_calls: 1,
      construction_calls: 1,
      total_calls: 2,
      prompt_tokens: 320,
      completion_tokens: 180,
      total_tokens: 500,
      analysis_prompt_tokens: 120,
      analysis_completion_tokens: 70,
      analysis_total_tokens: 190,
      construction_prompt_tokens: 200,
      construction_completion_tokens: 110,
      construction_total_tokens: 310,
      calls_with_usage: 2,
      calls_missing_usage: 0,
    },
    timings: {
      intent_analysis_seconds: 1.2,
      technique_selection_seconds: 0.0004,
      prompt_construction_seconds: 1.1,
      provider_request_seconds: 2.25,
      analysis_provider_seconds: 1.18,
      construction_provider_seconds: 1.07,
      total_request_seconds: 2.31,
    },
    model: "qwen/qwen3.8-27b",
    ...overrides,
  };
}

function makeRunResponse(includeBaseline = false): RunResponse {
  const base = makeSmartEngineerResponse();
  return {
    original_prompt: base.original_prompt,
    engineered_prompt: base.engineered_prompt,
    detected_intent: base.detected_intent,
    selected_techniques: ["plan_and_solve"],
    selection_reasons: base.selection_reasons,
    execution_status: "completed",
    response:
      "### Engineered Output\n\nUse bounded circuit breakers, read-replica failover, and queued writes.",
    executed_stages: ["ps_create_plan", "ps_execute_plan"],
    provider_calls: 2,
    reported_usage: {
      prompt_tokens: 400,
      completion_tokens: 220,
      total_tokens: 620,
      calls_with_usage: 2,
      calls_missing_usage: 0,
    },
    engineering_usage: {
      analysis_calls: 0,
      construction_calls: 0,
      total_calls: 0,
      prompt_tokens: null,
      completion_tokens: null,
      total_tokens: null,
      analysis_prompt_tokens: null,
      analysis_completion_tokens: null,
      analysis_total_tokens: null,
      construction_prompt_tokens: null,
      construction_completion_tokens: null,
      construction_total_tokens: null,
      calls_with_usage: 0,
      calls_missing_usage: 0,
    },
    latency_seconds: 1.85,
    model: "qwen/qwen3.8-27b",
    validation: {
      passed: true,
      deterministic_failures: [],
      unverifiable_semantically: [],
      note: "Preserved mandatory constraints.",
    },
    baseline_comparison: includeBaseline
      ? {
          execution_status: "completed",
          response: "Original raw answer: Add a cache and retry failed queries.",
          executed_stages: ["baseline_direct"],
          provider_calls: 1,
          reported_usage: {
            prompt_tokens: 80,
            completion_tokens: 40,
            total_tokens: 120,
            calls_with_usage: 1,
            calls_missing_usage: 0,
          },
          latency_seconds: 0.65,
          error: null,
        }
      : null,
    error: null,
    limitations: [],
  };
}

describe("PromptCompiler Frontend Workspace", () => {
  afterEach(() => {
    cleanup();
  });

  beforeEach(() => {
    window.localStorage.clear();
    document.documentElement.className = "dark";
    vi.restoreAllMocks();
    Object.defineProperty(navigator, "clipboard", {
      value: { writeText: vi.fn().mockResolvedValue(undefined) },
      configurable: true,
    });
  });

  it(
    "renders empty workspace, populates starter examples without calling API, and supports Smart + Instant modes with optional clarification & context",
    async () => {
    const engineerBodies: Array<Record<string, unknown>> = [];

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("/health")) {
        return new Response(JSON.stringify({ status: "ok" }), { status: 200 });
      }
      if (url.endsWith("/api/v1/techniques")) {
        return new Response(
          JSON.stringify({
            router_version: "1.0",
            executable: false,
            multi_technique_composition_supported: false,
            techniques: [],
          }),
          { status: 200 },
        );
      }
      if (url.endsWith("/api/v1/engineer")) {
        const body = JSON.parse(String(init?.body ?? "{}")) as Record<
          string,
          unknown
        >;
        engineerBodies.push(body);
        const isSmart = Boolean(body.use_llm_analysis);
        return new Response(
          JSON.stringify(
            makeSmartEngineerResponse(
              isSmart
                ? {}
                : {
                    analysis_source: "deterministic",
                    construction_source: "deterministic",
                    model: null,
                    engineering_usage: {
                      ...makeSmartEngineerResponse().engineering_usage,
                      analysis_calls: 0,
                      construction_calls: 0,
                      total_calls: 0,
                      prompt_tokens: null,
                      completion_tokens: null,
                      total_tokens: null,
                    },
                  },
            ),
          ),
          { status: 200 },
        );
      }
      return new Response("Not Found", { status: 404 });
    });

    vi.stubGlobal("fetch", fetchMock);
    const user = userEvent.setup({ delay: null });
    render(<App />);

    expect(
      screen.getByRole("heading", { name: /what would you like to achieve\?/i }),
    ).toBeInTheDocument();

    // Empty state clearly displays Unsaved draft badge before engineering
    expect(screen.getByText("Unsaved draft")).toBeInTheDocument();

    // Clicking starter example fills prompt without calling /api/v1/engineer
    await user.click(
      screen.getByRole("button", { name: "Design a fault-tolerant backend." }),
    );
    expect(engineerBodies).toHaveLength(0);

    // Add context on empty workspace
    await user.click(screen.getByRole("button", { name: /add context/i }));
    await user.type(
      screen.getByLabelText(/context input/i),
      "Primary Postgres region in us-east-1",
    );
    await user.click(screen.getByRole("button", { name: "Add" }));

    // Submit in default Smart mode
    await user.click(screen.getByRole("button", { name: /engineer prompt/i }));

    await waitFor(() => {
      expect(engineerBodies).toHaveLength(1);
    });
    expect(engineerBodies[0].use_llm_analysis).toBe(true);
    expect(engineerBodies[0].context).toEqual([
      "Primary Postgres region in us-east-1",
    ]);

    // Verify rendered Markdown, friendly source badge, & Behind the prompt compact bar
    expect(
      await screen.findByText("Architecture Plan", { exact: false }),
    ).toBeInTheDocument();
    expect(screen.getByText("AI engineered")).toBeInTheDocument();
    expect(screen.getAllByText("Plan-and-Solve").length).toBeGreaterThan(0);

    // Expand interactive optional clarification chip and resubmit in Instant mode
    await user.click(
      screen.getByRole("button", { name: /technology stack/i }),
    );
    const optInput = screen.getByLabelText(/optional detail/i);
    await user.type(optInput, "Go and Redis fallback");
    expect(optInput).toHaveValue("Go and Redis fallback");

    await user.click(screen.getByRole("button", { name: /^instant$/i }));
    await user.click(screen.getByRole("button", { name: /engineer prompt/i }));

    await waitFor(() => {
      expect(engineerBodies).toHaveLength(2);
    });
    expect(engineerBodies[1].use_llm_analysis).toBe(false);
    expect(engineerBodies[1].context).toEqual(
      expect.arrayContaining([
        "Primary Postgres region in us-east-1",
        expect.stringContaining("Go and Redis fallback"),
      ]),
    );
    expect(screen.getAllByText("Unavailable").length).toBeGreaterThan(0);
    },
    15000,
  );

  it(
    "supports copy, local edit/restore, Run, Compare without auto-calling, History, Techniques, Settings, and Fallback alerts",
    async () => {
    let returnFallback = false;
    let runCalls = 0;

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("/health")) {
        return new Response(JSON.stringify({ status: "ok" }), { status: 200 });
      }
      if (url.endsWith("/api/v1/techniques")) {
        return new Response(
          JSON.stringify({
            router_version: "1.0",
            executable: false,
            multi_technique_composition_supported: false,
            techniques: [],
          }),
          { status: 200 },
        );
      }
      if (url.endsWith("/api/v1/engineer")) {
        const res = makeSmartEngineerResponse(
          returnFallback
            ? {
                analysis_source: "llm_analyzer",
                construction_source: "deterministic_fallback",
              }
            : {},
        );
        return new Response(JSON.stringify(res), { status: 200 });
      }
      if (url.endsWith("/api/v1/run")) {
        runCalls += 1;
        const body = JSON.parse(String(init?.body ?? "{}")) as Record<
          string,
          unknown
        >;
        return new Response(
          JSON.stringify(makeRunResponse(Boolean(body.include_baseline))),
          { status: 200 },
        );
      }
      return new Response("Server Error", { status: 500 });
    });

    vi.stubGlobal("fetch", fetchMock);
    const user = userEvent.setup({ delay: null });
    render(<App />);

    // Load technique from drawer cleanly
    await user.click(screen.getByRole("button", { name: /^techniques$/i }));
    const drawer = await screen.findByRole("dialog");
    expect(within(drawer).getByText("Chain-of-Verification")).toBeInTheDocument();
    await user.click(within(drawer).getAllByRole("button", { name: /load example/i })[0]);

    // Engineer prompt
    await user.click(screen.getByRole("button", { name: /engineer prompt/i }));
    await screen.findAllByText("Architecture Plan", { exact: false });

    // Edit & Save locally
    await user.click(screen.getByRole("button", { name: /^edit$/i }));
    const editBox = screen.getByLabelText(/edit engineered prompt markdown/i);
    await user.clear(editBox);
    await user.type(editBox, "Custom edited downstream prompt");
    await user.click(screen.getByRole("button", { name: /save changes/i }));
    expect(screen.getByText("Edited locally")).toBeInTheDocument();

    // Copy updates confirmation
    await user.click(screen.getByRole("button", { name: /^copy$/i }));
    expect(screen.getByText("Copied")).toBeInTheDocument();

    // Switch to Compare tab -> does NOT auto-issue /api/v1/run
    const tabsNav = screen.getByRole("navigation", { name: /workspace views/i });
    await user.click(within(tabsNav).getByRole("button", { name: /^compare$/i }));
    expect(runCalls).toBe(0);

    // Explicit Run comparison calls /api/v1/run with include_baseline=true
    await user.click(screen.getByRole("button", { name: /run comparison/i }));
    await waitFor(() => expect(runCalls).toBe(1));
    expect(
      await screen.findByText(/original raw answer: add a cache/i),
    ).toBeInTheDocument();

    // Return to editor and execute Run modal explicitly
    await user.click(screen.getByRole("button", { name: /back to editor/i }));
    await user.click(screen.getByRole("button", { name: /^run$/i }));
    const runDialog = await screen.findByRole("dialog");
    expect(
      within(runDialog).getByText(/estimated downstream provider calls: 2/i),
    ).toBeInTheDocument();
    await user.click(
      within(runDialog).getByRole("button", { name: /execute run/i }),
    );
    await waitFor(() => expect(runCalls).toBe(2));
    await within(runDialog).findByText(/use bounded circuit breakers/i);
    await user.click(
      within(runDialog).getByRole("button", { name: /close execution dialog/i }),
    );

    // Settings theme switching (dark -> light)
    await user.click(screen.getByRole("button", { name: /^settings$/i }));
    const settingsDialog = await screen.findByRole("dialog");
    await user.click(within(settingsDialog).getByRole("button", { name: "light" }));
    expect(document.documentElement.classList.contains("light")).toBe(true);
    await user.click(
      within(settingsDialog).getByRole("button", { name: /close settings dialog/i }),
    );

    // Trigger fallback disclosure banner (user-friendly text)
    returnFallback = true;
    await user.click(screen.getByRole("button", { name: /engineer prompt/i }));
    await screen.findByText(/local rule-based prompt construction/i);

    // Open History modal and verify stored prompt persistence
    await user.click(screen.getByRole("button", { name: /^history/i }));
    const historyDialog = await screen.findByRole("dialog");
    expect(
      within(historyDialog).getByText(
        "Translate 'Good morning, how are you?' into Spanish.",
      ),
    ).toBeInTheDocument();
    await user.click(
      within(historyDialog).getByRole("button", { name: /close history dialog/i }),
    );
    },
    15000,
  );
});
