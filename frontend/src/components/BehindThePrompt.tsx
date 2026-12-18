import { useState } from "react";
import { ChevronDown, ChevronUp, Info } from "lucide-react";
import { formatTechniqueName } from "../data/examples";
import {
  formatCategory,
  formatComplexity,
  formatDuration,
  formatTokens,
} from "../lib/format";
import type { EngineerResponse, TechniqueDefinition } from "../types/api";

interface BehindThePromptProps {
  response: EngineerResponse | null;
  techniquesCatalog: TechniqueDefinition[];
}

export function BehindThePrompt({
  response,
  techniquesCatalog,
}: BehindThePromptProps) {
  const [expanded, setExpanded] = useState(false);

  if (!response) {
    return null;
  }

  const primaryTid = response.selected_techniques[0];
  const primaryReason = primaryTid
    ? response.selection_reasons[primaryTid] ?? ""
    : "Clarification is required before selecting a prompting technique.";

  const catalogById = new Map(techniquesCatalog.map((t) => [t.id, t]));
  const strategy = response.execution_strategy;
  const usage = response.engineering_usage;
  const timings = response.timings;

  return (
    <section
      aria-label="Behind the prompt"
      className="shrink-0 rounded-[10px] border transition-colors"
      style={{
        backgroundColor: "var(--bg-editor)",
        borderColor: "var(--border-subtle)",
      }}
    >
      {/* Compact Toggle Header */}
      <button
        type="button"
        onClick={() => setExpanded((prev) => !prev)}
        aria-expanded={expanded}
        className="flex w-full items-center justify-between gap-3 px-4 py-3 text-left transition-colors hover:bg-[var(--bg-elevated)]"
      >
        <div className="flex min-w-0 flex-wrap items-center gap-2.5">
          <span
            className="text-[13px] font-semibold"
            style={{ color: "var(--text-primary)" }}
          >
            Behind the prompt
          </span>

          {response.selected_techniques.map((tid) => (
            <span
              key={tid}
              className="rounded-md px-2 py-0.5 text-[12px] font-medium"
              style={{
                backgroundColor: "var(--accent-tint)",
                color: "var(--accent)",
              }}
            >
              {formatTechniqueName(tid)}
            </span>
          ))}

          <span
            className="min-w-0 truncate text-[13px]"
            style={{ color: "var(--text-secondary)" }}
            title={primaryReason}
          >
            {primaryReason}
          </span>
        </div>

        <span
          className="flex shrink-0 items-center gap-1 text-[12px]"
          style={{ color: "var(--text-muted)" }}
        >
          <span className="hidden sm:inline">
            {expanded ? "Hide details" : "Inspect"}
          </span>
          {expanded ? (
            <ChevronUp className="h-4 w-4" />
          ) : (
            <ChevronDown className="h-4 w-4" />
          )}
        </span>
      </button>

      {/* Expanded Details */}
      {expanded && (
        <div
          className="max-h-[34vh] overflow-y-auto border-t p-4"
          style={{ borderColor: "var(--border-subtle)" }}
        >
          <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
            {/* Detected Intent */}
            <div
              className="rounded-lg border p-3.5"
              style={{
                backgroundColor: "var(--bg-elevated)",
                borderColor: "var(--border-subtle)",
              }}
            >
              <h3
                className="mb-2.5 text-[13px] font-semibold"
                style={{ color: "var(--text-primary)" }}
              >
                Detected intent
              </h3>
              <dl className="space-y-2 text-[13px]">
                <div>
                  <dt
                    className="text-[11px] uppercase tracking-wider"
                    style={{ color: "var(--text-muted)" }}
                  >
                    Primary objective
                  </dt>
                  <dd style={{ color: "var(--text-primary)" }}>
                    {response.detected_intent.primary_objective}
                  </dd>
                </div>
                <div className="flex gap-4">
                  <div>
                    <dt
                      className="text-[11px] uppercase tracking-wider"
                      style={{ color: "var(--text-muted)" }}
                    >
                      Category
                    </dt>
                    <dd style={{ color: "var(--text-secondary)" }}>
                      {formatCategory(response.detected_intent.task_category)}
                    </dd>
                  </div>
                  <div>
                    <dt
                      className="text-[11px] uppercase tracking-wider"
                      style={{ color: "var(--text-muted)" }}
                    >
                      Complexity
                    </dt>
                    <dd style={{ color: "var(--text-secondary)" }}>
                      {formatComplexity(response.detected_intent.task_complexity)}
                    </dd>
                  </div>
                </div>
                <div>
                  <dt
                    className="text-[11px] uppercase tracking-wider"
                    style={{ color: "var(--text-muted)" }}
                  >
                    Expected output
                  </dt>
                  <dd style={{ color: "var(--text-secondary)" }}>
                    {response.detected_intent.expected_output ?? "Not explicitly constrained"}
                  </dd>
                </div>
              </dl>
            </div>

            {/* Selected Techniques */}
            <div
              className="rounded-lg border p-3.5"
              style={{
                backgroundColor: "var(--bg-elevated)",
                borderColor: "var(--border-subtle)",
              }}
            >
              <h3
                className="mb-2.5 text-[13px] font-semibold"
                style={{ color: "var(--text-primary)" }}
              >
                Selected techniques
              </h3>
              <div className="space-y-2.5 text-[13px]">
                {response.selected_techniques.length === 0 ? (
                  <p style={{ color: "var(--text-muted)" }}>
                    No techniques applied (clarification required).
                  </p>
                ) : (
                  response.selected_techniques.map((tid) => {
                    const def = catalogById.get(tid);
                    const isMulti =
                      def?.execution_kind === "multi_stage_methodology";
                    return (
                      <div key={tid} className="space-y-1">
                        <div className="flex flex-wrap items-center gap-2">
                          <span
                            className="font-medium"
                            style={{ color: "var(--text-primary)" }}
                          >
                            {def?.name ?? formatTechniqueName(tid)}
                          </span>
                          <span
                            className="font-mono rounded border px-1.5 py-0.5 text-[11px]"
                            style={{
                              borderColor: "var(--border-subtle)",
                              color: "var(--text-muted)",
                            }}
                          >
                            {isMulti ? "multi-stage" : "single-prompt"}
                          </span>
                        </div>
                        <p
                          className="text-[12px] leading-relaxed"
                          style={{ color: "var(--text-secondary)" }}
                        >
                          {response.selection_reasons[tid]}
                        </p>
                        {def?.methodology_description && (
                          <p
                            className="text-[12px] leading-relaxed"
                            style={{ color: "var(--text-muted)" }}
                          >
                            {def.methodology_description}
                          </p>
                        )}
                      </div>
                    );
                  })
                )}
              </div>
            </div>

            {/* Preserved Requirements & Strategy */}
            <div
              className="rounded-lg border p-3.5"
              style={{
                backgroundColor: "var(--bg-elevated)",
                borderColor: "var(--border-subtle)",
              }}
            >
              <h3
                className="mb-2.5 text-[13px] font-semibold"
                style={{ color: "var(--text-primary)" }}
              >
                Preserved requirements & strategy
              </h3>
              <div className="space-y-3 text-[12px]">
                <div>
                  <span
                    className="mb-1 block text-[11px] uppercase tracking-wider"
                    style={{ color: "var(--text-muted)" }}
                  >
                    Essential constraints
                  </span>
                  {response.detected_intent.essential_constraints.length > 0 ? (
                    <ul className="list-disc space-y-0.5 pl-4">
                      {response.detected_intent.essential_constraints.map(
                        (item) => (
                          <li
                            key={item}
                            style={{ color: "var(--text-secondary)" }}
                          >
                            {item}
                          </li>
                        ),
                      )}
                    </ul>
                  ) : (
                    <span style={{ color: "var(--text-muted)" }}>
                      None explicitly specified
                    </span>
                  )}
                </div>

                {strategy && (
                  <div>
                    <div className="mb-1 flex items-center justify-between gap-2">
                      <span
                        className="text-[11px] uppercase tracking-wider"
                        style={{ color: "var(--text-muted)" }}
                      >
                        Execution strategy
                      </span>
                      <span
                        className="font-mono rounded px-1.5 py-0.5 text-[10px] font-medium uppercase"
                        style={{
                          backgroundColor: "var(--bg-hover)",
                          color: "var(--text-secondary)",
                        }}
                      >
                        {strategy.executed
                          ? "Executed"
                          : "Planned (not executed)"}
                      </span>
                    </div>
                    <div className="flex flex-wrap gap-1.5">
                      {strategy.stages.map((stage) => (
                        <span
                          key={stage}
                          className="font-mono rounded border px-2 py-0.5 text-[11px]"
                          style={{
                            borderColor: "var(--border-subtle)",
                            color: "var(--text-secondary)",
                          }}
                        >
                          {stage}
                        </span>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            </div>
          </div>

          {/* Technical Details Row */}
          <div
            className="mt-4 rounded-lg border p-3.5"
            style={{
              backgroundColor: "var(--bg-elevated)",
              borderColor: "var(--border-subtle)",
            }}
          >
            <h3
              className="mb-2.5 text-[13px] font-semibold"
              style={{ color: "var(--text-primary)" }}
            >
              Technical details
            </h3>
            <div className="font-mono grid gap-x-6 gap-y-2 text-[12px] sm:grid-cols-2 lg:grid-cols-4">
              <div>
                <span style={{ color: "var(--text-muted)" }}>Analysis: </span>
                <span style={{ color: "var(--text-secondary)" }}>
                  {response.analysis_source} (
                  {formatDuration(timings.intent_analysis_seconds)})
                </span>
              </div>
              <div>
                <span style={{ color: "var(--text-muted)" }}>Selection: </span>
                <span style={{ color: "var(--text-secondary)" }}>
                  {formatDuration(timings.technique_selection_seconds)}
                </span>
              </div>
              <div>
                <span style={{ color: "var(--text-muted)" }}>
                  Construction:{" "}
                </span>
                <span style={{ color: "var(--text-secondary)" }}>
                  {response.construction_source} (
                  {formatDuration(timings.prompt_construction_seconds)})
                </span>
              </div>
              <div>
                <span style={{ color: "var(--text-muted)" }}>Total: </span>
                <span style={{ color: "var(--text-secondary)" }}>
                  {formatDuration(timings.total_request_seconds)} (provider{" "}
                  {formatDuration(timings.provider_request_seconds)})
                </span>
              </div>

              <div>
                <span style={{ color: "var(--text-muted)" }}>Model: </span>
                <span style={{ color: "var(--text-secondary)" }}>
                  {response.model ?? "Offline / Server default"}
                </span>
              </div>
              <div>
                <span style={{ color: "var(--text-muted)" }}>
                  Eng. calls:{" "}
                </span>
                <span style={{ color: "var(--text-secondary)" }}>
                  {usage.total_calls} ({usage.analysis_calls}A +{" "}
                  {usage.construction_calls}C)
                </span>
              </div>
              <div>
                <span style={{ color: "var(--text-muted)" }}>
                  Downstream est:{" "}
                </span>
                <span style={{ color: "var(--text-secondary)" }}>
                  {response.expected_provider_calls[0]}–
                  {response.expected_provider_calls[1]} calls
                </span>
              </div>
              <div>
                <span style={{ color: "var(--text-muted)" }}>Tokens: </span>
                <span style={{ color: "var(--text-secondary)" }}>
                  {formatTokens(usage.total_tokens)}
                  {usage.analysis_calls > 0 || usage.construction_calls > 0
                    ? ` (A: ${usage.analysis_prompt_tokens ?? "—"}/${usage.analysis_completion_tokens ?? "—"}, C: ${usage.construction_prompt_tokens ?? "—"}/${usage.construction_completion_tokens ?? "—"})`
                    : ""}
                </span>
              </div>
            </div>

            {response.limitations.length > 0 && (
              <div
                className="mt-3 flex items-start gap-2 border-t pt-2.5 text-[12px]"
                style={{
                  borderColor: "var(--border-subtle)",
                  color: "var(--text-secondary)",
                }}
              >
                <Info
                  className="mt-0.5 h-3.5 w-3.5 shrink-0"
                  style={{ color: "var(--text-muted)" }}
                />
                <ul className="space-y-0.5">
                  {response.limitations.map((lim) => (
                    <li key={lim}>{lim}</li>
                  ))}
                </ul>
              </div>
            )}
          </div>
        </div>
      )}
    </section>
  );
}
