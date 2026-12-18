import { useState } from "react";
import { ResponseMarkdown } from "./ResponseMarkdown";
import {
  AlertTriangle,
  ArrowLeft,
  Check,
  ChevronDown,
  ChevronRight,
  Copy,
  Loader2,
  Play,
} from "lucide-react";
import { formatDuration, formatTokens } from "../lib/format";
import type { EngineerResponse, RunResponse } from "../types/api";

interface CompareWorkspaceProps {
  originalPrompt: string;
  engineeredPrompt: string | null;
  engineerResponse: EngineerResponse | null;
  compareResult: RunResponse | null;
  isLoading: boolean;
  errorMessage: string | null;
  onRunComparison: () => void;
  onCancel: () => void;
  onBackToEditor: () => void;
}

export function CompareWorkspace({
  originalPrompt,
  engineeredPrompt,
  engineerResponse,
  compareResult,
  isLoading,
  errorMessage,
  onRunComparison,
  onCancel,
  onBackToEditor,
}: CompareWorkspaceProps) {
  const [copiedSide, setCopiedSide] = useState<"orig" | "eng" | null>(null);
  const [showInputs, setShowInputs] = useState(false);

  const baseline = compareResult?.baseline_comparison ?? null;
  const estCalls = engineerResponse?.expected_provider_calls;
  const estLabel = estCalls
    ? `${estCalls[0] + 1}–${estCalls[1] + 1} total calls (engineered + 1 raw baseline)`
    : "Engineered execution + 1 raw baseline call";

  const copyText = async (side: "orig" | "eng", text: string | null) => {
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      setCopiedSide(side);
      window.setTimeout(() => setCopiedSide(null), 1800);
    } catch {
      window.alert("Clipboard unavailable. Select the text and copy it manually.");
    }
  };

  return (
    <div className="flex min-h-0 flex-1 flex-col gap-3 overflow-y-auto p-4 md:p-5">
      {/* Top Action Bar */}
      <div
        className="flex flex-wrap items-center justify-between gap-3 rounded-[10px] border px-4 py-3"
        style={{
          backgroundColor: "var(--bg-editor)",
          borderColor: "var(--border-subtle)",
        }}
      >
        <div className="flex flex-wrap items-center gap-3">
          <button
            type="button"
            onClick={onBackToEditor}
            className="flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-[13px] transition-colors hover:bg-[var(--bg-hover)]"
            style={{
              borderColor: "var(--border-subtle)",
              color: "var(--text-secondary)",
            }}
          >
            <ArrowLeft className="h-3.5 w-3.5" />
            <span>Back to editor</span>
          </button>

          <div>
            <p
              className="text-[14px] font-medium"
              style={{ color: "var(--text-primary)" }}
            >
              Side-by-side output comparison
            </p>
            <p className="font-mono text-[12px]" style={{ color: "var(--text-muted)" }}>
              Estimated cost when run: {estLabel}
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setShowInputs((prev) => !prev)}
            className="flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-[13px] transition-colors hover:bg-[var(--bg-hover)]"
            style={{
              borderColor: "var(--border-subtle)",
              color: "var(--text-secondary)",
            }}
          >
            {showInputs ? (
              <ChevronDown className="h-3.5 w-3.5" />
            ) : (
              <ChevronRight className="h-3.5 w-3.5" />
            )}
            <span>Inspect prompts</span>
          </button>

          {isLoading ? (
            <button
              type="button"
              onClick={onCancel}
              className="flex items-center gap-2 rounded-lg border px-3.5 py-1.5 text-[13px] font-medium hover:bg-[var(--bg-hover)]"
              style={{
                borderColor: "var(--border-active)",
                color: "var(--text-primary)",
              }}
            >
              <Loader2 className="h-3.5 w-3.5 animate-spin" style={{ color: "var(--accent)" }} />
              <span>Cancel comparison</span>
            </button>
          ) : (
            <button
              type="button"
              onClick={onRunComparison}
              disabled={!originalPrompt.trim()}
              className="flex items-center gap-1.5 rounded-lg px-4 py-1.5 text-[13px] font-semibold transition-colors disabled:cursor-not-allowed disabled:opacity-45"
              style={{
                backgroundColor: "var(--accent)",
                color: "var(--accent-ink)",
              }}
            >
              <Play className="h-3.5 w-3.5" strokeWidth={2} />
              <span>Run comparison</span>
            </button>
          )}
        </div>
      </div>

      {/* Prompt Inspection Drawer */}
      {showInputs && (
        <div className="grid gap-3 md:grid-cols-2">
          <div
            className="rounded-lg border p-3"
            style={{
              backgroundColor: "var(--bg-elevated)",
              borderColor: "var(--border-subtle)",
            }}
          >
            <div
              className="mb-1.5 text-[11px] font-semibold uppercase tracking-wider"
              style={{ color: "var(--text-muted)" }}
            >
              Original input prompt
            </div>
            <pre
              className="font-mono max-h-40 overflow-y-auto whitespace-pre-wrap text-[12px]"
              style={{ color: "var(--text-secondary)" }}
            >
              {originalPrompt || "(empty)"}
            </pre>
          </div>
          <div
            className="rounded-lg border p-3"
            style={{
              backgroundColor: "var(--bg-elevated)",
              borderColor: "var(--border-subtle)",
            }}
          >
            <div
              className="mb-1.5 text-[11px] font-semibold uppercase tracking-wider"
              style={{ color: "var(--text-muted)" }}
            >
              Engineered input prompt
            </div>
            <pre
              className="font-mono max-h-40 overflow-y-auto whitespace-pre-wrap text-[12px]"
              style={{ color: "var(--text-secondary)" }}
            >
              {engineeredPrompt ?? "(Construct or edit prompt in Prompt editor first)"}
            </pre>
          </div>
        </div>
      )}

      {errorMessage && (
        <div
          role="alert"
          className="flex items-start gap-2 rounded-lg border p-3 text-[13px]"
          style={{
            backgroundColor: "var(--error-tint)",
            borderColor: "rgba(240, 120, 120, 0.35)",
            color: "var(--text-primary)",
          }}
        >
          <AlertTriangle
            className="mt-0.5 h-4 w-4 shrink-0"
            style={{ color: "var(--error)" }}
          />
          <span>{errorMessage}</span>
        </div>
      )}

      {/* Dual Response Panels */}
      <div className="grid min-h-[360px] flex-1 gap-3 md:grid-cols-2">
        {/* Left: Original Response */}
        <section
          aria-label="Original response"
          className="flex min-h-0 min-w-0 flex-col rounded-[10px] border"
          style={{
            backgroundColor: "var(--bg-editor)",
            borderColor: "var(--border-subtle)",
          }}
        >
          <div
            className="flex h-12 shrink-0 items-center justify-between border-b px-4"
            style={{ borderColor: "var(--border-subtle)" }}
          >
            <h2
              className="text-[16px] font-semibold"
              style={{ color: "var(--text-primary)" }}
            >
              Original response
            </h2>
            <button
              type="button"
              onClick={() => copyText("orig", baseline?.response ?? null)}
              disabled={!baseline?.response}
              className="flex items-center gap-1.5 rounded-lg px-2.5 py-1 text-[12px] transition-colors hover:bg-[var(--bg-hover)] disabled:opacity-40"
              style={{
                color:
                  copiedSide === "orig"
                    ? "var(--success)"
                    : "var(--text-secondary)",
              }}
            >
              {copiedSide === "orig" ? (
                <>
                  <Check className="h-3.5 w-3.5" />
                  <span>Copied</span>
                </>
              ) : (
                <>
                  <Copy className="h-3.5 w-3.5" />
                  <span>Copy</span>
                </>
              )}
            </button>
          </div>

          <div className="min-h-0 flex-1 overflow-y-auto p-4">
            {baseline?.error && (
              <div
                className="mb-3 rounded-lg border p-2.5 text-[12px]"
                style={{
                  backgroundColor: "var(--error-tint)",
                  borderColor: "rgba(240, 120, 120, 0.35)",
                  color: "var(--text-primary)",
                }}
              >
                Baseline failed ({baseline.execution_status}): {baseline.error}
              </div>
            )}

            {baseline?.response ? (
              <ResponseMarkdown>{baseline.response}</ResponseMarkdown>
            ) : (
              <p
                className="text-[14px] leading-relaxed"
                style={{ color: "var(--text-muted)" }}
              >
                {isLoading
                  ? "Running raw prompt baseline..."
                  : baseline
                    ? "No baseline response output produced."
                    : "Click Run comparison to execute the unengineered raw prompt baseline."}
              </p>
            )}
          </div>

          <div
            className="font-mono font-medium tabular-nums flex flex-wrap items-center gap-x-3 gap-y-1 border-t px-4 py-2.5 text-[12px]"
            style={{
              borderColor: "var(--border-subtle)",
              backgroundColor: "var(--bg-elevated)",
              color: "var(--text-secondary)",
            }}
          >
            {baseline ? (
              <>
                <span>Status: {baseline.execution_status}</span>
                <span>·</span>
                <span>{formatDuration(baseline.latency_seconds)}</span>
                <span>·</span>
                <span>{formatTokens(baseline.reported_usage.total_tokens)}</span>
                <span>·</span>
                <span>{baseline.provider_calls} call</span>
              </>
            ) : (
              <span>No baseline executed yet</span>
            )}
          </div>
        </section>

        {/* Right: Engineered Response */}
        <section
          aria-label="Engineered response"
          className="flex min-h-0 min-w-0 flex-col rounded-[10px] border"
          style={{
            backgroundColor: "var(--bg-editor)",
            borderColor: "var(--border-subtle)",
          }}
        >
          <div
            className="flex h-12 shrink-0 items-center justify-between border-b px-4"
            style={{ borderColor: "var(--border-subtle)" }}
          >
            <h2
              className="text-[16px] font-semibold"
              style={{ color: "var(--text-primary)" }}
            >
              Engineered response
            </h2>
            <button
              type="button"
              onClick={() => copyText("eng", compareResult?.response ?? null)}
              disabled={!compareResult?.response}
              className="flex items-center gap-1.5 rounded-lg px-2.5 py-1 text-[12px] transition-colors hover:bg-[var(--bg-hover)] disabled:opacity-40"
              style={{
                color:
                  copiedSide === "eng"
                    ? "var(--success)"
                    : "var(--text-secondary)",
              }}
            >
              {copiedSide === "eng" ? (
                <>
                  <Check className="h-3.5 w-3.5" />
                  <span>Copied</span>
                </>
              ) : (
                <>
                  <Copy className="h-3.5 w-3.5" />
                  <span>Copy</span>
                </>
              )}
            </button>
          </div>

          <div className="min-h-0 flex-1 overflow-y-auto p-4">
            {compareResult?.error && (
              <div
                className="mb-3 rounded-lg border p-2.5 text-[12px]"
                style={{
                  backgroundColor: "var(--error-tint)",
                  borderColor: "rgba(240, 120, 120, 0.35)",
                  color: "var(--text-primary)",
                }}
              >
                Engineered execution status ({compareResult.execution_status}):{" "}
                {compareResult.error}
              </div>
            )}

            {compareResult?.response ? (
              <ResponseMarkdown>{compareResult.response}</ResponseMarkdown>
            ) : (
              <p
                className="text-[14px] leading-relaxed"
                style={{ color: "var(--text-muted)" }}
              >
                {isLoading
                  ? "Running engineered prompt strategy..."
                  : compareResult
                    ? "No engineered response output produced."
                    : "Click Run comparison to compare the engineered prompt side by side."}
              </p>
            )}
          </div>

          <div
            className="font-mono font-medium tabular-nums flex flex-wrap items-center gap-x-3 gap-y-1 border-t px-4 py-2.5 text-[12px]"
            style={{
              borderColor: "var(--border-subtle)",
              backgroundColor: "var(--bg-elevated)",
              color: "var(--text-secondary)",
            }}
          >
            {compareResult ? (
              <>
                <span>Status: {compareResult.execution_status}</span>
                <span>·</span>
                <span>{formatDuration(compareResult.latency_seconds)}</span>
                <span>·</span>
                <span>
                  {formatTokens(compareResult.reported_usage.total_tokens)}
                </span>
                <span>·</span>
                <span>{compareResult.provider_calls} calls</span>
              </>
            ) : (
              <span>No engineered execution yet</span>
            )}
          </div>
        </section>
      </div>
    </div>
  );
}
