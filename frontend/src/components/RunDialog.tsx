import * as Dialog from "@radix-ui/react-dialog";
import { ResponseMarkdown } from "./ResponseMarkdown";
import {
  AlertTriangle,
  Check,
  Copy,
  Loader2,
  Play,
  ShieldCheck,
  X,
} from "lucide-react";
import { useState } from "react";
import { formatTechniqueName } from "../data/examples";
import { formatDuration, formatTokens } from "../lib/format";
import type { EngineerResponse, RunResponse } from "../types/api";

interface RunDialogProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  engineerResponse: EngineerResponse | null;
  runResult: RunResponse | null;
  isLoading: boolean;
  errorMessage: string | null;
  onExecute: () => void;
  onCancel: () => void;
}

export function RunDialog({
  open,
  onOpenChange,
  engineerResponse,
  runResult,
  isLoading,
  errorMessage,
  onExecute,
  onCancel,
}: RunDialogProps) {
  const [copied, setCopied] = useState(false);

  const est = engineerResponse?.expected_provider_calls ?? [1, 1];
  const estLabel = est[0] === est[1] ? `${est[0]}` : `${est[0]}–${est[1]}`;

  const handleCopy = async () => {
    if (!runResult?.response) return;
    try {
      await navigator.clipboard.writeText(runResult.response);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      window.alert("Clipboard unavailable. Select the text and copy it manually.");
    }
  };

  return (
    <Dialog.Root open={open} onOpenChange={onOpenChange}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-50 bg-black/65" />
        <Dialog.Content
          aria-describedby={undefined}
          className="fixed top-1/2 left-1/2 z-50 flex max-h-[86vh] w-[min(94vw,760px)] -translate-x-1/2 -translate-y-1/2 flex-col rounded-[12px] border shadow-2xl"
          style={{
            backgroundColor: "var(--bg-editor)",
            borderColor: "var(--border-active)",
          }}
        >
          {/* Header */}
          <div
            className="flex shrink-0 items-center justify-between border-b px-5 py-3.5"
            style={{ borderColor: "var(--border-subtle)" }}
          >
            <div>
              <Dialog.Title
                className="text-[16px] font-semibold"
                style={{ color: "var(--text-primary)" }}
              >
                Downstream execution
              </Dialog.Title>
              <p className="text-[12px]" style={{ color: "var(--text-muted)" }}>
                Executes POST /api/v1/run using existing detected intent without repeating analysis.
              </p>
            </div>
            <Dialog.Close asChild>
              <button
                type="button"
                aria-label="Close execution dialog"
                className="rounded-lg p-1.5 hover:bg-[var(--bg-hover)]"
                style={{ color: "var(--text-secondary)" }}
              >
                <X className="h-4 w-4" />
              </button>
            </Dialog.Close>
          </div>

          {/* Body */}
          <div className="min-h-0 flex-1 space-y-4 overflow-y-auto p-5">
            {/* Pre-run Call Estimate & Action Bar */}
            <div
              className="flex flex-wrap items-center justify-between gap-3 rounded-lg border p-3.5"
              style={{
                backgroundColor: "var(--bg-elevated)",
                borderColor: "var(--border-subtle)",
              }}
            >
              <div className="space-y-1">
                <div className="flex flex-wrap items-center gap-2 text-[13px]">
                  <span style={{ color: "var(--text-secondary)" }}>
                    Selected strategy:
                  </span>
                  {engineerResponse?.selected_techniques.map((t) => (
                    <span
                      key={t}
                      className="rounded px-2 py-0.5 text-[12px] font-medium"
                      style={{
                        backgroundColor: "var(--accent-tint)",
                        color: "var(--accent)",
                      }}
                    >
                      {formatTechniqueName(t)}
                    </span>
                  ))}
                </div>
                <p
                  className="font-mono text-[12px]"
                  style={{ color: "var(--text-muted)" }}
                >
                  Estimated downstream provider calls: {estLabel}
                </p>
              </div>

              {isLoading ? (
                <button
                  type="button"
                  onClick={onCancel}
                  className="flex items-center gap-2 rounded-lg border px-3.5 py-2 text-[13px] font-medium hover:bg-[var(--bg-hover)]"
                  style={{
                    borderColor: "var(--border-active)",
                    color: "var(--text-primary)",
                  }}
                >
                  <Loader2
                    className="h-4 w-4 animate-spin"
                    style={{ color: "var(--accent)" }}
                  />
                  <span>Cancel run</span>
                </button>
              ) : (
                <button
                  type="button"
                  onClick={onExecute}
                  className="flex items-center gap-1.5 rounded-lg px-4 py-2 text-[13px] font-semibold"
                  style={{
                    backgroundColor: "var(--accent)",
                    color: "var(--accent-ink)",
                  }}
                >
                  <Play className="h-3.5 w-3.5" strokeWidth={2} />
                  <span>{runResult ? "Run again" : "Execute run"}</span>
                </button>
              )}
            </div>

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

            {runResult && (
              <div className="space-y-4">
                {runResult.error && (
                  <div
                    className="rounded-lg border p-3 text-[13px]"
                    style={{
                      backgroundColor: "var(--error-tint)",
                      borderColor: "rgba(240, 120, 120, 0.35)",
                      color: "var(--text-primary)",
                    }}
                  >
                    Execution status ({runResult.execution_status}):{" "}
                    {runResult.error}
                  </div>
                )}

                {/* Response Content */}
                <div
                  className="rounded-lg border p-4"
                  style={{
                    backgroundColor: "var(--bg-app)",
                    borderColor: "var(--border-subtle)",
                  }}
                >
                  <div className="mb-2.5 flex items-center justify-between">
                    <span
                      className="text-[12px] font-semibold uppercase tracking-wider"
                      style={{ color: "var(--text-muted)" }}
                    >
                      Model response
                    </span>
                    {runResult.response && (
                      <button
                        type="button"
                        onClick={handleCopy}
                        className="flex items-center gap-1 rounded px-2 py-1 text-[12px] hover:bg-[var(--bg-hover)]"
                        style={{
                          color: copied ? "var(--success)" : "var(--text-secondary)",
                        }}
                      >
                        {copied ? (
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
                    )}
                  </div>
                  {runResult.response ? (
                    <ResponseMarkdown>{runResult.response}</ResponseMarkdown>
                  ) : (
                    <p
                      className="text-[13px]"
                      style={{ color: "var(--text-muted)" }}
                    >
                      No response output produced.
                    </p>
                  )}
                </div>

                {/* Metadata Grid */}
                <div
                  className="font-mono grid gap-2.5 rounded-lg border p-3.5 text-[12px] sm:grid-cols-2"
                  style={{
                    backgroundColor: "var(--bg-elevated)",
                    borderColor: "var(--border-subtle)",
                  }}
                >
                  <div>
                    <span style={{ color: "var(--text-muted)" }}>Status: </span>
                    <span style={{ color: "var(--text-primary)" }}>
                      {runResult.execution_status}
                    </span>
                  </div>
                  <div>
                    <span style={{ color: "var(--text-muted)" }}>Model: </span>
                    <span style={{ color: "var(--text-secondary)" }}>
                      {runResult.model}
                    </span>
                  </div>
                  <div>
                    <span style={{ color: "var(--text-muted)" }}>Duration: </span>
                    <span style={{ color: "var(--text-secondary)" }}>
                      {formatDuration(runResult.latency_seconds)}
                    </span>
                  </div>
                  <div>
                    <span style={{ color: "var(--text-muted)" }}>Tokens: </span>
                    <span style={{ color: "var(--text-secondary)" }}>
                      {formatTokens(runResult.reported_usage.total_tokens)}
                    </span>
                  </div>
                  <div>
                    <span style={{ color: "var(--text-muted)" }}>
                      Provider calls:{" "}
                    </span>
                    <span style={{ color: "var(--text-secondary)" }}>
                      {runResult.provider_calls} (eng. analysis:{" "}
                      {runResult.engineering_usage.total_calls})
                    </span>
                  </div>
                  <div>
                    <span style={{ color: "var(--text-muted)" }}>Stages: </span>
                    <span style={{ color: "var(--text-secondary)" }}>
                      {runResult.executed_stages.join(" -> ") || "None"}
                    </span>
                  </div>
                </div>

                {runResult.validation && (
                  <div
                    className="rounded-lg border p-3 text-[12px]"
                    style={{
                      backgroundColor: runResult.validation.passed
                        ? "var(--success-tint)"
                        : "var(--warning-tint)",
                      borderColor: "var(--border-subtle)",
                    }}
                  >
                    <div className="flex items-center gap-2 font-medium">
                      <ShieldCheck
                        className="h-4 w-4"
                        style={{
                          color: runResult.validation.passed
                            ? "var(--success)"
                            : "var(--warning)",
                        }}
                      />
                      <span style={{ color: "var(--text-primary)" }}>
                        Validation {runResult.validation.passed ? "passed" : "flagged issues"}
                      </span>
                    </div>
                    <p
                      className="mt-1"
                      style={{ color: "var(--text-secondary)" }}
                    >
                      {runResult.validation.note}
                    </p>
                  </div>
                )}

                {runResult.limitations.length > 0 && (
                  <ul
                    className="list-disc space-y-1 pl-4 text-[12px]"
                    style={{ color: "var(--text-muted)" }}
                  >
                    {runResult.limitations.map((lim) => (
                      <li key={lim}>{lim}</li>
                    ))}
                  </ul>
                )}
              </div>
            )}
          </div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
