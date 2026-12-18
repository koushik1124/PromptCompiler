import { useEffect, useState } from "react";
import { ResponseMarkdown } from "./ResponseMarkdown";
import {
  AlertTriangle,
  Check,
  Columns2,
  Copy,
  Download,
  Maximize2,
  Minimize2,
  Pencil,
  Play,
  RotateCcw,
} from "lucide-react";
import {
  formatDuration,
  formatSourceBadge,
  formatTokens,
} from "../lib/format";
import type { EngineerResponse } from "../types/api";

interface EngineeredPromptPanelProps {
  response: EngineerResponse | null;
  currentPromptText: string | null;
  isEdited: boolean;
  onSaveEdit: (updatedText: string) => void;
  onRestoreOriginal: () => void;
  isLoading: boolean;
  errorMessage: string | null;
  onRetry: () => void;
  onOpenRun: () => void;
  onOpenCompare: () => void;
  expanded: boolean;
  onToggleExpand: () => void;
  runLoading: boolean;
}

export function EngineeredPromptPanel({
  response,
  currentPromptText,
  isEdited,
  onSaveEdit,
  onRestoreOriginal,
  isLoading,
  errorMessage,
  onRetry,
  onOpenRun,
  onOpenCompare,
  expanded,
  onToggleExpand,
  runLoading,
}: EngineeredPromptPanelProps) {
  const [copied, setCopied] = useState(false);
  const [isEditing, setIsEditing] = useState(false);
  const [draftText, setDraftText] = useState("");
  const [exportOpen, setExportOpen] = useState(false);

  useEffect(() => {
    setIsEditing(false);
    setExportOpen(false);
  }, [response]);

  const handleCopy = async () => {
    if (!currentPromptText) return;
    try {
      await navigator.clipboard.writeText(currentPromptText);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      window.alert("Clipboard unavailable. Select the text and copy it manually.");
    }
  };

  const handleDownload = (ext: "txt" | "md") => {
    if (!currentPromptText) return;
    const slug = (response?.task_category ?? "engineered")
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "-");
    const filename = `promptcompiler-${slug}.${ext}`;
    const blob = new Blob([currentPromptText], {
      type: ext === "md" ? "text/markdown;charset=utf-8" : "text/plain;charset=utf-8",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
    setExportOpen(false);
  };

  const startEdit = () => {
    setDraftText(currentPromptText ?? "");
    setIsEditing(true);
  };

  const sourceBadge = response
    ? formatSourceBadge(response.analysis_source, response.construction_source)
    : null;
  const hasUnresolvedPlaceholder = Boolean(
    currentPromptText &&
      /\[(?:PASTE|ATTACH|PROVIDE)\s+[A-Z0-9 _/-]+\]/.test(currentPromptText),
  );

  const estimatedCalls = response?.expected_provider_calls;
  const estCallsLabel =
    estimatedCalls && estimatedCalls[0] !== estimatedCalls[1]
      ? `Est. ${estimatedCalls[0]}–${estimatedCalls[1]} calls`
      : estimatedCalls
        ? `Est. ${estimatedCalls[0]} call${estimatedCalls[0] === 1 ? "" : "s"}`
        : null;

  return (
    <section
      aria-label="Engineered prompt"
      className="flex h-full min-h-0 flex-col rounded-[10px] border"
      style={{
        backgroundColor: "var(--bg-editor)",
        borderColor: "var(--border-subtle)",
      }}
    >
      {/* Header */}
      <div
        className="flex h-12 shrink-0 items-center justify-between gap-2 border-b px-4"
        style={{ borderColor: "var(--border-subtle)" }}
      >
        <div className="flex min-w-0 items-center gap-2">
          <h2
            className="truncate text-[16px] font-semibold"
            style={{ color: "var(--text-primary)" }}
          >
            Engineered prompt
          </h2>
          {isEdited && (
            <span
              className="rounded px-1.5 py-0.5 text-[11px] font-medium"
              style={{
                backgroundColor: "var(--accent-tint)",
                color: "var(--accent)",
              }}
            >
              Edited locally
            </span>
          )}
        </div>

        <div className="flex shrink-0 items-center gap-1">
          <button
            type="button"
            onClick={handleCopy}
            disabled={!currentPromptText}
            aria-label={copied ? "Copied" : "Copy"}
            title={copied ? "Copied" : "Copy engineered prompt"}
            className="flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-[13px] font-medium transition-colors hover:bg-[var(--bg-hover)] disabled:cursor-not-allowed disabled:opacity-40"
            style={{
              color: copied ? "var(--success)" : "var(--text-secondary)",
            }}
          >
            {copied ? (
              <>
                <Check className="h-3.5 w-3.5" strokeWidth={2} />
                <span className="hidden lg:inline">Copied</span>
              </>
            ) : (
              <>
                <Copy className="h-3.5 w-3.5" strokeWidth={1.75} />
                <span className="hidden lg:inline">Copy</span>
              </>
            )}
          </button>

          <button
            type="button"
            onClick={startEdit}
            disabled={!currentPromptText || isEditing}
            aria-label="Edit"
            title="Edit engineered prompt"
            className="flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-[13px] font-medium transition-colors hover:bg-[var(--bg-hover)] disabled:cursor-not-allowed disabled:opacity-40"
            style={{ color: "var(--text-secondary)" }}
          >
            <Pencil className="h-3.5 w-3.5" strokeWidth={1.75} />
            <span className="hidden lg:inline">Edit</span>
          </button>

          <div className="relative">
            <button
              type="button"
              onClick={() => setExportOpen((prev) => !prev)}
              disabled={!currentPromptText}
              aria-expanded={exportOpen}
              aria-label="Export"
              title="Export engineered prompt"
              className="flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-[13px] font-medium transition-colors hover:bg-[var(--bg-hover)] disabled:cursor-not-allowed disabled:opacity-40"
              style={{ color: "var(--text-secondary)" }}
            >
              <Download className="h-3.5 w-3.5" strokeWidth={1.75} />
              <span className="hidden lg:inline">Export</span>
            </button>
            {exportOpen && currentPromptText && (
              <div
                className="absolute right-0 z-20 mt-1 w-32 rounded-lg border py-1 shadow-lg"
                style={{
                  backgroundColor: "var(--bg-elevated)",
                  borderColor: "var(--border-active)",
                }}
              >
                <button
                  type="button"
                  onClick={() => handleDownload("md")}
                  className="block w-full px-3 py-1.5 text-left text-[13px] transition-colors hover:bg-[var(--bg-hover)]"
                  style={{ color: "var(--text-primary)" }}
                >
                  Download .md
                </button>
                <button
                  type="button"
                  onClick={() => handleDownload("txt")}
                  className="block w-full px-3 py-1.5 text-left text-[13px] transition-colors hover:bg-[var(--bg-hover)]"
                  style={{ color: "var(--text-primary)" }}
                >
                  Download .txt
                </button>
              </div>
            )}
          </div>

          <button
            type="button"
            onClick={onToggleExpand}
            title={expanded ? "Restore split view" : "Expand engineered prompt"}
            aria-label={
              expanded ? "Restore split view" : "Expand engineered prompt"
            }
            className="rounded-lg p-1.5 transition-colors hover:bg-[var(--bg-hover)]"
            style={{ color: "var(--text-secondary)" }}
          >
            {expanded ? (
              <Minimize2 className="h-4 w-4" strokeWidth={1.75} />
            ) : (
              <Maximize2 className="h-4 w-4" strokeWidth={1.75} />
            )}
          </button>
        </div>
      </div>

      {/* Main Content */}
      <div className="min-h-0 flex-1 overflow-y-auto p-5">
        {errorMessage && (
          <div
            role="alert"
            className="mb-4 flex items-start justify-between gap-3 rounded-lg border p-3 text-[13px]"
            style={{
              backgroundColor: "var(--error-tint)",
              borderColor: "rgba(240, 120, 120, 0.35)",
              color: "var(--text-primary)",
            }}
          >
            <div className="flex items-start gap-2">
              <AlertTriangle
                className="mt-0.5 h-4 w-4 shrink-0"
                style={{ color: "var(--error)" }}
              />
              <span>{errorMessage}</span>
            </div>
            <button
              type="button"
              onClick={onRetry}
              className="shrink-0 rounded-md border px-2.5 py-1 text-[12px] font-medium hover:bg-[var(--bg-hover)]"
              style={{ borderColor: "var(--border-active)" }}
            >
              Retry
            </button>
          </div>
        )}

        {sourceBadge?.tone === "warning" && response && (
          <div
            className="mb-4 flex items-start gap-2 rounded-lg border p-3 text-[13px]"
            style={{
              backgroundColor: "var(--warning-tint)",
              borderColor: "rgba(229, 181, 103, 0.35)",
              color: "var(--text-secondary)",
            }}
          >
            <AlertTriangle
              className="mt-0.5 h-4 w-4 shrink-0"
              style={{ color: "var(--warning)" }}
            />
            <span>
              AI construction failed or was unavailable; showing local rule-based
              prompt construction instead.
            </span>
          </div>
        )}

        {hasUnresolvedPlaceholder && (
          <div
            className="mb-4 rounded-lg border px-3 py-2 text-[12px]"
            style={{
              backgroundColor: "var(--accent-tint)",
              borderColor: "rgba(163, 173, 255, 0.3)",
              color: "var(--text-secondary)",
            }}
          >
            Reusable prompt template — replace the bracketed placeholder or add
            the input material via <strong>Add context</strong> before running.
          </div>
        )}

        {isEditing ? (
          <div className="flex h-full flex-col gap-3">
            <textarea
              value={draftText}
              onChange={(e) => setDraftText(e.target.value)}
              aria-label="Edit engineered prompt markdown"
              className="min-h-[260px] w-full flex-1 resize-none rounded-lg border p-3 font-mono text-[13px] leading-[1.6] outline-none"
              style={{
                backgroundColor: "var(--bg-app)",
                borderColor: "var(--border-active)",
                color: "var(--text-primary)",
              }}
            />
            <div className="flex flex-wrap items-center justify-between gap-2">
              <button
                type="button"
                onClick={() => {
                  onRestoreOriginal();
                  setIsEditing(false);
                }}
                disabled={!isEdited}
                className="flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-[13px] transition-colors hover:bg-[var(--bg-hover)] disabled:opacity-45"
                style={{
                  borderColor: "var(--border-subtle)",
                  color: "var(--text-secondary)",
                }}
              >
                <RotateCcw className="h-3.5 w-3.5" />
                <span>Restore original</span>
              </button>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => setIsEditing(false)}
                  className="rounded-lg border px-3 py-1.5 text-[13px] transition-colors hover:bg-[var(--bg-hover)]"
                  style={{
                    borderColor: "var(--border-subtle)",
                    color: "var(--text-secondary)",
                  }}
                >
                  Cancel
                </button>
                <button
                  type="button"
                  onClick={() => {
                    onSaveEdit(draftText);
                    setIsEditing(false);
                  }}
                  disabled={!draftText.trim()}
                  className="rounded-lg px-3.5 py-1.5 text-[13px] font-semibold disabled:opacity-45"
                  style={{
                    backgroundColor: "var(--accent)",
                    color: "var(--accent-ink)",
                  }}
                >
                  Save changes
                </button>
              </div>
            </div>
          </div>
        ) : currentPromptText ? (
          <div className="max-w-[74ch]">
            {isEdited && (
              <div className="mb-3 flex justify-end">
                <button
                  type="button"
                  onClick={onRestoreOriginal}
                  className="flex items-center gap-1 text-[12px] hover:underline"
                  style={{ color: "var(--text-muted)" }}
                >
                  <RotateCcw className="h-3 w-3" />
                  <span>Restore generated original</span>
                </button>
              </div>
            )}
            <ResponseMarkdown>{currentPromptText}</ResponseMarkdown>
          </div>
        ) : response?.detected_intent.clarification_required ? (
          <div
            className="rounded-lg border p-4 text-[14px] leading-relaxed"
            style={{
              backgroundColor: "var(--bg-elevated)",
              borderColor: "var(--border-subtle)",
              color: "var(--text-secondary)",
            }}
          >
            Answer the clarification questions on the left panel to construct a
            complete engineered prompt.
          </div>
        ) : (
          <div className="flex h-full min-h-[200px] items-center justify-center text-center">
            <p
              className="max-w-sm text-[14px] leading-relaxed"
              style={{ color: "var(--text-muted)" }}
            >
              {isLoading
                ? "Analyzing intent and assembling the engineered prompt..."
                : "Submit an instruction on the left to inspect the structured prompt and applied methodology."}
            </p>
          </div>
        )}
      </div>

      {/* Footer */}
      <div
        className="flex shrink-0 flex-wrap items-center justify-between gap-2 border-t px-4 py-2.5"
        style={{
          borderColor: "var(--border-subtle)",
          backgroundColor: "var(--bg-elevated)",
        }}
      >
        {/* Left Metadata */}
        <div
          className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[12px]"
          style={{ color: "var(--text-muted)" }}
        >
          {response ? (
            <>
              <span className="font-mono">
                {formatDuration(response.timings.total_request_seconds)}
              </span>
              <span aria-hidden="true">·</span>
              <span className="font-mono">
                {formatTokens(response.engineering_usage.total_tokens)}
              </span>
              {sourceBadge && (
                <>
                  <span aria-hidden="true">·</span>
                  <span
                    title={sourceBadge.title}
                    className="rounded px-1.5 py-0.5 text-[11px] font-medium"
                    style={{
                      backgroundColor:
                        sourceBadge.tone === "accent"
                          ? "var(--accent-tint)"
                          : sourceBadge.tone === "warning"
                            ? "var(--warning-tint)"
                            : "var(--bg-hover)",
                      color:
                        sourceBadge.tone === "accent"
                          ? "var(--accent)"
                          : sourceBadge.tone === "warning"
                            ? "var(--warning)"
                            : "var(--text-secondary)",
                    }}
                  >
                    {sourceBadge.label}
                  </span>
                </>
              )}
            </>
          ) : (
            <span>Ready to engineer</span>
          )}
        </div>

        {/* Right Actions: Run & Compare */}
        <div className="flex items-center gap-2">
          {estCallsLabel && currentPromptText && (
            <span
              className="font-mono hidden text-[11px] sm:inline"
              style={{ color: "var(--text-muted)" }}
              title="Estimated downstream model calls when executed via Run or Compare"
            >
              {estCallsLabel}
            </span>
          )}
          <button
            type="button"
            onClick={onOpenCompare}
            disabled={!currentPromptText}
            className="flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-[13px] font-medium transition-colors hover:bg-[var(--bg-hover)] disabled:cursor-not-allowed disabled:opacity-40"
            style={{
              borderColor: "var(--border-active)",
              color: "var(--text-primary)",
            }}
          >
            <Columns2 className="h-3.5 w-3.5" strokeWidth={1.75} />
            <span>Compare</span>
          </button>

          <button
            type="button"
            onClick={onOpenRun}
            disabled={!currentPromptText || runLoading}
            className="flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-[13px] font-medium transition-colors hover:bg-[var(--bg-hover)] disabled:cursor-not-allowed disabled:opacity-40"
            style={{
              borderColor: "var(--border-active)",
              color: "var(--text-primary)",
            }}
          >
            <Play className="h-3.5 w-3.5" strokeWidth={1.75} />
            <span>Run</span>
          </button>
        </div>
      </div>
    </section>
  );
}
