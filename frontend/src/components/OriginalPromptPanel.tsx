import { useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  ChevronDown,
  ChevronRight,
  CornerDownLeft,
  Loader2,
  Maximize2,
  Minimize2,
  Plus,
  X,
} from "lucide-react";
import { formatClarificationChipLabel } from "../lib/format";
import type { ClarificationReply } from "../types/api";

interface OriginalPromptPanelProps {
  prompt: string;
  onPromptChange: (value: string) => void;
  contextItems: string[];
  onContextItemsChange: (items: string[]) => void;
  optionalClarifications: string[];
  clarificationDetails: Record<string, string>;
  onClarificationDetailChange: (key: string, value: string) => void;
  blockingQuestions: string[];
  blockingMissing: string[];
  blockingAnswers: ClarificationReply[];
  onBlockingAnswerChange: (index: number, answer: string) => void;
  isLoading: boolean;
  elapsedSeconds: number;
  onSubmit: () => void;
  onCancel: () => void;
  expanded: boolean;
  onToggleExpand: () => void;
  mode: "instant" | "smart";
}

export function OriginalPromptPanel({
  prompt,
  onPromptChange,
  contextItems,
  onContextItemsChange,
  optionalClarifications,
  clarificationDetails,
  onClarificationDetailChange,
  blockingQuestions,
  blockingMissing,
  blockingAnswers,
  onBlockingAnswerChange,
  isLoading,
  elapsedSeconds,
  onSubmit,
  onCancel,
  expanded,
  onToggleExpand,
  mode,
}: OriginalPromptPanelProps) {
  const [contextOpen, setContextOpen] = useState(contextItems.length > 0);
  const [draftContext, setDraftContext] = useState("");
  const [openChip, setOpenChip] = useState<string | null>(null);
  const clarificationRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (
      (openChip || blockingQuestions.length > 0) &&
      clarificationRef.current &&
      typeof clarificationRef.current.scrollIntoView === "function"
    ) {
      clarificationRef.current.scrollIntoView({ block: "nearest" });
    }
  }, [openChip, blockingQuestions.length]);

  const addContextEntry = () => {
    const clean = draftContext.trim();
    if (!clean) {
      return;
    }
    if (!contextItems.includes(clean)) {
      onContextItemsChange([...contextItems, clean]);
    }
    setDraftContext("");
  };

  const removeContextEntry = (idx: number) => {
    onContextItemsChange(contextItems.filter((_, i) => i !== idx));
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      if (!isLoading && prompt.trim()) {
        onSubmit();
      }
    }
  };

  return (
    <section
      aria-label="Original prompt"
      className="flex h-full min-h-0 flex-col rounded-[10px] border"
      style={{
        backgroundColor: "var(--bg-editor)",
        borderColor: "var(--border-subtle)",
      }}
    >
      {/* Header */}
      <div
        className="flex h-12 shrink-0 items-center justify-between border-b px-4"
        style={{ borderColor: "var(--border-subtle)" }}
      >
        <div className="flex items-center gap-2">
          <h2
            className="text-[16px] font-semibold"
            style={{ color: "var(--text-primary)" }}
          >
            Original prompt
          </h2>
          <span
            className="font-mono text-[12px]"
            style={{ color: "var(--text-muted)" }}
          >
            {prompt.length.toLocaleString()} chars
          </span>
        </div>

        <button
          type="button"
          onClick={onToggleExpand}
          title={expanded ? "Restore split view" : "Expand original prompt"}
          aria-label={expanded ? "Restore split view" : "Expand original prompt"}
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

      {/* Scrollable Editor + Optional Sections */}
      <div className="flex min-h-0 flex-1 flex-col overflow-y-auto p-4">
        <textarea
          value={prompt}
          onChange={(e) => onPromptChange(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder="Describe what you want the AI to accomplish..."
          aria-label="Original prompt input"
          rows={4}
          className="min-h-[105px] w-full flex-1 resize-none border-0 bg-transparent p-0 leading-[1.65] outline-none placeholder:text-[var(--text-muted)] focus:ring-0"
          style={{
            color: "var(--text-primary)",
            fontSize: "var(--editor-font-size)",
          }}
        />

        {/* Blocking Clarification Box when clarification_required=true */}
        {blockingQuestions.length > 0 && (
          <div
            ref={clarificationRef}
            className="mt-3 rounded-lg border p-3"
            style={{
              backgroundColor: "var(--warning-tint)",
              borderColor: "rgba(229, 181, 103, 0.38)",
            }}
          >
            <div className="mb-2 flex items-center gap-2 text-[13px] font-medium">
              <AlertCircle
                className="h-4 w-4 shrink-0"
                style={{ color: "var(--warning)" }}
              />
              <span style={{ color: "var(--text-primary)" }}>
                Clarification needed before engineering
              </span>
            </div>
            {blockingMissing.length > 0 && (
              <p
                className="mb-2.5 text-[12px]"
                style={{ color: "var(--text-secondary)" }}
              >
                {blockingMissing.join(" ")}
              </p>
            )}
            <div className="space-y-2.5">
              {blockingQuestions.map((question, idx) => {
                const value = blockingAnswers[idx]?.answer ?? "";
                return (
                  <div key={question}>
                    <label
                      className="mb-1 block text-[12px] font-medium"
                      style={{ color: "var(--text-primary)" }}
                    >
                      {question}
                    </label>
                    <input
                      type="text"
                      value={value}
                      onChange={(e) =>
                        onBlockingAnswerChange(idx, e.target.value)
                      }
                      placeholder="Add answer to include with your prompt..."
                      className="w-full rounded-md border px-2.5 py-1.5 text-[13px] outline-none"
                      style={{
                        backgroundColor: "var(--bg-editor)",
                        borderColor: "var(--border-subtle)",
                        color: "var(--text-primary)",
                      }}
                    />
                  </div>
                );
              })}
            </div>
          </div>
        )}

        {/* Collapsible + Add context */}
        <div
          className="mt-4 border-t pt-3"
          style={{ borderColor: "var(--border-subtle)" }}
        >
          <button
            type="button"
            onClick={() => setContextOpen((prev) => !prev)}
            aria-expanded={contextOpen}
            className="flex items-center gap-1.5 text-[13px] font-medium transition-colors hover:opacity-90"
            style={{ color: "var(--text-secondary)" }}
          >
            {contextOpen ? (
              <ChevronDown className="h-3.5 w-3.5" />
            ) : (
              <ChevronRight className="h-3.5 w-3.5" />
            )}
            <Plus className="h-3.5 w-3.5" />
            <span>Add context</span>
            {contextItems.length > 0 && (
              <span
                className="font-mono ml-1 rounded px-1.5 py-0.5 text-[11px]"
                style={{
                  backgroundColor: "var(--bg-elevated)",
                  color: "var(--text-muted)",
                }}
              >
                {contextItems.length}
              </span>
            )}
          </button>

          {contextOpen && (
            <div className="mt-2.5 space-y-2">
              {contextItems.length > 0 && (
                <ul className="space-y-1.5">
                  {contextItems.map((item, idx) => (
                    <li
                      key={`${idx}-${item.slice(0, 16)}`}
                      className="flex items-start justify-between gap-2 rounded-lg border px-2.5 py-1.5 text-[13px]"
                      style={{
                        backgroundColor: "var(--bg-elevated)",
                        borderColor: "var(--border-subtle)",
                        color: "var(--text-secondary)",
                      }}
                    >
                      <span className="min-w-0 flex-1 break-words whitespace-pre-wrap">
                        {item}
                      </span>
                      <button
                        type="button"
                        onClick={() => removeContextEntry(idx)}
                        aria-label="Remove context entry"
                        className="shrink-0 rounded p-0.5 hover:bg-[var(--bg-hover)]"
                        style={{ color: "var(--text-muted)" }}
                      >
                        <X className="h-3.5 w-3.5" />
                      </button>
                    </li>
                  ))}
                </ul>
              )}

              <div className="flex gap-2">
                <input
                  type="text"
                  value={draftContext}
                  onChange={(e) => setDraftContext(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") {
                      e.preventDefault();
                      addContextEntry();
                    }
                  }}
                  placeholder="Paste domain context, constraints, or sample data..."
                  aria-label="Context input"
                  className="min-w-0 flex-1 rounded-lg border px-2.5 py-1.5 text-[13px] outline-none placeholder:text-[var(--text-muted)]"
                  style={{
                    backgroundColor: "var(--bg-app)",
                    borderColor: "var(--border-subtle)",
                    color: "var(--text-primary)",
                  }}
                />
                <button
                  type="button"
                  onClick={addContextEntry}
                  disabled={!draftContext.trim()}
                  className="rounded-lg border px-3 py-1.5 text-[13px] font-medium transition-colors hover:bg-[var(--bg-hover)] disabled:opacity-45"
                  style={{
                    borderColor: "var(--border-subtle)",
                    color: "var(--text-primary)",
                  }}
                >
                  Add
                </button>
              </div>
            </div>
          )}
        </div>

        {/* Dynamic Optional details populated strictly from backend optional_clarifications */}
        {optionalClarifications.length > 0 && (
          <div
            className="mt-3 border-t pt-3"
            style={{ borderColor: "var(--border-subtle)" }}
          >
            <div className="mb-2 flex items-center justify-between">
              <span
                className="text-[12px] font-medium"
                style={{ color: "var(--text-secondary)" }}
              >
                Optional details
              </span>
              <span
                className="text-[11px]"
                style={{ color: "var(--text-muted)" }}
              >
                Non-blocking
              </span>
            </div>

            <div className="flex flex-wrap gap-1.5">
              {optionalClarifications.map((item) => {
                const isOpen = openChip === item;
                const hasValue = Boolean((clarificationDetails[item] ?? "").trim());
                return (
                  <button
                    key={item}
                    type="button"
                    onClick={() => setOpenChip(isOpen ? null : item)}
                    title={item}
                    aria-expanded={isOpen}
                    className="flex items-center gap-1 rounded-md border px-2 py-1 text-[12px] transition-colors hover:bg-[var(--bg-hover)]"
                    style={{
                      backgroundColor: hasValue
                        ? "var(--accent-tint)"
                        : "var(--bg-elevated)",
                      borderColor:
                        isOpen || hasValue
                          ? "var(--border-active)"
                          : "var(--border-subtle)",
                      color: hasValue
                        ? "var(--accent)"
                        : "var(--text-secondary)",
                    }}
                  >
                    <Plus className="h-3 w-3 shrink-0" />
                    <span>{formatClarificationChipLabel(item)}</span>
                  </button>
                );
              })}
            </div>

            {openChip && optionalClarifications.includes(openChip) && (
              <div
                ref={clarificationRef}
                className="mt-2.5 rounded-lg border p-2.5"
                style={{
                  backgroundColor: "var(--bg-elevated)",
                  borderColor: "var(--border-subtle)",
                }}
              >
                <p
                  className="mb-1.5 text-[12px]"
                  style={{ color: "var(--text-secondary)" }}
                >
                  {openChip}
                </p>
                <input
                  type="text"
                  autoFocus
                  value={clarificationDetails[openChip] ?? ""}
                  onChange={(e) =>
                    onClarificationDetailChange(openChip, e.target.value)
                  }
                  placeholder="Enter optional specification for the next run..."
                  aria-label={`Optional detail for ${formatClarificationChipLabel(openChip)}`}
                  className="w-full rounded-md border px-2.5 py-1.5 text-[13px] outline-none placeholder:text-[var(--text-muted)]"
                  style={{
                    backgroundColor: "var(--bg-app)",
                    borderColor: "var(--border-subtle)",
                    color: "var(--text-primary)",
                  }}
                />
              </div>
            )}
          </div>
        )}
      </div>

      {/* Primary Action Footer */}
      <div
        className="shrink-0 border-t p-3.5"
        style={{ borderColor: "var(--border-subtle)" }}
      >
        {isLoading ? (
          <div className="flex items-center gap-2">
            <div
              className="flex h-[46px] flex-1 items-center justify-between rounded-[9px] border px-4 text-[14px] font-medium"
              style={{
                backgroundColor: "var(--bg-elevated)",
                borderColor: "var(--border-active)",
                color: "var(--text-primary)",
              }}
            >
              <span className="flex items-center gap-2">
                <Loader2
                  className="h-4 w-4 animate-spin"
                  style={{ color: "var(--accent)" }}
                />
                <span>Engineering your prompt...</span>
              </span>
              <span
                className="font-mono text-[12px]"
                style={{ color: "var(--text-secondary)" }}
              >
                {elapsedSeconds.toFixed(1)}s
              </span>
            </div>
            <button
              type="button"
              onClick={onCancel}
              className="h-[46px] rounded-[9px] border px-4 text-[13px] font-medium transition-colors hover:bg-[var(--bg-hover)]"
              style={{
                borderColor: "var(--border-active)",
                color: "var(--text-secondary)",
              }}
            >
              Cancel
            </button>
          </div>
        ) : (
          <button
            type="button"
            onClick={onSubmit}
            disabled={!prompt.trim()}
            title={
              mode === "smart"
                ? "Analyze intent and construct engineered prompt (Ctrl+Enter)"
                : "Construct local deterministic prompt (Ctrl+Enter)"
            }
            className="flex h-[46px] w-full items-center justify-center gap-2 rounded-[9px] px-4 text-[14px] font-semibold transition-all active:scale-[0.995] disabled:cursor-not-allowed disabled:opacity-45"
            style={{
              backgroundColor: "var(--accent)",
              color: "var(--accent-ink)",
            }}
            onMouseEnter={(e) => {
              if (!e.currentTarget.disabled) {
                e.currentTarget.style.backgroundColor = "var(--accent-hover)";
              }
            }}
            onMouseLeave={(e) => {
              e.currentTarget.style.backgroundColor = "var(--accent)";
            }}
          >
            <span>Engineer prompt</span>
            <CornerDownLeft className="h-4 w-4" strokeWidth={2} />
          </button>
        )}
      </div>
    </section>
  );
}
