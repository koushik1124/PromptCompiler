import { useState } from "react";
import {
  AlertTriangle,
  ChevronDown,
  ChevronRight,
  CornerDownLeft,
  Loader2,
  Plus,
  X,
} from "lucide-react";
import { STARTER_EXAMPLES, type StarterExample } from "../data/examples";

interface EmptyWorkspaceProps {
  prompt: string;
  onPromptChange: (value: string) => void;
  contextItems: string[];
  onContextItemsChange: (items: string[]) => void;
  isLoading: boolean;
  elapsedSeconds: number;
  errorMessage: string | null;
  onSubmit: () => void;
  onCancel: () => void;
  onSelectExample: (example: StarterExample) => void;
}

export function EmptyWorkspace({
  prompt,
  onPromptChange,
  contextItems,
  onContextItemsChange,
  isLoading,
  elapsedSeconds,
  errorMessage,
  onSubmit,
  onCancel,
  onSelectExample,
}: EmptyWorkspaceProps) {
  const [contextOpen, setContextOpen] = useState(contextItems.length > 0);
  const [draftContext, setDraftContext] = useState("");

  const addContext = () => {
    const clean = draftContext.trim();
    if (!clean) return;
    if (!contextItems.includes(clean)) {
      onContextItemsChange([...contextItems, clean]);
    }
    setDraftContext("");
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
    <div className="flex flex-1 flex-col items-center justify-center overflow-y-auto px-4 py-8 md:px-8">
      <div className="w-full max-w-[740px]">
        <h2
          className="mb-6 text-center text-[24px] font-semibold tracking-[-0.02em] md:text-[28px]"
          style={{ color: "var(--text-primary)" }}
        >
          What would you like to achieve?
        </h2>

        {errorMessage && (
          <div
            role="alert"
            className="mb-4 flex items-start gap-2 rounded-lg border p-3 text-[13px]"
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

        <div
          className="rounded-[12px] border"
          style={{
            backgroundColor: "var(--bg-editor)",
            borderColor: "var(--border-subtle)",
          }}
        >
          <div className="p-4 md:p-5">
            <textarea
              value={prompt}
              onChange={(e) => onPromptChange(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder="Describe what you want the AI to accomplish..."
              aria-label="Prompt input"
              rows={5}
              className="min-h-[130px] w-full resize-none border-0 bg-transparent p-0 leading-[1.65] outline-none placeholder:text-[var(--text-muted)] focus:ring-0"
              style={{
                color: "var(--text-primary)",
                fontSize: "var(--editor-font-size)",
              }}
            />

            <div className="mt-3 flex items-center justify-between">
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

              <span
                className="font-mono text-[12px]"
                style={{ color: "var(--text-muted)" }}
              >
                {prompt.length.toLocaleString()} chars
              </span>
            </div>

            {contextOpen && (
              <div className="mt-3 space-y-2">
                {contextItems.map((item, idx) => (
                  <div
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
                      onClick={() =>
                        onContextItemsChange(
                          contextItems.filter((_, i) => i !== idx),
                        )
                      }
                      aria-label="Remove context entry"
                      className="rounded p-0.5 hover:bg-[var(--bg-hover)]"
                      style={{ color: "var(--text-muted)" }}
                    >
                      <X className="h-3.5 w-3.5" />
                    </button>
                  </div>
                ))}
                <div className="flex gap-2">
                  <input
                    type="text"
                    value={draftContext}
                    onChange={(e) => setDraftContext(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter") {
                        e.preventDefault();
                        addContext();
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
                    onClick={addContext}
                    disabled={!draftContext.trim()}
                    className="rounded-lg border px-3 py-1.5 text-[13px] font-medium hover:bg-[var(--bg-hover)] disabled:opacity-45"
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

          <div
            className="border-t p-3.5"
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
                  className="h-[46px] rounded-[9px] border px-4 text-[13px] font-medium hover:bg-[var(--bg-hover)]"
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
                className="flex h-[46px] w-full items-center justify-center gap-2 rounded-[9px] px-4 text-[14px] font-semibold transition-all active:scale-[0.995] disabled:cursor-not-allowed disabled:opacity-45"
                style={{
                  backgroundColor: "var(--accent)",
                  color: "var(--accent-ink)",
                }}
              >
                <span>Engineer prompt</span>
                <CornerDownLeft className="h-4 w-4" strokeWidth={2} />
              </button>
            )}
          </div>
        </div>

        {/* Starter Examples (populate only; never auto-execute) */}
        <div className="mt-5 flex flex-wrap justify-center gap-2">
          {STARTER_EXAMPLES.map((example) => (
            <button
              key={example.label}
              type="button"
              onClick={() => {
                setContextOpen(Boolean(example.context?.length));
                onSelectExample(example);
              }}
              className="rounded-lg border px-3 py-1.5 text-[13px] transition-colors hover:bg-[var(--bg-hover)]"
              style={{
                backgroundColor: "var(--bg-sidebar)",
                borderColor: "var(--border-subtle)",
                color: "var(--text-secondary)",
              }}
            >
              {example.label}
            </button>
          ))}
        </div>
      </div>
    </div>
  );
}
