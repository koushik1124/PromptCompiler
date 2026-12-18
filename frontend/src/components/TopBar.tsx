import { Bookmark, Cpu, Menu, Sparkles, Zap } from "lucide-react";

interface TopBarProps {
  title: string;
  isUnsavedDraft: boolean;
  mode: "instant" | "smart";
  onModeChange: (mode: "instant" | "smart") => void;
  configuredModel: string | null;
  customModel: string;
  onCustomModelChange: (value: string) => void;
  bookmarked: boolean;
  canBookmark: boolean;
  onToggleBookmark: () => void;
  onOpenMobileMenu: () => void;
  backendReachable: boolean | null;
}

export function TopBar({
  title,
  isUnsavedDraft,
  mode,
  onModeChange,
  configuredModel,
  customModel,
  onCustomModelChange,
  bookmarked,
  canBookmark,
  onToggleBookmark,
  onOpenMobileMenu,
  backendReachable,
}: TopBarProps) {
  const effectiveModelLabel =
    mode === "instant"
      ? "Local (0 model calls)"
      : customModel.trim() || configuredModel || "Server configured model";

  return (
    <header
      className="flex h-[58px] shrink-0 items-center justify-between gap-3 border-b px-4 md:px-6"
      style={{
        backgroundColor: "var(--bg-app)",
        borderColor: "var(--border-subtle)",
      }}
    >
      {/* Left: Mobile drawer trigger + Workspace / Current prompt title */}
      <div className="flex min-w-0 items-center gap-2.5">
        <button
          type="button"
          onClick={onOpenMobileMenu}
          aria-label="Open navigation menu"
          className="rounded-lg p-1.5 transition-colors hover:bg-[var(--bg-hover)] lg:hidden"
          style={{ color: "var(--text-secondary)" }}
        >
          <Menu className="h-4 w-4" strokeWidth={1.75} />
        </button>

        <div className="flex min-w-0 items-center gap-2 text-[14px]">
          <span
            className="hidden sm:inline"
            style={{ color: "var(--text-muted)" }}
          >
            Workspace
          </span>
          <span
            className="hidden sm:inline"
            style={{ color: "var(--border-active)" }}
          >
            /
          </span>
          <h1
            className="truncate text-[14px] font-medium"
            style={{ color: "var(--text-primary)" }}
            title={title}
          >
            {title}
          </h1>
          {isUnsavedDraft && (
            <span
              className="hidden rounded px-1.5 py-0.5 text-[11px] font-medium sm:inline-block"
              style={{
                backgroundColor: "var(--bg-elevated)",
                border: "1px solid var(--border-subtle)",
                color: "var(--text-muted)",
              }}
            >
              Unsaved draft
            </span>
          )}
          {backendReachable === false && (
            <span
              className="hidden rounded-full px-2 py-0.5 text-[11px] font-medium md:inline-block"
              style={{
                backgroundColor: "var(--warning-tint)",
                color: "var(--warning)",
              }}
            >
              Backend offline
            </span>
          )}
        </div>
      </div>

      {/* Right: Instant/Smart segmented selector + Model badge + Bookmark */}
      <div className="flex shrink-0 items-center gap-2.5">
        {/* Segmented Mode Selector */}
        <div
          role="group"
          aria-label="Engineering mode"
          className="flex items-center rounded-lg border p-0.5"
          style={{
            backgroundColor: "var(--bg-sidebar)",
            borderColor: "var(--border-subtle)",
          }}
        >
          <button
            type="button"
            onClick={() => onModeChange("instant")}
            title="Local prompt engineering without model calls."
            aria-pressed={mode === "instant"}
            className="flex items-center gap-1.5 rounded-md px-2.5 py-1 text-[13px] font-medium transition-colors"
            style={{
              backgroundColor:
                mode === "instant" ? "var(--bg-elevated)" : "transparent",
              color:
                mode === "instant"
                  ? "var(--text-primary)"
                  : "var(--text-muted)",
              boxShadow:
                mode === "instant"
                  ? "inset 0 0 0 1px var(--border-active)"
                  : "none",
            }}
          >
            <Zap className="h-3.5 w-3.5" strokeWidth={1.75} />
            <span>Instant</span>
          </button>

          <button
            type="button"
            onClick={() => onModeChange("smart")}
            title="AI-assisted intent analysis and prompt construction."
            aria-pressed={mode === "smart"}
            className="flex items-center gap-1.5 rounded-md px-2.5 py-1 text-[13px] font-medium transition-colors"
            style={{
              backgroundColor:
                mode === "smart" ? "var(--accent-tint)" : "transparent",
              color:
                mode === "smart" ? "var(--accent)" : "var(--text-muted)",
              boxShadow:
                mode === "smart"
                  ? "inset 0 0 0 1px rgba(163, 173, 255, 0.35)"
                  : "none",
            }}
          >
            <Sparkles className="h-3.5 w-3.5" strokeWidth={1.75} />
            <span>Smart</span>
          </button>
        </div>

        {/* Readable model display (optional override field editable in Settings) */}
        <div
          className="hidden items-center gap-1.5 rounded-lg border px-2.5 py-1.5 md:flex"
          style={{
            backgroundColor: "var(--bg-sidebar)",
            borderColor: "var(--border-subtle)",
            color: "var(--text-secondary)",
          }}
          title={
            mode === "instant"
              ? "Instant mode uses deterministic rules locally (0 model calls)."
              : "Active LLM model configuration (override optional in Settings if allowlisted on backend)."
          }
        >
          <Cpu className="h-3.5 w-3.5 shrink-0" strokeWidth={1.75} />
          <span className="font-mono max-w-[168px] truncate text-[12px]">
            {effectiveModelLabel}
          </span>
          {customModel.trim() && mode === "smart" && (
            <button
              type="button"
              onClick={() => onCustomModelChange("")}
              title="Reset model override to server default"
              className="ml-0.5 text-[11px] hover:underline"
              style={{ color: "var(--text-muted)" }}
            >
              Reset
            </button>
          )}
        </div>

        {/* Bookmark button */}
        <button
          type="button"
          onClick={onToggleBookmark}
          disabled={!canBookmark}
          title={bookmarked ? "Remove bookmark" : "Bookmark prompt"}
          aria-label={bookmarked ? "Remove bookmark" : "Bookmark prompt"}
          className="rounded-lg border p-1.5 transition-colors hover:bg-[var(--bg-hover)] disabled:cursor-not-allowed disabled:opacity-45"
          style={{
            borderColor: bookmarked
              ? "var(--border-active)"
              : "var(--border-subtle)",
            backgroundColor: bookmarked
              ? "var(--accent-tint)"
              : "var(--bg-sidebar)",
            color: bookmarked ? "var(--accent)" : "var(--text-secondary)",
          }}
        >
          <Bookmark
            className="h-4 w-4"
            strokeWidth={1.75}
            fill={bookmarked ? "currentColor" : "none"}
          />
        </button>
      </div>
    </header>
  );
}
