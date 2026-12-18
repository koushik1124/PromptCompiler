import { useState } from "react";
import {
  Bookmark,
  BookOpen,
  Check,
  Clock,
  PanelLeftClose,
  PanelLeftOpen,
  Pencil,
  Plus,
  Settings,
  Trash2,
  User,
  X,
} from "lucide-react";
import type { HistoryItem } from "../types/api";

interface SidebarProps {
  collapsed: boolean;
  mobileOpen: boolean;
  onCloseMobile: () => void;
  onToggleCollapse: () => void;
  onNewPrompt: () => void;
  onOpenHistory: (savedOnly?: boolean) => void;
  onOpenTechniques: () => void;
  onOpenSettings: () => void;
  history: HistoryItem[];
  activeId: string | null;
  onSelectHistory: (item: HistoryItem) => void;
  onRenameHistory: (id: string, title: string) => void;
  onToggleBookmark: (id: string) => void;
  onDeleteHistory: (id: string) => void;
  displayName: string;
}

export function Sidebar({
  collapsed,
  mobileOpen,
  onCloseMobile,
  onToggleCollapse,
  onNewPrompt,
  onOpenHistory,
  onOpenTechniques,
  onOpenSettings,
  history,
  activeId,
  onSelectHistory,
  onRenameHistory,
  onToggleBookmark,
  onDeleteHistory,
  displayName,
}: SidebarProps) {
  const [editingId, setEditingId] = useState<string | null>(null);
  const [draftTitle, setDraftTitle] = useState("");

  const startRename = (item: HistoryItem) => {
    setEditingId(item.id);
    setDraftTitle(item.title);
  };

  const commitRename = (id: string) => {
    const cleaned = draftTitle.trim();
    if (cleaned) {
      onRenameHistory(id, cleaned);
    }
    setEditingId(null);
  };

  const recentItems = history.slice(0, 14);
  const savedCount = history.filter((item) => item.bookmarked).length;

  const content = (isMobileDrawer: boolean) => {
    const isCompact = !isMobileDrawer && collapsed;
    return (
      <div
        className="flex h-full flex-col select-none"
        style={{
          backgroundColor: "var(--bg-sidebar)",
          borderRight: "1px solid var(--border-subtle)",
        }}
      >
        {/* Top Wordmark + Collapse */}
        <div
          className={`flex h-[60px] shrink-0 items-center ${
            isCompact ? "justify-center px-2" : "justify-between px-4"
          }`}
        >
          {!isCompact && (
            <span
              className="text-[20px] font-semibold tracking-[-0.02em]"
              style={{ color: "var(--text-primary)" }}
            >
              PromptCompiler
            </span>
          )}
          {isMobileDrawer ? (
            <button
              type="button"
              onClick={onCloseMobile}
              aria-label="Close navigation drawer"
              className="rounded-lg p-1.5 transition-colors hover:bg-[var(--bg-hover)]"
              style={{ color: "var(--text-secondary)" }}
            >
              <X className="h-4 w-4" strokeWidth={1.75} />
            </button>
          ) : (
            <button
              type="button"
              onClick={onToggleCollapse}
              title={isCompact ? "Expand sidebar" : "Collapse sidebar"}
              aria-label={isCompact ? "Expand sidebar" : "Collapse sidebar"}
              className="rounded-lg p-1.5 transition-colors hover:bg-[var(--bg-hover)]"
              style={{ color: "var(--text-secondary)" }}
            >
              {isCompact ? (
                <PanelLeftOpen className="h-4 w-4" strokeWidth={1.75} />
              ) : (
                <PanelLeftClose className="h-4 w-4" strokeWidth={1.75} />
              )}
            </button>
          )}
        </div>

        {/* + New prompt */}
        <div className={isCompact ? "px-2 pb-3" : "px-3 pb-3"}>
          <button
            type="button"
            onClick={() => {
              onNewPrompt();
              if (isMobileDrawer) onCloseMobile();
            }}
            title="New prompt (Ctrl+K)"
            aria-label="New prompt"
            className={`flex w-full items-center rounded-lg border transition-colors hover:bg-[var(--bg-hover)] active:scale-[0.99] ${
              isCompact ? "justify-center py-2.5" : "justify-between px-3 py-2"
            }`}
            style={{
              borderColor: "var(--border-subtle)",
              backgroundColor: "var(--bg-editor)",
              color: "var(--text-primary)",
            }}
          >
            <span className="flex items-center gap-2 text-[14px] font-medium">
              <Plus className="h-4 w-4" strokeWidth={1.75} />
              {!isCompact && <span>New prompt</span>}
            </span>
            {!isCompact && (
              <kbd
                className="font-mono rounded border px-1.5 py-0.5 text-[11px]"
                style={{
                  borderColor: "var(--border-subtle)",
                  color: "var(--text-muted)",
                }}
              >
                Ctrl K
              </kbd>
            )}
          </button>
        </div>

        {/* Main navigation */}
        <nav
          aria-label="Workspace navigation"
          className={`flex flex-col gap-1 ${isCompact ? "px-2" : "px-3"}`}
        >
          <button
            type="button"
            onClick={() => {
              onOpenHistory(false);
              if (isMobileDrawer) onCloseMobile();
            }}
            title="History"
            className={`flex items-center rounded-lg text-[14px] transition-colors hover:bg-[var(--bg-hover)] ${
              isCompact ? "justify-center p-2.5" : "justify-between px-3 py-2"
            }`}
            style={{ color: "var(--text-secondary)" }}
          >
            <span className="flex items-center gap-2.5">
              <Clock className="h-4 w-4 shrink-0" strokeWidth={1.75} />
              {!isCompact && <span>History</span>}
            </span>
            {!isCompact && history.length > 0 && (
              <span
                className="font-mono text-[11px]"
                style={{ color: "var(--text-muted)" }}
              >
                {history.length}
              </span>
            )}
          </button>

          <button
            type="button"
            onClick={() => {
              onOpenHistory(true);
              if (isMobileDrawer) onCloseMobile();
            }}
            title="Saved prompts"
            className={`flex items-center rounded-lg text-[14px] transition-colors hover:bg-[var(--bg-hover)] ${
              isCompact ? "justify-center p-2.5" : "justify-between px-3 py-2"
            }`}
            style={{ color: "var(--text-secondary)" }}
          >
            <span className="flex items-center gap-2.5">
              <Bookmark className="h-4 w-4 shrink-0" strokeWidth={1.75} />
              {!isCompact && <span>Saved prompts</span>}
            </span>
            {!isCompact && savedCount > 0 && (
              <span
                className="font-mono text-[11px]"
                style={{ color: "var(--text-muted)" }}
              >
                {savedCount}
              </span>
            )}
          </button>

          <button
            type="button"
            onClick={() => {
              onOpenTechniques();
              if (isMobileDrawer) onCloseMobile();
            }}
            title="Techniques"
            className={`flex items-center rounded-lg text-[14px] transition-colors hover:bg-[var(--bg-hover)] ${
              isCompact ? "justify-center p-2.5" : "gap-2.5 px-3 py-2"
            }`}
            style={{ color: "var(--text-secondary)" }}
          >
            <BookOpen className="h-4 w-4 shrink-0" strokeWidth={1.75} />
            {!isCompact && <span>Techniques</span>}
          </button>
        </nav>

        {/* RECENT Section */}
        <div className="mt-5 flex min-h-0 flex-1 flex-col overflow-hidden">
          {!isCompact && (
            <div className="px-4 pb-2">
              <span
                className="text-[11px] font-semibold tracking-[0.08em] uppercase"
                style={{ color: "var(--text-muted)" }}
              >
                Recent
              </span>
            </div>
          )}

          <div
            className={`flex-1 overflow-y-auto ${isCompact ? "px-2" : "px-2.5"}`}
          >
            {!isCompact && recentItems.length === 0 && (
              <p
                className="px-2 py-2 text-[12px] leading-relaxed"
                style={{ color: "var(--text-muted)" }}
              >
                Engineered prompts will appear here locally.
              </p>
            )}

            {!isCompact && (
              <ul className="space-y-0.5">
                {recentItems.map((item) => {
                  const isActive = item.id === activeId;
                  const isEditing = editingId === item.id;
                  return (
                    <li
                      key={item.id}
                      className="group relative flex items-center rounded-lg transition-colors"
                      style={{
                        backgroundColor: isActive
                          ? "var(--accent-tint)"
                          : "transparent",
                      }}
                    >
                      {isEditing ? (
                        <form
                          className="flex w-full items-center gap-1 px-2 py-1"
                          onSubmit={(e) => {
                            e.preventDefault();
                            commitRename(item.id);
                          }}
                        >
                          <input
                            type="text"
                            value={draftTitle}
                            onChange={(e) => setDraftTitle(e.target.value)}
                            onBlur={() => commitRename(item.id)}
                            onKeyDown={(e) => {
                              if (e.key === "Escape") {
                                setEditingId(null);
                              }
                            }}
                            autoFocus
                            className="w-full rounded border bg-transparent px-1.5 py-0.5 text-[13px]"
                            style={{
                              borderColor: "var(--accent)",
                              color: "var(--text-primary)",
                            }}
                          />
                          <button
                            type="submit"
                            aria-label="Save title"
                            className="rounded p-1 hover:bg-[var(--bg-hover)]"
                            style={{ color: "var(--accent)" }}
                          >
                            <Check className="h-3.5 w-3.5" />
                          </button>
                        </form>
                      ) : (
                        <>
                          <button
                            type="button"
                            onClick={() => {
                              onSelectHistory(item);
                              if (isMobileDrawer) onCloseMobile();
                            }}
                            title={item.originalPrompt}
                            className="min-w-0 flex-1 truncate px-2.5 py-1.5 text-left text-[13px] transition-colors"
                            style={{
                              color: isActive
                                ? "var(--accent)"
                                : "var(--text-secondary)",
                              fontWeight: isActive ? 500 : 400,
                            }}
                          >
                            {item.title}
                          </button>
                          <div className="flex shrink-0 items-center gap-0.5 pr-1 opacity-0 transition-opacity group-focus-within:opacity-100 group-hover:opacity-100">
                            <button
                              type="button"
                              onClick={() => startRename(item)}
                              title="Rename prompt"
                              aria-label={`Rename ${item.title}`}
                              className="rounded p-1 hover:bg-[var(--bg-hover)]"
                              style={{ color: "var(--text-muted)" }}
                            >
                              <Pencil className="h-3 w-3" />
                            </button>
                            <button
                              type="button"
                              onClick={() => onToggleBookmark(item.id)}
                              title={
                                item.bookmarked
                                  ? "Remove bookmark"
                                  : "Save prompt"
                              }
                              aria-label={
                                item.bookmarked
                                  ? `Unsave ${item.title}`
                                  : `Save ${item.title}`
                              }
                              className="rounded p-1 hover:bg-[var(--bg-hover)]"
                              style={{
                                color: item.bookmarked
                                  ? "var(--accent)"
                                  : "var(--text-muted)",
                              }}
                            >
                              <Bookmark
                                className="h-3 w-3"
                                fill={item.bookmarked ? "currentColor" : "none"}
                              />
                            </button>
                            <button
                              type="button"
                              onClick={() => onDeleteHistory(item.id)}
                              title="Delete from history"
                              aria-label={`Delete ${item.title}`}
                              className="rounded p-1 hover:bg-[var(--bg-hover)]"
                              style={{ color: "var(--text-muted)" }}
                            >
                              <Trash2 className="h-3 w-3" />
                            </button>
                          </div>
                        </>
                      )}
                    </li>
                  );
                })}
              </ul>
            )}
          </div>
        </div>

        {/* Bottom Settings + Workspace Identity */}
        <div
          className={`shrink-0 border-t ${isCompact ? "p-2" : "p-3"}`}
          style={{ borderColor: "var(--border-subtle)" }}
        >
          <button
            type="button"
            onClick={() => {
              onOpenSettings();
              if (isMobileDrawer) onCloseMobile();
            }}
            title="Settings"
            className={`mb-1 flex w-full items-center rounded-lg text-[14px] transition-colors hover:bg-[var(--bg-hover)] ${
              isCompact ? "justify-center p-2" : "gap-2.5 px-2.5 py-2"
            }`}
            style={{ color: "var(--text-secondary)" }}
          >
            <Settings className="h-4 w-4 shrink-0" strokeWidth={1.75} />
            {!isCompact && <span>Settings</span>}
          </button>

          <button
            type="button"
            onClick={() => {
              onOpenSettings();
              if (isMobileDrawer) onCloseMobile();
            }}
            title={displayName}
            className={`flex w-full items-center rounded-lg transition-colors hover:bg-[var(--bg-hover)] ${
              isCompact ? "justify-center p-2" : "gap-2.5 px-2.5 py-1.5"
            }`}
          >
            <span
              className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full border text-[12px]"
              style={{
                borderColor: "var(--border-active)",
                backgroundColor: "var(--bg-elevated)",
                color: "var(--accent)",
              }}
            >
              <User className="h-3.5 w-3.5" strokeWidth={1.75} />
            </span>
            {!isCompact && (
              <span
                className="truncate text-[13px] font-medium"
                style={{ color: "var(--text-primary)" }}
              >
                {displayName}
              </span>
            )}
          </button>
        </div>
      </div>
    );
  };

  return (
    <>
      {/* Desktop persistent sidebar */}
      <aside
        className="hidden h-full shrink-0 transition-[width] duration-200 ease-out lg:block"
        style={{ width: collapsed ? 64 : 252 }}
      >
        {content(false)}
      </aside>

      {/* Mobile / Tablet slide-over drawer */}
      {mobileOpen && (
        <div
          className="fixed inset-0 z-50 flex lg:hidden"
          role="dialog"
          aria-modal="true"
          aria-label="Navigation menu"
        >
          <div
            className="fixed inset-0 bg-black/60"
            onClick={onCloseMobile}
            aria-hidden="true"
          />
          <div className="relative z-10 h-full w-[260px]">
            {content(true)}
          </div>
        </div>
      )}
    </>
  );
}
