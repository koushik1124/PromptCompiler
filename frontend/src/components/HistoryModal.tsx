import * as Dialog from "@radix-ui/react-dialog";
import { Bookmark, Check, Pencil, Search, Trash2, X } from "lucide-react";
import { useMemo, useState } from "react";
import { formatTechniqueName } from "../data/examples";
import type { HistoryItem } from "../types/api";

interface HistoryModalProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  initialSavedOnly: boolean;
  history: HistoryItem[];
  activeId: string | null;
  onSelect: (item: HistoryItem) => void;
  onRename: (id: string, title: string) => void;
  onToggleBookmark: (id: string) => void;
  onDelete: (id: string) => void;
  onClearAll: () => void;
}

export function HistoryModal({
  open,
  onOpenChange,
  initialSavedOnly,
  history,
  activeId,
  onSelect,
  onRename,
  onToggleBookmark,
  onDelete,
  onClearAll,
}: HistoryModalProps) {
  const [query, setQuery] = useState("");
  const [savedOnly, setSavedOnly] = useState(initialSavedOnly);
  const [confirmClear, setConfirmClear] = useState(false);
  const [editingId, setEditingId] = useState<string | null>(null);
  const [draftTitle, setDraftTitle] = useState("");

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return history.filter((item) => {
      if (savedOnly && !item.bookmarked) return false;
      if (!q) return true;
      return (
        item.title.toLowerCase().includes(q) ||
        item.originalPrompt.toLowerCase().includes(q)
      );
    });
  }, [history, query, savedOnly]);

  return (
    <Dialog.Root
      open={open}
      onOpenChange={(next) => {
        if (next) {
          setSavedOnly(initialSavedOnly);
          setConfirmClear(false);
        }
        onOpenChange(next);
      }}
    >
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-50 bg-black/65" />
        <Dialog.Content
          aria-describedby={undefined}
          className="fixed top-1/2 left-1/2 z-50 flex max-h-[82vh] w-[min(94vw,680px)] -translate-x-1/2 -translate-y-1/2 flex-col rounded-[12px] border shadow-2xl"
          style={{
            backgroundColor: "var(--bg-editor)",
            borderColor: "var(--border-active)",
          }}
        >
          <div
            className="flex items-center justify-between border-b px-5 py-3.5"
            style={{ borderColor: "var(--border-subtle)" }}
          >
            <Dialog.Title
              className="text-[16px] font-semibold"
              style={{ color: "var(--text-primary)" }}
            >
              {savedOnly ? "Saved prompts" : "Prompt history"}
            </Dialog.Title>
            <Dialog.Close asChild>
              <button
                type="button"
                aria-label="Close history dialog"
                className="rounded-lg p-1.5 hover:bg-[var(--bg-hover)]"
                style={{ color: "var(--text-secondary)" }}
              >
                <X className="h-4 w-4" />
              </button>
            </Dialog.Close>
          </div>

          <div
            className="flex flex-wrap items-center justify-between gap-2 border-b px-5 py-3"
            style={{ borderColor: "var(--border-subtle)" }}
          >
            <div className="flex min-w-[200px] flex-1 items-center gap-2 rounded-lg border px-2.5 py-1.5"
              style={{
                backgroundColor: "var(--bg-app)",
                borderColor: "var(--border-subtle)",
              }}
            >
              <Search className="h-3.5 w-3.5" style={{ color: "var(--text-muted)" }} />
              <input
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Search history..."
                aria-label="Search history"
                className="w-full bg-transparent text-[13px] outline-none placeholder:text-[var(--text-muted)]"
                style={{ color: "var(--text-primary)" }}
              />
            </div>

            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => setSavedOnly(false)}
                className="rounded-md px-2.5 py-1 text-[12px] font-medium"
                style={{
                  backgroundColor: !savedOnly
                    ? "var(--accent-tint)"
                    : "transparent",
                  color: !savedOnly ? "var(--accent)" : "var(--text-muted)",
                }}
              >
                All ({history.length})
              </button>
              <button
                type="button"
                onClick={() => setSavedOnly(true)}
                className="rounded-md px-2.5 py-1 text-[12px] font-medium"
                style={{
                  backgroundColor: savedOnly
                    ? "var(--accent-tint)"
                    : "transparent",
                  color: savedOnly ? "var(--accent)" : "var(--text-muted)",
                }}
              >
                Saved ({history.filter((i) => i.bookmarked).length})
              </button>
            </div>
          </div>

          <div className="min-h-0 flex-1 overflow-y-auto p-4">
            {filtered.length === 0 ? (
              <p
                className="py-10 text-center text-[14px]"
                style={{ color: "var(--text-muted)" }}
              >
                {savedOnly
                  ? "No saved prompts match your search."
                  : "No prompt history stored yet."}
              </p>
            ) : (
              <ul className="space-y-2">
                {filtered.map((item) => {
                  const isActive = item.id === activeId;
                  return (
                    <li
                      key={item.id}
                      className="rounded-lg border p-3 transition-colors"
                      style={{
                        backgroundColor: isActive
                          ? "var(--accent-tint)"
                          : "var(--bg-elevated)",
                        borderColor: isActive
                          ? "var(--border-active)"
                          : "var(--border-subtle)",
                      }}
                    >
                      <div className="flex items-start justify-between gap-2">
                        {editingId === item.id ? (
                          <form
                            className="flex flex-1 items-center gap-1.5"
                            onSubmit={(e) => {
                              e.preventDefault();
                              if (draftTitle.trim()) {
                                onRename(item.id, draftTitle.trim());
                              }
                              setEditingId(null);
                            }}
                          >
                            <input
                              type="text"
                              value={draftTitle}
                              onChange={(e) => setDraftTitle(e.target.value)}
                              autoFocus
                              className="flex-1 rounded border bg-transparent px-2 py-1 text-[13px]"
                              style={{
                                borderColor: "var(--accent)",
                                color: "var(--text-primary)",
                              }}
                            />
                            <button
                              type="submit"
                              aria-label="Save rename"
                              className="rounded p-1 hover:bg-[var(--bg-hover)]"
                              style={{ color: "var(--accent)" }}
                            >
                              <Check className="h-3.5 w-3.5" />
                            </button>
                          </form>
                        ) : (
                          <button
                            type="button"
                            onClick={() => {
                              onSelect(item);
                              onOpenChange(false);
                            }}
                            className="min-w-0 flex-1 text-left"
                          >
                            <div
                              className="truncate text-[14px] font-medium"
                              style={{ color: "var(--text-primary)" }}
                            >
                              {item.title}
                            </div>
                            <p
                              className="mt-1 line-clamp-2 text-[12px]"
                              style={{ color: "var(--text-secondary)" }}
                            >
                              {item.originalPrompt}
                            </p>
                          </button>
                        )}

                        <div className="flex shrink-0 items-center gap-1">
                          <button
                            type="button"
                            onClick={() => {
                              setEditingId(item.id);
                              setDraftTitle(item.title);
                            }}
                            aria-label={`Rename ${item.title}`}
                            className="rounded p-1.5 hover:bg-[var(--bg-hover)]"
                            style={{ color: "var(--text-muted)" }}
                          >
                            <Pencil className="h-3.5 w-3.5" />
                          </button>
                          <button
                            type="button"
                            onClick={() => onToggleBookmark(item.id)}
                            aria-label={
                              item.bookmarked
                                ? `Unsave ${item.title}`
                                : `Save ${item.title}`
                            }
                            className="rounded p-1.5 hover:bg-[var(--bg-hover)]"
                            style={{
                              color: item.bookmarked
                                ? "var(--accent)"
                                : "var(--text-muted)",
                            }}
                          >
                            <Bookmark
                              className="h-3.5 w-3.5"
                              fill={item.bookmarked ? "currentColor" : "none"}
                            />
                          </button>
                          <button
                            type="button"
                            onClick={() => onDelete(item.id)}
                            aria-label={`Delete ${item.title}`}
                            className="rounded p-1.5 hover:bg-[var(--bg-hover)]"
                            style={{ color: "var(--text-muted)" }}
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                          </button>
                        </div>
                      </div>

                      <div
                        className="mt-2 flex flex-wrap items-center gap-2 text-[11px]"
                        style={{ color: "var(--text-muted)" }}
                      >
                        <span className="font-mono">
                          {new Date(item.updatedAt).toLocaleString()}
                        </span>
                        {item.response?.selected_techniques.map((t) => (
                          <span
                            key={t}
                            className="rounded px-1.5 py-0.5"
                            style={{
                              backgroundColor: "var(--bg-hover)",
                              color: "var(--text-secondary)",
                            }}
                          >
                            {formatTechniqueName(t)}
                          </span>
                        ))}
                      </div>
                    </li>
                  );
                })}
              </ul>
            )}
          </div>

          {history.length > 0 && (
            <div
              className="flex items-center justify-between border-t px-5 py-3"
              style={{ borderColor: "var(--border-subtle)" }}
            >
              {confirmClear ? (
                <div className="flex w-full items-center justify-between gap-2">
                  <span
                    className="text-[13px]"
                    style={{ color: "var(--error)" }}
                  >
                    Clear all local prompt history?
                  </span>
                  <div className="flex gap-2">
                    <button
                      type="button"
                      onClick={() => setConfirmClear(false)}
                      className="rounded-lg border px-3 py-1 text-[12px]"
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
                        onClearAll();
                        setConfirmClear(false);
                      }}
                      className="rounded-lg px-3 py-1 text-[12px] font-semibold"
                      style={{
                        backgroundColor: "var(--error)",
                        color: "#ffffff",
                      }}
                    >
                      Confirm clear
                    </button>
                  </div>
                </div>
              ) : (
                <button
                  type="button"
                  onClick={() => setConfirmClear(true)}
                  className="text-[12px] hover:underline"
                  style={{ color: "var(--error)" }}
                >
                  Clear history
                </button>
              )}
            </div>
          )}
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
