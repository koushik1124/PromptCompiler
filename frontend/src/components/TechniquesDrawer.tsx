import * as Dialog from "@radix-ui/react-dialog";
import { ArrowUpRight, Search, X } from "lucide-react";
import { useMemo, useState } from "react";
import { TECHNIQUE_UI_META } from "../data/examples";
import type { TechniqueDefinition } from "../types/api";

interface TechniquesDrawerProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  techniques: TechniqueDefinition[];
  onLoadExample: (prompt: string) => void;
}

export function TechniquesDrawer({
  open,
  onOpenChange,
  techniques,
  onLoadExample,
}: TechniquesDrawerProps) {
  const [query, setQuery] = useState("");

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return techniques;
    return techniques.filter((t) => {
      const ui = TECHNIQUE_UI_META[t.id];
      return (
        t.name.toLowerCase().includes(q) ||
        t.methodology_description.toLowerCase().includes(q) ||
        (ui?.whenToUse.toLowerCase().includes(q) ?? false)
      );
    });
  }, [techniques, query]);

  return (
    <Dialog.Root open={open} onOpenChange={onOpenChange}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-50 bg-black/60" />
        <Dialog.Content
          aria-describedby={undefined}
          className="fixed top-0 right-0 z-50 flex h-full w-[min(94vw,540px)] flex-col border-l shadow-2xl"
          style={{
            backgroundColor: "var(--bg-editor)",
            borderColor: "var(--border-active)",
          }}
        >
          <div
            className="flex items-center justify-between border-b px-5 py-4"
            style={{ borderColor: "var(--border-subtle)" }}
          >
            <div>
              <Dialog.Title
                className="text-[16px] font-semibold"
                style={{ color: "var(--text-primary)" }}
              >
                Technique library
              </Dialog.Title>
              <p className="text-[12px]" style={{ color: "var(--text-muted)" }}>
                All nine registered prompting methodologies
              </p>
            </div>
            <Dialog.Close asChild>
              <button
                type="button"
                aria-label="Close technique library"
                className="rounded-lg p-1.5 hover:bg-[var(--bg-hover)]"
                style={{ color: "var(--text-secondary)" }}
              >
                <X className="h-4 w-4" />
              </button>
            </Dialog.Close>
          </div>

          <div
            className="border-b px-5 py-3"
            style={{ borderColor: "var(--border-subtle)" }}
          >
            <div
              className="flex items-center gap-2 rounded-lg border px-2.5 py-1.5"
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
                placeholder="Search prompting methodologies..."
                aria-label="Search prompting methodologies"
                className="w-full bg-transparent text-[13px] outline-none placeholder:text-[var(--text-muted)]"
                style={{ color: "var(--text-primary)" }}
              />
            </div>
          </div>

          <div className="min-h-0 flex-1 space-y-3 overflow-y-auto p-5">
            {filtered.map((tech) => {
              const ui = TECHNIQUE_UI_META[tech.id];
              const isMulti =
                tech.execution_kind === "multi_stage_methodology";
              const callsRange =
                tech.estimated_calls_min === tech.estimated_calls_max
                  ? `${tech.estimated_calls_min} call`
                  : `${tech.estimated_calls_min}–${tech.estimated_calls_max} calls`;
              return (
                <article
                  key={tech.id}
                  className="rounded-[10px] border p-4"
                  style={{
                    backgroundColor: "var(--bg-elevated)",
                    borderColor: "var(--border-subtle)",
                  }}
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <h3
                      className="text-[15px] font-semibold"
                      style={{ color: "var(--text-primary)" }}
                    >
                      {ui?.displayName ?? tech.name}
                    </h3>
                    <div className="flex items-center gap-1.5">
                      <span
                        className="font-mono rounded border px-1.5 py-0.5 text-[11px]"
                        style={{
                          borderColor: "var(--border-subtle)",
                          color: "var(--text-muted)",
                        }}
                      >
                        {isMulti ? "multi-stage" : "single-prompt"} · {callsRange}
                      </span>
                    </div>
                  </div>

                  <p
                    className="mt-2 text-[13px] leading-relaxed"
                    style={{ color: "var(--text-secondary)" }}
                  >
                    {tech.methodology_description}
                  </p>

                  {ui?.whenToUse && (
                    <p
                      className="mt-2 text-[12px] leading-relaxed"
                      style={{ color: "var(--text-muted)" }}
                    >
                      <strong style={{ color: "var(--text-secondary)" }}>
                        When to use:{" "}
                      </strong>
                      {ui.whenToUse}
                    </p>
                  )}

                  {tech.known_limitations.length > 0 && (
                    <p
                      className="mt-1.5 text-[12px]"
                      style={{ color: "var(--text-muted)" }}
                    >
                      <strong style={{ color: "var(--text-secondary)" }}>
                        Limitation:{" "}
                      </strong>
                      {tech.known_limitations[0]}
                    </p>
                  )}

                  {ui?.example && (
                    <div
                      className="mt-3 flex items-center justify-between gap-2 rounded-lg border px-3 py-2"
                      style={{
                        backgroundColor: "var(--bg-app)",
                        borderColor: "var(--border-subtle)",
                      }}
                    >
                      <span
                        className="line-clamp-2 text-[12px]"
                        style={{ color: "var(--text-secondary)" }}
                      >
                        “{ui.example}”
                      </span>
                      <button
                        type="button"
                        onClick={() => {
                          onLoadExample(ui.example);
                          onOpenChange(false);
                        }}
                        className="flex shrink-0 items-center gap-1 rounded-md px-2.5 py-1 text-[12px] font-medium transition-colors hover:bg-[var(--bg-hover)]"
                        style={{ color: "var(--accent)" }}
                      >
                        <span>Load example</span>
                        <ArrowUpRight className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  )}
                </article>
              );
            })}
          </div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
