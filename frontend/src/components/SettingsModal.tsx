import * as Dialog from "@radix-ui/react-dialog";
import { X } from "lucide-react";
import type { EditorFontSize, ThemeMode, UserSettings } from "../types/api";

interface SettingsModalProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  settings: UserSettings;
  onUpdateSettings: (next: UserSettings) => void;
}

export function SettingsModal({
  open,
  onOpenChange,
  settings,
  onUpdateSettings,
}: SettingsModalProps) {
  return (
    <Dialog.Root open={open} onOpenChange={onOpenChange}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-50 bg-black/65" />
        <Dialog.Content
          aria-describedby={undefined}
          className="fixed top-1/2 left-1/2 z-50 w-[min(92vw,460px)] -translate-x-1/2 -translate-y-1/2 rounded-[12px] border shadow-2xl"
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
              Workspace settings
            </Dialog.Title>
            <Dialog.Close asChild>
              <button
                type="button"
                aria-label="Close settings dialog"
                className="rounded-lg p-1.5 hover:bg-[var(--bg-hover)]"
                style={{ color: "var(--text-secondary)" }}
              >
                <X className="h-4 w-4" />
              </button>
            </Dialog.Close>
          </div>

          <div className="space-y-4 p-5 text-[13px]">
            {/* Workspace Display Name */}
            <div>
              <label
                htmlFor="settings-display-name"
                className="mb-1.5 block font-medium"
                style={{ color: "var(--text-primary)" }}
              >
                Workspace display name
              </label>
              <input
                id="settings-display-name"
                type="text"
                value={settings.displayName}
                onChange={(e) =>
                  onUpdateSettings({
                    ...settings,
                    displayName: e.target.value,
                  })
                }
                placeholder="Personal Workspace"
                maxLength={48}
                className="w-full rounded-lg border px-3 py-2 outline-none"
                style={{
                  backgroundColor: "var(--bg-app)",
                  borderColor: "var(--border-subtle)",
                  color: "var(--text-primary)",
                }}
              />
            </div>

            {/* Appearance */}
            <div>
              <span
                className="mb-1.5 block font-medium"
                style={{ color: "var(--text-primary)" }}
              >
                Appearance
              </span>
              <div className="grid grid-cols-3 gap-2">
                {(["dark", "light", "system"] as ThemeMode[]).map((theme) => (
                  <button
                    key={theme}
                    type="button"
                    onClick={() => onUpdateSettings({ ...settings, theme })}
                    aria-pressed={settings.theme === theme}
                    className="rounded-lg border px-3 py-2 capitalize transition-colors"
                    style={{
                      backgroundColor:
                        settings.theme === theme
                          ? "var(--accent-tint)"
                          : "var(--bg-app)",
                      borderColor:
                        settings.theme === theme
                          ? "var(--accent)"
                          : "var(--border-subtle)",
                      color:
                        settings.theme === theme
                          ? "var(--accent)"
                          : "var(--text-secondary)",
                    }}
                  >
                    {theme}
                  </button>
                ))}
              </div>
            </div>

            {/* Default Engineering Mode */}
            <div>
              <span
                className="mb-1.5 block font-medium"
                style={{ color: "var(--text-primary)" }}
              >
                Default engineering mode
              </span>
              <div className="grid grid-cols-2 gap-2">
                {(["smart", "instant"] as const).map((m) => (
                  <button
                    key={m}
                    type="button"
                    onClick={() =>
                      onUpdateSettings({ ...settings, defaultMode: m })
                    }
                    aria-pressed={settings.defaultMode === m}
                    className="rounded-lg border px-3 py-2 text-left transition-colors"
                    style={{
                      backgroundColor:
                        settings.defaultMode === m
                          ? "var(--accent-tint)"
                          : "var(--bg-app)",
                      borderColor:
                        settings.defaultMode === m
                          ? "var(--accent)"
                          : "var(--border-subtle)",
                      color:
                        settings.defaultMode === m
                          ? "var(--accent)"
                          : "var(--text-secondary)",
                    }}
                  >
                    <div className="font-medium capitalize">{m}</div>
                    <div
                      className="text-[11px]"
                      style={{ color: "var(--text-muted)" }}
                    >
                      {m === "smart"
                        ? "AI intent + construction"
                        : "Local 0 model calls"}
                    </div>
                  </button>
                ))}
              </div>
            </div>

            {/* Editor Font Size */}
            <div>
              <span
                className="mb-1.5 block font-medium"
                style={{ color: "var(--text-primary)" }}
              >
                Editor font size
              </span>
              <div className="grid grid-cols-3 gap-2">
                {(["14px", "15px", "16px"] as EditorFontSize[]).map((size) => (
                  <button
                    key={size}
                    type="button"
                    onClick={() =>
                      onUpdateSettings({ ...settings, fontSize: size })
                    }
                    aria-pressed={settings.fontSize === size}
                    className="font-mono rounded-lg border px-3 py-1.5 transition-colors"
                    style={{
                      backgroundColor:
                        settings.fontSize === size
                          ? "var(--accent-tint)"
                          : "var(--bg-app)",
                      borderColor:
                        settings.fontSize === size
                          ? "var(--accent)"
                          : "var(--border-subtle)",
                      color:
                        settings.fontSize === size
                          ? "var(--accent)"
                          : "var(--text-secondary)",
                    }}
                  >
                    {size}
                  </button>
                ))}
              </div>
            </div>

            {/* Optional Allowlisted Model Override */}
            <div>
              <label
                htmlFor="settings-custom-model"
                className="mb-1.5 block font-medium"
                style={{ color: "var(--text-primary)" }}
              >
                Model override (optional)
              </label>
              <input
                id="settings-custom-model"
                type="text"
                value={settings.customModel}
                onChange={(e) =>
                  onUpdateSettings({
                    ...settings,
                    customModel: e.target.value,
                  })
                }
                placeholder="Leave blank for server default"
                className="font-mono w-full rounded-lg border px-3 py-2 text-[12px] outline-none"
                style={{
                  backgroundColor: "var(--bg-app)",
                  borderColor: "var(--border-subtle)",
                  color: "var(--text-primary)",
                }}
              />
              <p
                className="mt-1 text-[11px]"
                style={{ color: "var(--text-muted)" }}
              >
                Must match a model permitted by the backend configuration.
              </p>
            </div>

            {/* Local History Preference */}
            <label className="flex cursor-pointer items-center justify-between gap-3 rounded-lg border p-3"
              style={{
                backgroundColor: "var(--bg-app)",
                borderColor: "var(--border-subtle)",
              }}
            >
              <div>
                <div
                  className="font-medium"
                  style={{ color: "var(--text-primary)" }}
                >
                  Save prompt history locally
                </div>
                <div
                  className="text-[11px]"
                  style={{ color: "var(--text-muted)" }}
                >
                  Stores recent and bookmarked prompts in browser LocalStorage only.
                </div>
              </div>
              <input
                type="checkbox"
                checked={settings.historyEnabled}
                onChange={(e) =>
                  onUpdateSettings({
                    ...settings,
                    historyEnabled: e.target.checked,
                  })
                }
                className="h-4 w-4 accent-[var(--accent)]"
              />
            </label>
          </div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
