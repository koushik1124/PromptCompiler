import { compatible } from "./api";
import type { HistoryItem, UserSettings } from "../types/api";

const HISTORY_KEY = "promptcompiler.history.v1";
const SETTINGS_KEY = "promptcompiler.settings.v1";
const PANEL_SPLIT_KEY = "promptcompiler.panelSplit.v1";
const SIDEBAR_COLLAPSED_KEY = "promptcompiler.sidebarCollapsed.v1";

export const MAX_HISTORY_ITEMS = 60;

export const DEFAULT_SETTINGS: UserSettings = {
  theme: "dark",
  defaultMode: "smart",
  historyEnabled: true,
  displayName: "Personal Workspace",
  fontSize: "15px",
  customModel: "",
};

function safeGetItem(key: string): string | null {
  try {
    return window.localStorage.getItem(key);
  } catch {
    return null;
  }
}

function safeSetItem(key: string, value: string): boolean {
  try {
    window.localStorage.setItem(key, value);
    return true;
  } catch {
    return false;
  }
}

export function loadSettings(): UserSettings {
  const raw = safeGetItem(SETTINGS_KEY);
  if (!raw) {
    return DEFAULT_SETTINGS;
  }
  try {
    const parsed = JSON.parse(raw) as Partial<UserSettings>;
    return {
      theme:
        parsed.theme === "dark" ||
        parsed.theme === "light" ||
        parsed.theme === "system"
          ? parsed.theme
          : DEFAULT_SETTINGS.theme,
      defaultMode:
        parsed.defaultMode === "instant" || parsed.defaultMode === "smart"
          ? parsed.defaultMode
          : DEFAULT_SETTINGS.defaultMode,
      historyEnabled:
        typeof parsed.historyEnabled === "boolean"
          ? parsed.historyEnabled
          : DEFAULT_SETTINGS.historyEnabled,
      displayName:
        typeof parsed.displayName === "string" && parsed.displayName.trim()
          ? parsed.displayName.trim().slice(0, 48)
          : DEFAULT_SETTINGS.displayName,
      fontSize:
        parsed.fontSize === "14px" ||
        parsed.fontSize === "15px" ||
        parsed.fontSize === "16px"
          ? parsed.fontSize
          : DEFAULT_SETTINGS.fontSize,
      customModel:
        typeof parsed.customModel === "string"
          ? parsed.customModel.trim().slice(0, 96)
          : "",
    };
  } catch {
    return DEFAULT_SETTINGS;
  }
}

export function saveSettings(settings: UserSettings): boolean {
  return safeSetItem(SETTINGS_KEY, JSON.stringify(settings));
}

export function loadHistory(): HistoryItem[] {
  const raw = safeGetItem(HISTORY_KEY);
  if (!raw) {
    return [];
  }
  try {
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) {
      return [];
    }
    return parsed
      .filter(
        (item): item is HistoryItem =>
          typeof item === "object" &&
          item !== null &&
          typeof item.id === "string" &&
          typeof item.title === "string" &&
          typeof item.originalPrompt === "string" &&
          Array.isArray(item.contextItems) && item.contextItems.every((v: unknown) => typeof v === "string") &&
          (item.response == null || compatible("/engineer", item.response)) &&
          (item.runResult == null || compatible("/run", item.runResult)),
      )
      .slice(0, MAX_HISTORY_ITEMS);
  } catch {
    return [];
  }
}

export function saveHistory(items: HistoryItem[]): boolean {
  const bounded = items.slice(0, MAX_HISTORY_ITEMS);
  // Never silently drop bookmarks on a failed storage write.
  return safeSetItem(HISTORY_KEY, JSON.stringify(bounded));
}

export function clearStoredHistory(): void {
  try {
    window.localStorage.removeItem(HISTORY_KEY);
  } catch {
    // Storage unavailable
  }
}

export function loadPanelSplit(): number {
  const raw = safeGetItem(PANEL_SPLIT_KEY);
  if (!raw) {
    return 40;
  }
  const num = Number(raw);
  if (Number.isFinite(num) && num >= 24 && num <= 65) {
    return num;
  }
  return 40;
}

export function savePanelSplit(leftPercent: number): void {
  if (Number.isFinite(leftPercent)) {
    safeSetItem(PANEL_SPLIT_KEY, String(Math.round(leftPercent)));
  }
}

export function loadSidebarCollapsed(): boolean {
  return safeGetItem(SIDEBAR_COLLAPSED_KEY) === "true";
}

export function saveSidebarCollapsed(collapsed: boolean): void {
  safeSetItem(SIDEBAR_COLLAPSED_KEY, String(collapsed));
}

export function derivePromptTitle(prompt: string): string {
  const clean = prompt.replace(/\s+/g, " ").trim();
  if (!clean) {
    return "Untitled prompt";
  }
  if (clean.length <= 42) {
    return clean;
  }
  const slice = clean.slice(0, 42);
  const lastSpace = slice.lastIndexOf(" ");
  return (lastSpace > 24 ? slice.slice(0, lastSpace) : slice).trim() + "...";
}
