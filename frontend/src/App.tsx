import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Panel, PanelGroup, PanelResizeHandle } from "react-resizable-panels";
import { BehindThePrompt } from "./components/BehindThePrompt";
import { CompareWorkspace } from "./components/CompareWorkspace";
import { EmptyWorkspace } from "./components/EmptyWorkspace";
import { EngineeredPromptPanel } from "./components/EngineeredPromptPanel";
import { HistoryModal } from "./components/HistoryModal";
import { OriginalPromptPanel } from "./components/OriginalPromptPanel";
import { RunDialog } from "./components/RunDialog";
import { SettingsModal } from "./components/SettingsModal";
import { Sidebar } from "./components/Sidebar";
import { TechniquesDrawer } from "./components/TechniquesDrawer";
import { TopBar } from "./components/TopBar";
import { FALLBACK_TECHNIQUES, type StarterExample } from "./data/examples";
import {
  ApiError,
  checkHealth,
  engineerPrompt,
  fetchTechniques,
  runEngineeredPrompt,
} from "./lib/api";
import {
  clearStoredHistory,
  derivePromptTitle,
  loadHistory,
  loadPanelSplit,
  loadSettings,
  loadSidebarCollapsed,
  saveHistory,
  savePanelSplit,
  saveSettings,
  saveSidebarCollapsed,
} from "./lib/storage";
import type {
  ClarificationReply,
  EngineerResponse,
  HistoryItem,
  RunResponse,
  TechniqueDefinition,
  UserSettings,
} from "./types/api";

function makeId(): string {
  if (typeof crypto !== "undefined" && "randomUUID" in crypto) {
    return crypto.randomUUID();
  }
  return `pc-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
}

function useIsDesktop(): boolean {
  const [isDesktop, setIsDesktop] = useState<boolean>(() => {
    if (typeof window === "undefined" || !window.matchMedia) {
      return true;
    }
    return window.matchMedia("(min-width: 768px)").matches;
  });

  useEffect(() => {
    if (typeof window === "undefined" || !window.matchMedia) {
      return;
    }
    const mq = window.matchMedia("(min-width: 768px)");
    setIsDesktop(mq.matches);
    const onChange = (e: MediaQueryListEvent) => setIsDesktop(e.matches);
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, []);

  return isDesktop;
}

export function App() {
  const isDesktop = useIsDesktop();
  const [settings, setSettings] = useState<UserSettings>(() => loadSettings());
  const [mode, setMode] = useState<"instant" | "smart">(
    () => loadSettings().defaultMode,
  );
  const [history, setHistory] = useState<HistoryItem[]>(() =>
    loadSettings().historyEnabled ? loadHistory() : [],
  );
  const [activeHistoryId, setActiveHistoryId] = useState<string | null>(null);

  const [sidebarCollapsed, setSidebarCollapsed] = useState<boolean>(() =>
    loadSidebarCollapsed(),
  );
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [panelSplit, setPanelSplit] = useState<number>(() => loadPanelSplit());

  const [activeTab, setActiveTab] = useState<"editor" | "compare">("editor");
  const [mobilePanel, setMobilePanel] = useState<"original" | "engineered">(
    "original",
  );
  const [expandedPanel, setExpandedPanel] = useState<
    "original" | "engineered" | null
  >(null);
  const [hasWorkspaceSession, setHasWorkspaceSession] = useState(false);

  // Prompt & Response State
  const [prompt, setPrompt] = useState("");
  const [contextItems, setContextItems] = useState<string[]>([]);
  const [clarificationDetails, setClarificationDetails] = useState<
    Record<string, string>
  >({});
  const [blockingAnswers, setBlockingAnswers] = useState<ClarificationReply[]>(
    [],
  );
  const [engineerResponse, setEngineerResponse] =
    useState<EngineerResponse | null>(null);
  const engineeredFor = useRef("");
  const [editedPrompt, setEditedPrompt] = useState<string | null>(null);

  const [engineerLoading, setEngineerLoading] = useState(false);
  const [engineerElapsed, setEngineerElapsed] = useState(0);
  const [engineerError, setEngineerError] = useState<string | null>(null);

  // Run & Compare State
  const [runModalOpen, setRunModalOpen] = useState(false);
  const [runResult, setRunResult] = useState<RunResponse | null>(null);
  const [runLoading, setRunLoading] = useState(false);
  const [runError, setRunError] = useState<string | null>(null);

  const [compareResult, setCompareResult] = useState<RunResponse | null>(null);
  const [compareLoading, setCompareLoading] = useState(false);
  const [compareError, setCompareError] = useState<string | null>(null);

  // Modals / Drawers & Backend Metadata
  const [historyModalOpen, setHistoryModalOpen] = useState(false);
  const [historyModalSavedOnly, setHistoryModalSavedOnly] = useState(false);
  const [techniquesOpen, setTechniquesOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);

  const [backendReachable, setBackendReachable] = useState<boolean | null>(
    null,
  );
  const [techniquesCatalog, setTechniquesCatalog] =
    useState<TechniqueDefinition[]>(FALLBACK_TECHNIQUES);

  const engineerAbortRef = useRef<AbortController | null>(null);
  const runAbortRef = useRef<AbortController | null>(null);
  const compareAbortRef = useRef<AbortController | null>(null);

  // Apply theme and editor font size CSS variables cleanly
  useEffect(() => {
    const root = document.documentElement;
    const applyTheme = (isDark: boolean) => {
      root.classList.toggle("dark", isDark);
      root.classList.toggle("light", !isDark);
    };
    root.style.setProperty("--editor-font-size", settings.fontSize);

    if (settings.theme === "dark") {
      applyTheme(true);
      return;
    }
    if (settings.theme === "light") {
      applyTheme(false);
      return;
    }
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    applyTheme(mq.matches);
    const onChange = (e: MediaQueryListEvent) => applyTheme(e.matches);
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, [settings.theme, settings.fontSize]);

  // Initial non-billable metadata checks
  useEffect(() => {
    const controller = new AbortController();
    checkHealth(controller.signal)
      .then(() => setBackendReachable(true))
      .catch((err) => {
        if (!(err instanceof ApiError && err.kind === "aborted")) {
          setBackendReachable(false);
        }
      });

    fetchTechniques(controller.signal)
      .then((data) => {
        if (data.techniques?.length) {
          setTechniquesCatalog(data.techniques);
        }
      })
      .catch(() => {
        // Retain static registry metadata when backend is unreachable
      });

    return () => controller.abort();
  }, []);

  // Elapsed timer while engineering
  useEffect(() => {
    if (!engineerLoading) {
      return;
    }
    const start = performance.now();
    setEngineerElapsed(0);
    const id = window.setInterval(() => {
      setEngineerElapsed((performance.now() - start) / 1000);
    }, 100);
    return () => window.clearInterval(id);
  }, [engineerLoading]);

  const currentEngineeredPrompt =
    editedPrompt ?? engineerResponse?.engineered_prompt ?? null;

  const activeHistoryItem = useMemo(
    () => history.find((h) => h.id === activeHistoryId) ?? null,
    [history, activeHistoryId],
  );

  const isUnsavedDraft =
    !activeHistoryItem ||
    prompt.trim() !== activeHistoryItem.originalPrompt.trim() ||
    editedPrompt !== null;

  const workspaceTitle = prompt.trim()
    ? activeHistoryItem &&
      prompt.trim() === activeHistoryItem.originalPrompt.trim()
      ? activeHistoryItem.title
      : derivePromptTitle(prompt)
    : "New prompt";

  const [storageError, setStorageError] = useState(false);
  const persistHistoryList = useCallback(
    (updater: (prev: HistoryItem[]) => HistoryItem[]) => {
      setHistory((prev) => {
        const next = updater(prev);
        if (settings.historyEnabled) {
          if (!saveHistory(next)) queueMicrotask(() => setStorageError(true));
        }
        return next;
      });
    },
    [settings.historyEnabled],
  );

  const handleUpdateSettings = (next: UserSettings) => {
    setSettings(next);
    if (!saveSettings(next)) setStorageError(true);
    if (!next.historyEnabled) {
      clearStoredHistory();
      setHistory([]);
    }
  };

  const handleNewPrompt = useCallback(() => {
    engineerAbortRef.current?.abort();
    runAbortRef.current?.abort();
    compareAbortRef.current?.abort();

    setActiveHistoryId(null);
    setHasWorkspaceSession(false);
    setActiveTab("editor");
    setExpandedPanel(null);
    setMobilePanel("original");
    setPrompt("");
    setContextItems([]);
    setClarificationDetails({});
    setBlockingAnswers([]);
    setEngineerResponse(null);
    setEditedPrompt(null);
    setEngineerError(null);
    setRunResult(null);
    setRunError(null);
    setCompareResult(null);
    setCompareError(null);
  }, []);

  // Global shortcut: Ctrl+K / Cmd+K -> New prompt
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        handleNewPrompt();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [handleNewPrompt]);

  const handleEngineer = async () => {
    const cleanPrompt = prompt.trim();
    if (!cleanPrompt || engineerLoading) {
      return;
    }

    engineerAbortRef.current?.abort();
    const controller = new AbortController();
    engineerAbortRef.current = controller;

    setHasWorkspaceSession(true);
    setEngineerLoading(true);
    setEngineerError(null);

    const extraClarifications = Object.entries(clarificationDetails)
      .filter(([, val]) => val.trim().length > 0)
      .map(([key, val]) => `${key}: ${val.trim()}`);

    const answeredBlocking = blockingAnswers
      .filter((item) => item.answer.trim().length > 0)
      .map((item) => `Clarification (${item.question}): ${item.answer.trim()}`);

    const mergedContext = Array.from(
      new Set([...contextItems, ...extraClarifications, ...answeredBlocking]),
    );

    const customModel = settings.customModel.trim();

    try {
      const result = await engineerPrompt(
        {
          prompt: cleanPrompt,
          context: mergedContext,
          use_llm_analysis: mode === "smart",
          ...(customModel ? { model: customModel } : {}),
        },
        controller.signal,
      );

      if (controller.signal.aborted) return;
      setBackendReachable(true);
      engineeredFor.current = cleanPrompt;
      setEngineerResponse(result);
      setEditedPrompt(null);
      setContextItems(mergedContext);
      setRunResult(null);
      setRunError(null);
      setCompareResult(null);
      setCompareError(null);

      if (result.detected_intent.clarification_required) {
        setBlockingAnswers(
          result.detected_intent.clarification_questions.map((q) => ({
            question: q,
            answer: "",
          })),
        );
      } else {
        setBlockingAnswers([]);
      }

      if (result.engineered_prompt) {
        setMobilePanel("engineered");
      }

      if (settings.historyEnabled) {
        const now = new Date().toISOString();
        const existingId = activeHistoryId;
        const entryId = existingId ?? makeId();
        setActiveHistoryId(entryId);
        persistHistoryList((prev) => {
          const existing = prev.find((i) => i.id === entryId);
          const nextItem: HistoryItem = {
            id: entryId,
            title: existing?.title ?? derivePromptTitle(cleanPrompt),
            originalPrompt: cleanPrompt,
            contextItems: mergedContext,
            engineeredPrompt: result.engineered_prompt,
            editedPrompt: null,
            response: result,
            runResult: null,
            bookmarked: existing?.bookmarked ?? false,
            mode,
            createdAt: existing?.createdAt ?? now,
            updatedAt: now,
          };
          return [nextItem, ...prev.filter((i) => i.id !== entryId)];
        });
      }
    } catch (err) {
      if (err instanceof ApiError && err.kind === "aborted") {
        return;
      }
      if (err instanceof ApiError && err.kind === "network") {
        setBackendReachable(false);
      }
      setEngineerError(
        err instanceof Error
          ? err.message
          : "Unexpected error while engineering prompt.",
      );
    } finally {
      setEngineerLoading(false);
    }
  };

  const handleSaveEdit = (updatedText: string) => {
    const clean = updatedText.trim();
    if (!clean) return;
    setEditedPrompt(clean);
    runAbortRef.current?.abort();
    compareAbortRef.current?.abort();
    setRunResult(null);
    setCompareResult(null);
    setCompareError(null);
    setRunError(null);
    if (activeHistoryId && settings.historyEnabled) {
      persistHistoryList((prev) =>
        prev.map((item) =>
          item.id === activeHistoryId
            ? {
                ...item,
                editedPrompt: clean,
                updatedAt: new Date().toISOString(),
              }
            : item,
        ),
      );
    }
  };

  const handleRestoreOriginal = () => {
    runAbortRef.current?.abort();
    compareAbortRef.current?.abort();
    setRunResult(null);
    setCompareResult(null);
    setCompareError(null);
    setRunError(null);
    setEditedPrompt(null);
    if (activeHistoryId && settings.historyEnabled) {
      persistHistoryList((prev) =>
        prev.map((item) =>
          item.id === activeHistoryId
            ? {
                ...item,
                editedPrompt: null,
                updatedAt: new Date().toISOString(),
              }
            : item,
        ),
      );
    }
  };

  const handleExecuteRun = async () => {
    if (!prompt.trim() || !currentEngineeredPrompt || runLoading) return;
    if (engineerResponse && prompt.trim() !== engineeredFor.current) {
      setRunError("The original prompt changed. Engineer it again before running.");
      return;
    }
    runAbortRef.current?.abort();
    const controller = new AbortController();
    runAbortRef.current = controller;

    setRunLoading(true);
    setRunError(null);
    const customModel = settings.customModel.trim();

    try {
      const res = await runEngineeredPrompt(
        {
          prompt: prompt.trim(),
          context: contextItems,
          engineered_prompt: currentEngineeredPrompt,
          selected_techniques: engineerResponse?.selected_techniques ?? [],
          detected_intent: engineerResponse?.detected_intent ?? null,
          include_baseline: false,
          use_llm_analysis: false,
          ...(customModel ? { model: customModel } : {}),
        },
        controller.signal,
      );
      if (controller.signal.aborted) return;
      if (res.error && runResult?.response) {
        setRunError(res.error + " Showing previous result.");
      } else {
        setRunResult(res);
      }
    } catch (err) {
      if (err instanceof ApiError && err.kind === "aborted") {
        return;
      }
      setRunError(
        err instanceof Error ? err.message : "Failed to execute run request.",
      );
    } finally {
      setRunLoading(false);
    }
  };

  const handleRunComparison = async () => {
    if (!prompt.trim() || compareLoading) return;
    if (engineerResponse && prompt.trim() !== engineeredFor.current) {
      setCompareError("The original prompt changed. Engineer it again before comparing.");
      return;
    }
    compareAbortRef.current?.abort();
    const controller = new AbortController();
    compareAbortRef.current = controller;

    setCompareLoading(true);
    setCompareError(null);
    const customModel = settings.customModel.trim();

    try {
      const res = await runEngineeredPrompt(
        {
          prompt: prompt.trim(),
          context: contextItems,
          engineered_prompt: currentEngineeredPrompt,
          selected_techniques: engineerResponse?.selected_techniques ?? [],
          detected_intent: engineerResponse?.detected_intent ?? null,
          include_baseline: true,
          use_llm_analysis: false,
          ...(customModel ? { model: customModel } : {}),
        },
        controller.signal,
      );
      if (controller.signal.aborted) return;
      setCompareResult(res);
    } catch (err) {
      if (err instanceof ApiError && err.kind === "aborted") {
        return;
      }
      setCompareError(
        err instanceof Error
          ? err.message
          : "Failed to execute baseline comparison.",
      );
    } finally {
      setCompareLoading(false);
    }
  };

  const handleSelectHistory = (item: HistoryItem) => {
    engineerAbortRef.current?.abort();
    runAbortRef.current?.abort();
    compareAbortRef.current?.abort();
    setActiveHistoryId(item.id);
    setPrompt(item.originalPrompt);
    setContextItems(item.contextItems);
    engineeredFor.current = item.originalPrompt.trim();
    setEngineerResponse(item.response);
    setEditedPrompt(item.editedPrompt);
    setRunResult(item.runResult);
    setCompareResult(null);
    setEngineerError(null);
    setClarificationDetails({});
    setBlockingAnswers([]);
    setMode(item.mode);
    setHasWorkspaceSession(true);
    setActiveTab("editor");
    setExpandedPanel(null);
  };

  const handleToggleBookmark = (id: string | null = activeHistoryId) => {
    if (!id) return;
    persistHistoryList((prev) =>
      prev.map((item) =>
        item.id === id ? { ...item, bookmarked: !item.bookmarked } : item,
      ),
    );
  };

  const handleRenameHistory = (id: string, title: string) => {
    persistHistoryList((prev) =>
      prev.map((item) => (item.id === id ? { ...item, title } : item)),
    );
  };

  const handleDeleteHistory = (id: string) => {
    persistHistoryList((prev) => prev.filter((item) => item.id !== id));
    if (activeHistoryId === id) {
      setActiveHistoryId(null);
    }
  };

  const handleClearHistory = () => {
    clearStoredHistory();
    setHistory([]);
    setActiveHistoryId(null);
  };

  const handleSelectExample = (example: StarterExample) => {
    setPrompt(example.prompt);
    setContextItems(example.context ?? []);
    setEngineerError(null);
  };

  const isEmptyState =
    !hasWorkspaceSession &&
    !engineerResponse &&
    !engineerLoading &&
    !engineerError &&
    activeTab === "editor";

  const configuredModelDisplay =
    engineerResponse?.model ?? runResult?.model ?? compareResult?.model ?? null;

  return (
    <div
      className="flex h-screen w-screen overflow-hidden"
      style={{
        backgroundColor: "var(--bg-app)",
        color: "var(--text-primary)",
      }}
    >
      {/* Persistent Collapsible Sidebar */}
      {storageError && (
        <div role="alert" className="fixed bottom-2 left-2 z-50 rounded bg-red-950 p-2 text-sm text-white">
          Browser storage unavailable or full. Copy your work before leaving.
        </div>
      )}
      <Sidebar
        collapsed={sidebarCollapsed}
        mobileOpen={mobileMenuOpen}
        onCloseMobile={() => setMobileMenuOpen(false)}
        onToggleCollapse={() => {
          setSidebarCollapsed((prev) => {
            saveSidebarCollapsed(!prev);
            return !prev;
          });
        }}
        onNewPrompt={handleNewPrompt}
        onOpenHistory={(savedOnly = false) => {
          setHistoryModalSavedOnly(savedOnly);
          setHistoryModalOpen(true);
        }}
        onOpenTechniques={() => setTechniquesOpen(true)}
        onOpenSettings={() => setSettingsOpen(true)}
        history={history}
        activeId={activeHistoryId}
        onSelectHistory={handleSelectHistory}
        onRenameHistory={handleRenameHistory}
        onToggleBookmark={(id) => handleToggleBookmark(id)}
        onDeleteHistory={handleDeleteHistory}
        displayName={settings.displayName}
      />

      {/* Right Main Column */}
      <div className="flex min-w-0 flex-1 flex-col overflow-hidden">
        <TopBar
          title={workspaceTitle}
          isUnsavedDraft={isUnsavedDraft}
          mode={mode}
          onModeChange={(nextMode) => setMode(nextMode)}
          configuredModel={configuredModelDisplay}
          customModel={settings.customModel}
          onCustomModelChange={(val) =>
            handleUpdateSettings({ ...settings, customModel: val })
          }
          bookmarked={activeHistoryItem?.bookmarked ?? false}
          canBookmark={Boolean(activeHistoryId)}
          onToggleBookmark={() => handleToggleBookmark(activeHistoryId)}
          onOpenMobileMenu={() => setMobileMenuOpen(true)}
          backendReachable={backendReachable}
        />

        {/* Workspace Tabs */}
        <div
          className="flex shrink-0 items-center justify-between border-b px-4 md:px-6"
          style={{ borderColor: "var(--border-subtle)" }}
        >
          <nav aria-label="Workspace views" className="flex gap-5">
            {(
              [
                { id: "editor", label: "Prompt editor" },
                { id: "compare", label: "Compare" },
              ] as const
            ).map((tab) => {
              const isActive = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setActiveTab(tab.id)}
                  aria-current={isActive ? "page" : undefined}
                  className="relative py-2.5 text-[14px] font-medium transition-colors"
                  style={{
                    color: isActive
                      ? "var(--text-primary)"
                      : "var(--text-muted)",
                  }}
                >
                  <span>{tab.label}</span>
                  {isActive && (
                    <span
                      className="absolute right-0 bottom-0 left-0 h-[2px] rounded-full"
                      style={{ backgroundColor: "var(--accent)" }}
                    />
                  )}
                </button>
              );
            })}
          </nav>

          {/* Mobile editor panel toggle */}
          {activeTab === "editor" && !isEmptyState && (
            <div
              className="flex items-center gap-1 rounded-md border p-0.5 md:hidden"
              style={{
                backgroundColor: "var(--bg-sidebar)",
                borderColor: "var(--border-subtle)",
              }}
            >
              <button
                type="button"
                onClick={() => setMobilePanel("original")}
                className="rounded px-2 py-0.5 text-[12px] font-medium"
                style={{
                  backgroundColor:
                    mobilePanel === "original"
                      ? "var(--bg-elevated)"
                      : "transparent",
                  color:
                    mobilePanel === "original"
                      ? "var(--text-primary)"
                      : "var(--text-muted)",
                }}
              >
                Original
              </button>
              <button
                type="button"
                onClick={() => setMobilePanel("engineered")}
                className="rounded px-2 py-0.5 text-[12px] font-medium"
                style={{
                  backgroundColor:
                    mobilePanel === "engineered"
                      ? "var(--accent-tint)"
                      : "transparent",
                  color:
                    mobilePanel === "engineered"
                      ? "var(--accent)"
                      : "var(--text-muted)",
                }}
              >
                Engineered
              </button>
            </div>
          )}
        </div>

        {/* Workspace Content */}
        {activeTab === "compare" ? (
          <CompareWorkspace
            originalPrompt={prompt}
            engineeredPrompt={currentEngineeredPrompt}
            engineerResponse={engineerResponse}
            compareResult={compareResult}
            isLoading={compareLoading}
            errorMessage={compareError}
            onRunComparison={handleRunComparison}
            onCancel={() => compareAbortRef.current?.abort()}
            onBackToEditor={() => setActiveTab("editor")}
          />
        ) : isEmptyState ? (
          <EmptyWorkspace
            prompt={prompt}
            onPromptChange={setPrompt}
            contextItems={contextItems}
            onContextItemsChange={setContextItems}
            isLoading={engineerLoading}
            elapsedSeconds={engineerElapsed}
            errorMessage={engineerError}
            onSubmit={handleEngineer}
            onCancel={() => engineerAbortRef.current?.abort()}
            onSelectExample={handleSelectExample}
          />
        ) : (
          <main className="flex min-h-0 flex-1 flex-col gap-3 overflow-hidden p-3 md:p-4">
            {isDesktop ? (
              <div className="min-h-0 flex-1">
                {expandedPanel === "original" ? (
                  <OriginalPromptPanel
                    prompt={prompt}
                    onPromptChange={setPrompt}
                    contextItems={contextItems}
                    onContextItemsChange={setContextItems}
                    optionalClarifications={
                      engineerResponse?.optional_clarifications ?? []
                    }
                    clarificationDetails={clarificationDetails}
                    onClarificationDetailChange={(key, val) =>
                      setClarificationDetails((prev) => ({ ...prev, [key]: val }))
                    }
                    blockingQuestions={
                      engineerResponse?.detected_intent.clarification_required
                        ? engineerResponse.detected_intent
                            .clarification_questions
                        : []
                    }
                    blockingMissing={
                      engineerResponse?.detected_intent.clarification_required
                        ? engineerResponse.detected_intent.missing_information
                        : []
                    }
                    blockingAnswers={blockingAnswers}
                    onBlockingAnswerChange={(idx, answer) =>
                      setBlockingAnswers((prev) =>
                        prev.map((item, i) =>
                          i === idx ? { ...item, answer } : item,
                        ),
                      )
                    }
                    isLoading={engineerLoading}
                    elapsedSeconds={engineerElapsed}
                    onSubmit={handleEngineer}
                    onCancel={() => engineerAbortRef.current?.abort()}
                    expanded
                    onToggleExpand={() => setExpandedPanel(null)}
                    mode={mode}
                  />
                ) : expandedPanel === "engineered" ? (
                  <EngineeredPromptPanel
                    response={engineerResponse}
                    currentPromptText={currentEngineeredPrompt}
                    isEdited={editedPrompt !== null}
                    onSaveEdit={handleSaveEdit}
                    onRestoreOriginal={handleRestoreOriginal}
                    isLoading={engineerLoading}
                    errorMessage={engineerError}
                    onRetry={handleEngineer}
                    onOpenRun={() => setRunModalOpen(true)}
                    onOpenCompare={() => setActiveTab("compare")}
                    expanded
                    onToggleExpand={() => setExpandedPanel(null)}
                    runLoading={runLoading}
                  />
                ) : (
                  <PanelGroup
                    direction="horizontal"
                    onLayout={(sizes) => {
                      if (
                        sizes.length === 2 &&
                        sizes[0] >= 24 &&
                        sizes[0] <= 65
                      ) {
                        setPanelSplit(sizes[0]);
                        savePanelSplit(sizes[0]);
                      }
                    }}
                  >
                    <Panel defaultSize={panelSplit} minSize={26} maxSize={62}>
                      <OriginalPromptPanel
                        prompt={prompt}
                        onPromptChange={setPrompt}
                        contextItems={contextItems}
                        onContextItemsChange={setContextItems}
                        optionalClarifications={
                          engineerResponse?.optional_clarifications ?? []
                        }
                        clarificationDetails={clarificationDetails}
                        onClarificationDetailChange={(key, val) =>
                          setClarificationDetails((prev) => ({
                            ...prev,
                            [key]: val,
                          }))
                        }
                        blockingQuestions={
                          engineerResponse?.detected_intent
                            .clarification_required
                            ? engineerResponse.detected_intent
                                .clarification_questions
                            : []
                        }
                        blockingMissing={
                          engineerResponse?.detected_intent
                            .clarification_required
                            ? engineerResponse.detected_intent
                                .missing_information
                            : []
                        }
                        blockingAnswers={blockingAnswers}
                        onBlockingAnswerChange={(idx, answer) =>
                          setBlockingAnswers((prev) =>
                            prev.map((item, i) =>
                              i === idx ? { ...item, answer } : item,
                            ),
                          )
                        }
                        isLoading={engineerLoading}
                        elapsedSeconds={engineerElapsed}
                        onSubmit={handleEngineer}
                        onCancel={() => engineerAbortRef.current?.abort()}
                        expanded={false}
                        onToggleExpand={() => setExpandedPanel("original")}
                        mode={mode}
                      />
                    </Panel>

                    <PanelResizeHandle className="group flex w-3 cursor-col-resize items-center justify-center">
                      <div
                        className="h-10 w-[3px] rounded-full transition-colors group-hover:bg-[var(--accent)]"
                        style={{ backgroundColor: "var(--border-subtle)" }}
                      />
                    </PanelResizeHandle>

                    <Panel defaultSize={100 - panelSplit} minSize={35}>
                      <EngineeredPromptPanel
                        response={engineerResponse}
                        currentPromptText={currentEngineeredPrompt}
                        isEdited={editedPrompt !== null}
                        onSaveEdit={handleSaveEdit}
                        onRestoreOriginal={handleRestoreOriginal}
                        isLoading={engineerLoading}
                        errorMessage={engineerError}
                        onRetry={handleEngineer}
                        onOpenRun={() => setRunModalOpen(true)}
                        onOpenCompare={() => setActiveTab("compare")}
                        expanded={false}
                        onToggleExpand={() => setExpandedPanel("engineered")}
                        runLoading={runLoading}
                      />
                    </Panel>
                  </PanelGroup>
                )}
              </div>
            ) : (
              <div className="min-h-0 flex-1">
                {mobilePanel === "original" ? (
                  <OriginalPromptPanel
                    prompt={prompt}
                    onPromptChange={setPrompt}
                    contextItems={contextItems}
                    onContextItemsChange={setContextItems}
                    optionalClarifications={
                      engineerResponse?.optional_clarifications ?? []
                    }
                    clarificationDetails={clarificationDetails}
                    onClarificationDetailChange={(key, val) =>
                      setClarificationDetails((prev) => ({ ...prev, [key]: val }))
                    }
                    blockingQuestions={
                      engineerResponse?.detected_intent.clarification_required
                        ? engineerResponse.detected_intent
                            .clarification_questions
                        : []
                    }
                    blockingMissing={
                      engineerResponse?.detected_intent.clarification_required
                        ? engineerResponse.detected_intent.missing_information
                        : []
                    }
                    blockingAnswers={blockingAnswers}
                    onBlockingAnswerChange={(idx, answer) =>
                      setBlockingAnswers((prev) =>
                        prev.map((item, i) =>
                          i === idx ? { ...item, answer } : item,
                        ),
                      )
                    }
                    isLoading={engineerLoading}
                    elapsedSeconds={engineerElapsed}
                    onSubmit={handleEngineer}
                    onCancel={() => engineerAbortRef.current?.abort()}
                    expanded={false}
                    onToggleExpand={() => setMobilePanel("engineered")}
                    mode={mode}
                  />
                ) : (
                  <EngineeredPromptPanel
                    response={engineerResponse}
                    currentPromptText={currentEngineeredPrompt}
                    isEdited={editedPrompt !== null}
                    onSaveEdit={handleSaveEdit}
                    onRestoreOriginal={handleRestoreOriginal}
                    isLoading={engineerLoading}
                    errorMessage={engineerError}
                    onRetry={handleEngineer}
                    onOpenRun={() => setRunModalOpen(true)}
                    onOpenCompare={() => setActiveTab("compare")}
                    expanded={false}
                    onToggleExpand={() => setMobilePanel("original")}
                    runLoading={runLoading}
                  />
                )}
              </div>
            )}

            {/* Behind the Prompt Collapsible Inspector */}
            <BehindThePrompt
              response={engineerResponse}
              techniquesCatalog={techniquesCatalog}
            />
          </main>
        )}
      </div>

      {/* Modals & Drawers */}
      <RunDialog
        open={runModalOpen}
        onOpenChange={setRunModalOpen}
        engineerResponse={engineerResponse}
        runResult={runResult}
        isLoading={runLoading}
        errorMessage={runError}
        onExecute={handleExecuteRun}
        onCancel={() => runAbortRef.current?.abort()}
      />

      <HistoryModal
        open={historyModalOpen}
        onOpenChange={setHistoryModalOpen}
        initialSavedOnly={historyModalSavedOnly}
        history={history}
        activeId={activeHistoryId}
        onSelect={handleSelectHistory}
        onRename={handleRenameHistory}
        onToggleBookmark={(id) => handleToggleBookmark(id)}
        onDelete={handleDeleteHistory}
        onClearAll={handleClearHistory}
      />

      <TechniquesDrawer
        open={techniquesOpen}
        onOpenChange={setTechniquesOpen}
        techniques={techniquesCatalog}
        onLoadExample={(exampleText) => {
          setPrompt(exampleText);
          setContextItems([]);
          setActiveTab("editor");
          setMobilePanel("original");
        }}
      />

      <SettingsModal
        open={settingsOpen}
        onOpenChange={setSettingsOpen}
        settings={settings}
        onUpdateSettings={handleUpdateSettings}
      />
    </div>
  );
}

export default App;
