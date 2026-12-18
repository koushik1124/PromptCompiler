import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { EngineeredPromptPanel } from "../components/EngineeredPromptPanel";

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

it("keeps the Markdown export available when clipboard access fails", async () => {
  const source = "**Total** $510 \\times 350$";
  const alert = vi.spyOn(window, "alert").mockImplementation(() => {});
  vi.stubGlobal("navigator", {clipboard: {writeText: vi.fn().mockRejectedValue(new Error("blocked"))}});
  const create = vi.fn((_blob: Blob) => "blob:example");
  const revoke = vi.fn();
  vi.stubGlobal("URL", { createObjectURL: create, revokeObjectURL: revoke });
  vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => {});
  const noop = () => {};
  render(<EngineeredPromptPanel response={null} currentPromptText={source}
    isEdited isLoading={false} errorMessage={null} expanded={false} runLoading={false}
    onSaveEdit={noop} onRestoreOriginal={noop} onRetry={noop} onOpenRun={noop}
    onOpenCompare={noop} onToggleExpand={noop} />);
  fireEvent.click(screen.getByLabelText("Copy"));
  await waitFor(() => expect(alert).toHaveBeenCalledOnce());
  fireEvent.click(screen.getByLabelText("Export"));
  fireEvent.click(screen.getByText("Download .md"));
  const blob = create.mock.calls[0][0];
  expect(blob.type).toBe("text/markdown;charset=utf-8");
  const text = await new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(reader.error);
    reader.readAsText(blob);
  });
  expect(text).toBe(source);
  expect(revoke).toHaveBeenCalledWith("blob:example");
});
