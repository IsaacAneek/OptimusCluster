// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { act, cleanup, render, screen } from "@testing-library/react";
import { OperationProgress } from "./onboarding";

function response(status: number, body: unknown) {
  return { ok: status < 400, status, statusText: status === 404 ? "Not Found" : "", json: () => Promise.resolve(body) } as Response;
}

beforeEach(() => {
  vi.useFakeTimers();
  Object.defineProperty(document, "hidden", { configurable: true, value: false });
  vi.stubGlobal("fetch", vi.fn());
});
afterEach(() => { cleanup(); vi.useRealTimers(); vi.unstubAllGlobals(); });

it("stops polling a cleared operation after backend restart without retrying installation", async () => {
  vi.mocked(fetch).mockResolvedValue(response(404, { detail: "Provisioning operation not found." }));
  const ready = vi.fn();
  await act(async () => { render(<OperationProgress id="old-operation" onReady={ready} onRefreshCluster={() => {}} />); });
  expect(screen.getByText(/Previous operation history is no longer available/)).toBeTruthy();
  expect(screen.queryByText("Worker setup progress")).toBeNull();
  await act(async () => { await vi.advanceTimersByTimeAsync(10000); });
  expect(fetch).toHaveBeenCalledTimes(1);
  expect(ready).not.toHaveBeenCalled();
  expect(vi.mocked(fetch).mock.calls[0][0]).toBe("/api/onboarding/operations/old-operation");
  expect(vi.mocked(fetch).mock.calls[0][1]?.method).toBeUndefined();
});

it("monitors a newly approved operation after the old ID is cleared", async () => {
  vi.mocked(fetch).mockImplementation(url => Promise.resolve(String(url).endsWith("old-operation")
    ? response(404, { detail: "Operation not found" })
    : response(200, { id: "new-operation", status: "running", nodes: [] })));
  let view: ReturnType<typeof render>;
  await act(async () => { view = render(<OperationProgress id="old-operation" onReady={() => {}} onRefreshCluster={() => {}} />); });
  await act(async () => { view.rerender(<OperationProgress id="new-operation" onReady={() => {}} onRefreshCluster={() => {}} />); });
  expect(screen.queryByText(/Previous operation history/)).toBeNull();
  expect(screen.getByText("Worker setup progress")).toBeTruthy();
  await act(async () => { await vi.advanceTimersByTimeAsync(1000); });
  expect(vi.mocked(fetch).mock.calls.filter(([url]) => String(url).endsWith("new-operation"))).toHaveLength(2);
});

it("continues polling after transient errors", async () => {
  vi.mocked(fetch).mockResolvedValueOnce(response(503, { detail: "Temporarily unavailable" }))
    .mockResolvedValue(response(200, { id: "operation", status: "running", nodes: [] }));
  await act(async () => { render(<OperationProgress id="operation" onReady={() => {}} onRefreshCluster={() => {}} />); });
  expect(screen.getByText(/Temporarily unavailable/)).toBeTruthy();
  await act(async () => { await vi.advanceTimersByTimeAsync(1000); });
  expect(fetch).toHaveBeenCalledTimes(2);
  expect(screen.queryByText(/Temporarily unavailable/)).toBeNull();
});
