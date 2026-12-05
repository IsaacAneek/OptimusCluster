// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { LogConsole, MonitoringView } from "./monitoring";

beforeEach(() => {
  Object.defineProperty(document, "hidden", { configurable: true, value: false });
  vi.stubGlobal("fetch", vi.fn((url) => Promise.resolve({
    ok: true,
    json: () => Promise.resolve(String(url) === "/api/monitoring" ? { nodes: [
      { hostname: "controller.local", role: "Controller", status: "ONLINE" },
      { hostname: "pi03.local", role: "Worker", status: "AVAILABLE" },
    ] } : { text: String(url).includes("pi03.local") ? "pi03 daemon started" : "controller ready", truncated: false,
      sources: [{ id: "daemon", label: "Daemon / service" }, { id: "run_rank0.log", label: "run_rank0.log" }] }),
  } as Response)));
});
afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

it("selects each node and its training log source", async () => {
  render(<MonitoringView />);
  await screen.findByText("controller ready");
  fireEvent.click(screen.getByRole("button", { name: /pi03.local/ }));
  await screen.findByText("pi03 daemon started");
  fireEvent.change(screen.getByLabelText("Log source"), { target: { value: "run_rank0.log" } });
  await waitFor(() => expect(vi.mocked(fetch).mock.calls.some(([url]) => String(url).includes("source=run_rank0.log"))).toBe(true));
});

it("pauses the visible console while new output arrives and resumes it", () => {
  const view = render(<LogConsole text="first line" label="pi03 output" />);
  fireEvent.click(screen.getByRole("button", { name: "Pause" }));
  view.rerender(<LogConsole text="first line\nsecond line" label="pi03 output" />);
  expect(screen.getByLabelText("pi03 output").textContent).toBe("first line");
  fireEvent.click(screen.getByRole("button", { name: "Resume" }));
  expect(screen.getByLabelText("pi03 output").textContent).toContain("second line");
});
