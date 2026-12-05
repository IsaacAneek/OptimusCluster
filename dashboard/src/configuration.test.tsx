// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import {
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@testing-library/react";
import { App } from "./main";
beforeEach(() => {
  Object.defineProperty(document, "hidden", {
    configurable: true,
    value: false,
  });
  vi.stubGlobal(
    "fetch",
    vi.fn((url) =>
      Promise.resolve({
        ok: true,
        json: () =>
          Promise.resolve(
            String(url).includes("/api/overview")
              ? {
                  controller_hostname: "controller.local",
                  configured_controller: "controller.local",
                  available_workers: 0,
                  busy_workers: 0,
                  unavailable_workers: 0,
                  total_workers: 0,
                }
              : String(url).includes("/api/jobs/observations")
                ? { jobs: [], errors: [] }
                : String(url).includes("/api/config/generate")
                  ? {
                      config_path: "/workspace/config.yaml",
                      network: {
                        subnet: "10.20.0.0/24",
                        gateway: "10.20.0.254",
                      },
                      warnings: [],
                    }
                  : [],
          ),
      } as Response),
    ),
  );
});
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});
it("Generate config.yaml requests generation and displays detected network", async () => {
  render(<App />);
  fireEvent.click(
    screen.getByRole("button", { name: "Generate config.yaml" }),
  );
  await screen.findByText(/Generated \/workspace\/config.yaml/);
  expect(screen.getByText(/10.20.0.254/)).toBeTruthy();
  expect(
    vi.mocked(fetch).mock.calls.some(([url]) => url === "/api/config/generate"),
  ).toBe(true);
  expect(
    vi.mocked(fetch).mock.calls.some(([url]) => url === "/api/probe"),
  ).toBe(false);
});
it("Probe Nodes probes known workers without regenerating configuration", async () => {
  render(<App />);
  fireEvent.click(
    screen.getByRole("button", { name: "Probe Nodes" }),
  );
  await waitFor(() =>
    expect(
      vi.mocked(fetch).mock.calls.some(([url]) => url === "/api/probe"),
    ).toBe(true),
  );
  expect(
    vi.mocked(fetch).mock.calls.some(([url]) => url === "/api/config/generate"),
  ).toBe(false);
});

it("guides startup to Generate config.yaml without starting an operation", async () => {
  render(<App />);
  await screen.findByText("Start with Generate config.yaml");
  expect(screen.getByRole("button", { name: "Generate config.yaml" }).className).toContain("generate-highlight");
  expect(vi.mocked(fetch).mock.calls.every(([, options]) => !options?.method || options.method === "GET")).toBe(true);
});
