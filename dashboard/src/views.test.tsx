// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@testing-library/react";
import { CheckpointsView, JobsView, NodesView, StorageView } from "./views";
import { usePoll } from "./api";

beforeEach(() => {
  vi.stubGlobal("fetch", vi.fn());
  Object.defineProperty(document, "hidden", {
    configurable: true,
    value: false,
  });
});
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});
function respond(body: unknown, ok = true) {
  return Promise.resolve({
    ok,
    status: ok ? 200 : 503,
    statusText: ok ? "OK" : "Unavailable",
    json: () => Promise.resolve(body),
  } as Response);
}
const checkpoint = {
  job_id: "isaac-run",
  checkpoint_name: "checkpoint-2",
  epoch: 2,
  loss: 0.3,
  global_step: 20,
  dataset_id: "cifar",
  dataset_version: "v1",
  world_size: 1,
  total_size_mb: 2,
  is_latest: true,
  verified_nodes: ["pi02"],
  saved_files: ["model.pt"],
  mtime: 10,
  path: "/srv/checkpoints/isaac-run/checkpoint-2",
  locations: [
    { hostname: "pi02", path: "/srv/checkpoints/isaac-run/checkpoint-2" },
  ],
};
describe("cluster views", () => {
  it("shows probe guidance instead of zero resources for unprobed nodes", async () => {
    vi.mocked(fetch).mockImplementation((url) => respond(String(url) === "/api/workers" ? [{
      hostname: "pi03", worker_id: "worker-pi03", status: "UNKNOWN", port: 45870,
      cpu_percent: 0, ram_total_mb: 0, ram_available_mb: 0,
      cache_disk_available_gb: 0, temperature_c: null, consecutive_failures: 0,
    }] : String(url) === "/api/onboarding/candidates" ? {} : []));
    render(<NodesView />);
    expect(await screen.findByText(/Awaiting probe data/)).toBeTruthy();
    expect(screen.queryByText("0 GB")).toBeNull();
    expect(screen.queryByText("CPU utilization")).toBeNull();
  });
  it("shows worker-only artifacts and filters by node", async () => {
    vi.mocked(fetch).mockImplementation(() =>
      respond({
        summary: {
          total_checkpoints: 1,
          total_size_mb: 2,
          nodes_accessible_count: 1,
          nodes_count: 2,
        },
        nodes: [
          {
            hostname: "pc",
            role: "Controller",
            accessible: false,
            checkpoint_dir: "/missing",
            checkpoints_count: 0,
          },
          {
            hostname: "pi02",
            role: "Worker",
            accessible: true,
            checkpoint_dir: "/srv/checkpoints",
            checkpoints_count: 1,
          },
        ],
        checkpoints: [checkpoint],
      }),
    );
    render(<CheckpointsView />);
    await screen.findByText("isaac-run");
    fireEvent.change(screen.getByLabelText("Checkpoint node"), {
      target: { value: "pc" },
    });
    expect(screen.queryByText("isaac-run")).toBeNull();
    fireEvent.change(screen.getByLabelText("Checkpoint node"), {
      target: { value: "pi02" },
    });
    expect(screen.getByText("isaac-run")).toBeTruthy();
  });
  it("does not present stale running records as confirmed jobs", async () => {
    vi.mocked(fetch).mockImplementation(() =>
      respond({
        jobs: [
          {
            job_id: "old-run",
            status: "JOB_RUNNING",
            stale: true,
            stoppable: false,
            selected_nodes: [],
            ranks: [],
            source: "saved run",
          },
        ],
        errors: [],
      }),
    );
    render(<JobsView />);
    await screen.findByText("old-run");
    expect(screen.getByText("unconfirmed")).toBeTruthy();
    fireEvent.change(screen.getByLabelText("Job status"), {
      target: { value: "JOB_RUNNING" },
    });
    expect(screen.queryByText("old-run")).toBeNull();
  });
  it("shows API failures with a retry action", async () => {
    vi.mocked(fetch).mockImplementation(() =>
      respond({ detail: "Controller unavailable" }, false),
    );
    render(<JobsView />);
    expect(await screen.findByRole("alert")).toBeTruthy();
    expect(screen.getByRole("button", { name: "Retry" })).toBeTruthy();
  });
  it("shows stale NFS banner and dataset cache-warm controls in StorageView", async () => {
    vi.mocked(fetch).mockImplementation((url) => {
      const target = String(url);
      if (target === "/api/storage") {
        return respond([
          {
            hostname: "pi02.local",
            role: "Worker",
            mounts: [
              {
                source: "ctrl.local:/opt/optimus/datasets",
                target: "/opt/optimus/datasets",
                filesystem: "nfs4",
                options: "ro,addr=192.168.0.106",
                stale_addr: true,
                mounted_addr: "192.168.0.106",
                expected_addr: "192.168.0.114",
              },
            ],
            exports: [],
            errors: [],
            stale_mounts: ["/opt/optimus/datasets"],
          },
        ]);
      }
      if (target === "/api/datasets") {
        return respond([
          {
            dataset_id: "cifar10",
            version: "v1",
            files: 1000,
            bytes: 2268270,
            classes: 10,
            has_manifest: true,
            manifest_files: 1000,
            manifest_stale: false,
          },
        ]);
      }
      if (target.startsWith("/api/cache")) {
        return respond([
          {
            hostname: "pi02.local",
            cached_files: 1000,
            cached_bytes: 2268270,
            cache_hits: 1000,
            cache_misses: 1000,
          },
        ]);
      }
      return respond({ ok: true, results: [{ hostname: "pi02.local", ok: true }] });
    });
    render(<StorageView />);
    expect(await screen.findByText(/Stale NFS mounts detected/)).toBeTruthy();
    expect(screen.getByRole("button", { name: "Remount Stale Shares" })).toBeTruthy();
    expect(screen.getByRole("button", { name: "Warm Cache" })).toBeTruthy();
  });
});
it("aborts outstanding requests when a polling view unmounts", async () => {
  let signal: AbortSignal | undefined;
  vi.mocked(fetch).mockImplementation((_url, options) => {
    signal = options?.signal as AbortSignal;
    return new Promise(() => {});
  });
  function Probe() {
    usePoll("/api/workers");
    return null;
  }
  const { unmount } = render(<Probe />);
  await waitFor(() => expect(signal).toBeDefined());
  unmount();
  expect(signal?.aborted).toBe(true);
});
