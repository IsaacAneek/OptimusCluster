// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import {
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@testing-library/react";
import { ConnectionForm, DiscoveryView } from "./onboarding";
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
const identity = {
  ip: "10.0.0.2",
  hostname: "pi02",
  fingerprint: "SHA256:test-fingerprint",
  key_type: "ssh-ed25519",
  trust: "unknown" as const,
};
function respond(data: unknown, ok = true) {
  return Promise.resolve({
    ok,
    status: ok ? 200 : 400,
    statusText: "",
    json: () => Promise.resolve(data),
  } as Response);
}
it("requires fingerprint acceptance before submitting shared credentials", async () => {
  const started = vi.fn();
  vi.mocked(fetch).mockImplementation(() => respond({ id: "operation-1" }));
  render(
    <ConnectionForm
      identities={[identity]}
      onStarted={started}
    />,
  );
  const submit = screen.getByRole("button", {
    name: "Install and configure workers",
  }) as HTMLButtonElement;
  expect(submit.disabled).toBe(true);
  fireEvent.click(
    screen.getByLabelText("I verified and trust this host fingerprint"),
  );
  fireEvent.change(screen.getByLabelText("Shared SSH password"), {
    target: { value: "test-password" },
  });
  fireEvent.click(submit);
  await waitFor(() => expect(started).toHaveBeenCalledWith("operation-1"));
  const body = JSON.parse(vi.mocked(fetch).mock.calls[0][1]!.body as string);
  expect(body.password).toBe("test-password");
  expect(body.nodes[0].trust).toBe(true);
  expect(body.storage_server).toBeUndefined();
  expect(screen.queryByLabelText("NFS storage server")).toBeNull();
  expect(
    (screen.getByLabelText("Shared SSH password") as HTMLInputElement).value,
  ).toBe("");
  expect(localStorage.length).toBe(0);
});
it("blocks changed host fingerprints", () => {
  render(
    <ConnectionForm
      identities={[{ ...identity, trust: "changed" }]}
      onStarted={() => {}}
    />,
  );
  expect(
    (
      screen.getByRole("button", {
        name: "Install and configure workers",
      }) as HTMLButtonElement
    ).disabled,
  ).toBe(true);
  expect(screen.getByRole("alert").textContent).toContain("Host key changed");
});
it("offers individual usernames and separate sudo credentials", async () => {
  vi.mocked(fetch).mockImplementation(() =>
    respond({ detail: "Authentication failed" }, false),
  );
  render(
    <ConnectionForm
      identities={[{ ...identity, trust: "known" }]}
      onStarted={() => {}}
    />,
  );
  fireEvent.change(screen.getByLabelText("Username for 10.0.0.2"), {
    target: { value: "rana" },
  });
  fireEvent.click(screen.getByLabelText("Use the SSH password for sudo"));
  fireEvent.change(screen.getByLabelText("Sudo password"), {
    target: { value: "sudo-secret" },
  });
  fireEvent.click(
    screen.getByRole("button", { name: "Install and configure workers" }),
  );
  await screen.findByRole("alert");
  const body = JSON.parse(vi.mocked(fetch).mock.calls[0][1]!.body as string);
  expect(body.nodes[0].username).toBe("rana");
  expect(body.sudo_password).toBe("sudo-secret");
  expect(
    (screen.getByLabelText("Sudo password") as HTMLInputElement).value,
  ).toBe("");
});
it("only enables candidate selection for non-controller SSH hosts", async () => {
  vi.mocked(fetch).mockImplementation(() =>
    respond({
      hosts: [
        {
          ip: "10.0.0.1",
          hostname: "controller",
          selectable: false,
          is_controller: true,
          ssh_available: true,
        },
        {
          ip: "10.0.0.2",
          hostname: "pi02",
          selectable: true,
          ssh_available: true,
        },
      ],
      scanned_at: 10,
      subnet: "10.0.0.0/24",
    }),
  );
  render(<DiscoveryView onScan={() => {}} />);
  const select = await screen.findByLabelText("Select pi02");
  expect(
    (screen.getByLabelText("Select controller") as HTMLInputElement).disabled,
  ).toBe(true);
  fireEvent.click(select);
  expect(
    (
      screen.getByRole("button", {
        name: "Configure selected (1)",
      }) as HTMLButtonElement
    ).disabled,
  ).toBe(false);
});

it("keeps completed operation history visible after returning to discovery", async () => {
  vi.mocked(fetch).mockImplementation((url) =>
    respond(
      String(url).includes("/operations/")
        ? {
            id: "previous-operation",
            status: "completed",
            nodes: [
              {
                ip: "10.0.0.2",
                hostname: "pi02",
                status: "ready",
                steps: {
                  ssh: "completed",
                  preflight: "completed",
                  dependencies: "completed",
                  storage: "completed",
                  daemon: "completed",
                  verify: "completed",
                  register: "completed",
                },
              },
            ],
          }
        : {
            hosts: [],
            scanned_at: 0,
            last_operation: "previous-operation",
            active_operation: null,
          },
    ),
  );
  render(<DiscoveryView onScan={() => {}} />);
  await screen.findByText("Worker setup progress");
  await screen.findByText("pi02");
  expect(
    vi
      .mocked(fetch)
      .mock.calls.filter(([url]) => String(url).includes("/candidates")).length,
  ).toBe(1);
});

it("shows the actual failed command output in a node workflow", async () => {
  vi.mocked(fetch).mockImplementation(url => respond(String(url).includes("/operations/") ? {
    id: "failed-op", status: "failed", nodes: [{ ip: "10.0.0.2", hostname: "pi03", status: "failed",
      steps: { ssh: "completed", preflight: "completed", dependencies: "failed" },
      error: "pip exited 1: No matching distribution found for torch", log_text: "Collecting torch\nERROR: No matching distribution",
      step_output: { dependencies: "Collecting torch\nERROR: No matching distribution" },
    }],
  } : { hosts: [], last_operation: "failed-op" }));
  render(<DiscoveryView onScan={() => {}} />);
  await screen.findByText("pip exited 1: No matching distribution found for torch");
  expect(screen.getByLabelText("pi03 Dependencies: failed")).toBeTruthy();
  expect(screen.getByLabelText("pi03 · Dependencies").textContent).toContain("ERROR: No matching distribution");
  expect(screen.getByRole("link", { name: "Download log" }).getAttribute("href")).toContain("/nodes/10.0.0.2/log");
});

it("stops only the selected node and shows cancellation after acknowledgement", async () => {
  const nodes = ["pi03", "pi02"].map((hostname, i) => ({
    ip: `10.0.0.${i + 2}`, hostname, status: "running",
    steps: { ssh: "completed", dependencies: "running", register: "pending" },
    log_text: "Installing torch…", step_output: { dependencies: "Installing torch…" },
  }));
  vi.mocked(fetch).mockImplementation((url, options) => {
    const path = String(url);
    if (path.endsWith("/nodes/10.0.0.2/stop")) {
      expect(options?.method).toBe("POST");
      nodes[0].status = "cancelled";
      nodes[0].steps.dependencies = "cancelled";
      nodes[0].steps.register = "skipped";
      return respond({ status: "stopping" });
    }
    return respond(path.includes("/operations/") ? { id: "op", status: "running", nodes: structuredClone(nodes) }
      : { hosts: [], active_operation: "op" });
  });
  render(<DiscoveryView onScan={() => {}} />);
  fireEvent.click(await screen.findByRole("button", { name: "Stop installation on pi03" }));
  await screen.findByLabelText("pi03 Dependencies: cancelled");
  expect(screen.queryByRole("button", { name: "Stop installation on pi03" })).toBeNull();
  expect(screen.getByRole("button", { name: "Stop installation on pi02" })).toBeTruthy();
  expect(screen.getByLabelText("pi02 Dependencies: running")).toBeTruthy();
});
