// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { ClusterSharingPanel, ControllerSetupPanel } from "./setup";
import { ConnectionForm } from "./onboarding";

const notReady = {
  mode: "host",
  ready: false,
  storage_server: "this PC",
  subnet: "192.168.0.0/24",
  checks: [
    { id: "dir:datasets", label: "datasets folder /opt/optimus/datasets", ok: false, detail: "missing" },
    { id: "export:datasets", label: "NFS export /opt/optimus/datasets", ok: false, detail: "not exported" },
  ],
};
const ready = { ...notReady, ready: true, checks: notReady.checks.map((c) => ({ ...c, ok: true, detail: "ready" })) };
let calls: { url: string; init?: RequestInit }[] = [];

function respond(body: unknown) {
  return Promise.resolve({ ok: true, json: () => Promise.resolve(body) } as Response);
}

beforeEach(() => {
  calls = [];
  Object.defineProperty(document, "hidden", { configurable: true, value: false });
  vi.stubGlobal(
    "fetch",
    vi.fn((url: string, init?: RequestInit) => {
      calls.push({ url: String(url), init });
      if (String(url).includes("/api/controller/prepare"))
        return respond({ ok: true, output: "::step:: directories", steps: [{ name: "directories", status: "completed" }], status: ready });
      if (String(url).includes("/api/controller/status")) return respond(notReady);
      if (String(url).includes("/api/cluster/invite")) return respond({ token: "optimus1.abc" });
      if (String(url).includes("/api/cluster/join"))
        return respond({ cluster_name: "optimus", workers: ["pi02.local"], storage_server: "rana.local" });
      return respond({});
    }),
  );
});
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

it("prepares this PC with a one-time sudo password and shows readiness", async () => {
  render(<ControllerSetupPanel />);
  expect(await screen.findByText(/datasets folder \/opt\/optimus\/datasets/)).toBeTruthy();
  const password = screen.getByLabelText(/sudo password/i) as HTMLInputElement;
  fireEvent.change(password, { target: { value: "s3cret" } });
  fireEvent.click(screen.getByRole("button", { name: /Prepare this PC/ }));
  await screen.findByText(/Controller prepared: directories/);
  const prepare = calls.find((c) => c.url.includes("/api/controller/prepare"))!;
  expect(JSON.parse(String(prepare.init?.body))).toEqual({ sudo_password: "s3cret" });
  expect(password.value).toBe(""); // cleared after submission
});

it("compact setup card hides once the controller is ready", async () => {
  vi.stubGlobal("fetch", vi.fn(() => respond(ready)));
  const { container } = render(<ControllerSetupPanel compact />);
  await waitFor(() => expect(container.textContent).toBe(""));
});

it("creates an invite token and joins a cluster", async () => {
  const joined = vi.fn();
  render(<ClusterSharingPanel onJoined={joined} />);
  fireEvent.click(screen.getByRole("button", { name: /Create invite token/ }));
  expect(await screen.findByText("optimus1.abc")).toBeTruthy();
  fireEvent.change(screen.getByLabelText("Invite token"), { target: { value: " optimus1.xyz " } });
  fireEvent.click(screen.getByRole("button", { name: "Join cluster" }));
  await screen.findByText(/Joined 'optimus' with 1 worker/);
  const join = calls.find((c) => c.url.includes("/api/cluster/join"))!;
  expect(JSON.parse(String(join.init?.body))).toEqual({ token: "optimus1.xyz" });
  expect(joined).toHaveBeenCalled();
});

it("requires explicit take-over for workers owned by another controller", async () => {
  render(
    <ConnectionForm
      identities={[{ ip: "192.168.0.110", hostname: "pi02.local", fingerprint: "SHA256:abcdefghijk", key_type: "ssh-ed25519", trust: "known" }]}
      takeover={["pi02.local (rana.local)"]}
      onStarted={() => {}}
    />,
  );
  const submit = screen.getByRole("button", { name: /Install and configure workers/ }) as HTMLButtonElement;
  expect(submit.disabled).toBe(true);
  fireEvent.click(screen.getByLabelText("Take over these workers"));
  expect(submit.disabled).toBe(false);
  fireEvent.click(submit);
  await waitFor(() => expect(calls.some((c) => c.url.includes("/api/onboarding/provision"))).toBe(true));
  const body = JSON.parse(String(calls.find((c) => c.url.includes("/api/onboarding/provision"))!.init?.body));
  expect(body.replace_storage).toBe(true);
});
