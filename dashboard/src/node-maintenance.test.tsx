// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { NodesView } from "./views";

const workers = ["pi02", "pi03"].map((hostname,i) => ({ hostname, worker_id: hostname, port: 45870,
  status: "AVAILABLE", cpu_percent: 0, ram_total_mb: 4096, ram_available_mb: 3000,
  cache_disk_available_gb: 20, temperature_c: 40, active_jobs: 0, uptime_seconds: 10,
  consecutive_failures: 0, ip: `10.0.0.${i+2}` }));

beforeEach(() => {
  HTMLDialogElement.prototype.showModal = function () { this.setAttribute("open", ""); };
  HTMLDialogElement.prototype.close = function () { this.removeAttribute("open"); };
  Object.defineProperty(document,"hidden",{ configurable:true,value:false });
  vi.stubGlobal("fetch", vi.fn((url,options) => {
    const path = String(url);
    let data: unknown = [];
    if (path === "/api/workers") data = workers;
    if (path === "/api/onboarding/candidates") data = {};
    if (path === "/api/onboarding/maintenance/plan") {
      const body = JSON.parse(options?.body as string);
      const targets = body.hostnames.length ? workers.filter(w => body.hostnames.includes(w.hostname)) : workers;
      data = { action: body.action, approval_token: "approval-token-12345", confirmation: `${body.action.toUpperCase()} ${targets.length} NODE${targets.length === 1 ? "" : "S"}`,
        hosts: targets.map(w => ({ ip:w.ip, hostname:w.hostname, fingerprint:"SHA256:verified-key", trust:"known" })),
        root:"/opt/optimus", repository:"/opt/optimus/repo", paths:["/opt/optimus","/etc/optimus/config.yaml"], services:["optimusd.service"], packages:["nfs-common"], storage_server:"controller.local", legacy:"Proven legacy service paths only." };
    }
    if (path === "/api/onboarding/maintenance") data = { id:"maintenance-op" };
    if (path.includes("/operations/")) data = { id:"maintenance-op", status:"completed", nodes:[] };
    return Promise.resolve({ ok:true,json:()=>Promise.resolve(data) } as Response);
  }));
});
afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

it("defaults to all nodes and requires typed approval before re-initializing", async () => {
  render(<NodesView />);
  const button = await screen.findByRole("button",{name:"Re-initialize All Nodes"});
  await waitFor(() => expect((button as HTMLButtonElement).disabled).toBe(false));
  fireEvent.click(button);
  const approve = await screen.findByRole("button",{name:"Approve and re-initialize"});
  expect((approve as HTMLButtonElement).disabled).toBe(true);
  expect(vi.mocked(fetch).mock.calls.some(([url]) => url === "/api/onboarding/maintenance")).toBe(false);
  fireEvent.change(screen.getByLabelText("Maintenance approval"),{target:{value:"yes"}});
  expect((approve as HTMLButtonElement).disabled).toBe(true);
  fireEvent.change(screen.getByLabelText("Maintenance approval"),{target:{value:"REINITIALIZE 2 NODES"}});
  fireEvent.click(approve);
  await waitFor(() => expect(vi.mocked(fetch).mock.calls.some(([url]) => url === "/api/onboarding/maintenance")).toBe(true));
  const request = vi.mocked(fetch).mock.calls.find(([url]) => url === "/api/onboarding/maintenance")!;
  const body = JSON.parse(request[1]?.body as string);
  expect(body.nodes.map((n: {ip:string}) => n.ip)).toEqual(["10.0.0.2","10.0.0.3"]);
  expect(body.approval_token).toBe("approval-token-12345");
});

it("limits uninstall to selected nodes and can dismiss approval without running it", async () => {
  render(<NodesView />);
  fireEvent.click(await screen.findByLabelText("Select node pi03"));
  fireEvent.click(screen.getByRole("button",{name:"Uninstall Selected Nodes (1)"}));
  await screen.findByRole("button",{name:"Approve and uninstall"});
  expect(screen.getByLabelText("Maintenance approval").parentElement?.textContent).toContain("UNINSTALL 1 NODE");
  const request = vi.mocked(fetch).mock.calls.find(([url]) => url === "/api/onboarding/maintenance/plan")!;
  expect(JSON.parse(request[1]?.body as string).hostnames).toEqual(["pi03"]);
  fireEvent.click(screen.getByRole("button",{name:"Close dialog"}));
  expect(vi.mocked(fetch).mock.calls.some(([url]) => url === "/api/onboarding/maintenance")).toBe(false);
});
