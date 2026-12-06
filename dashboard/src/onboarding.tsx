import { useEffect, useState } from "react";
import { Circle, CircleDot, LoaderCircle, XCircle, Network, Search, ShieldCheck, Square } from "lucide-react";
import { api, usePoll } from "./api";
import { LogConsole } from "./monitoring";
import { Badge, Empty, LoadState, Modal, Notice, Panel, Spinner, Table } from "./ui";
import { ClusterSharingPanel } from "./setup";

type Candidate = {
  ip: string;
  hostname: string;
  ssh_available: boolean;
  is_controller: boolean;
  is_optimus_worker: boolean;
  selectable: boolean;
  status?: string;
  managed_by?: string | null;
};
type Candidates = {
  hosts: Candidate[];
  storage_server: string;
  dataset_export: string;
  checkpoint_export: string;
  scanned_at: number;
  subnet: string;
  active_operation: string | null;
  last_operation?: string | null;
  warnings?: string[];
};
type Identity = {
  ip: string;
  hostname: string;
  fingerprint?: string;
  key_type?: string;
  trust?: "known" | "unknown" | "changed";
  error?: string;
};
type OperationNode = {
  ip: string;
  hostname: string;
  status: string;
  steps: Record<string, string>;
  error?: string;
  log_text?: string;
  stop_requested?: boolean;
  stop_error?: string;
  log_truncated?: boolean;
  step_output?: Record<string, string>;
  step_started_at?: Record<string, number>;
  step_finished_at?: Record<string, number>;
  identity?: { hostname: string; architecture: string; python: string };
};
type Operation = { id: string; status: string; action?: string; nodes: OperationNode[] };
export type MaintenancePlan = {
  approval_token: string; action: "reinitialize" | "uninstall"; confirmation: string;
  hosts: Identity[]; paths: string[]; root: string; repository: string;
  services: string[]; packages: string[]; legacy: string; storage_server: string;
};
const stages = [
  ["ssh", "SSH"],
  ["preflight", "Preflight"],
  ["uninstall", "Remove installation"],
  ["resources", "Check resources"],
  ["repository", "Sync repository"],
  ["dependencies", "Dependencies"],
  ["storage", "Storage"],
  ["daemon", "Daemon"],
  ["verify", "Verify"],
  ["register", "Register"],
];
const post = (body: unknown) => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export function DiscoveryView({ onScan }: { onScan: () => void }) {
  const poll = usePoll<Candidates>("/api/onboarding/candidates");
  const [snapshot, setSnapshot] = useState<Candidates>();
  const [selected, setSelected] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [identities, setIdentities] = useState<Identity[]>();
  const [operation, setOperation] = useState<string>();
  const data = snapshot ?? poll.data;
  const operationId =
    operation ?? poll.data?.active_operation ?? poll.data?.last_operation;
  async function scan() {
    setBusy(true);
    setError("");
    try {
      const result = await api<Candidates>("/api/onboarding/scan", {
        method: "POST",
        signal: AbortSignal.timeout(300000),
      });
      setSnapshot(result);
      setSelected([]);
      poll.refresh();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }
  async function inspect() {
    setBusy(true);
    setError("");
    try {
      const result = await api<{ hosts: Identity[] }>(
        "/api/onboarding/inspect",
        post({ ips: selected }),
      );
      setIdentities(result.hosts);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }
  return (
    <>
      <div className="discovery-banner">
        <span className="discovery-icon">
          <Network size={30} />
        </span>
        <div>
          <h2>Find and configure your workers</h2>
          <p>
            Discover SSH-capable nodes, select your Pis, then install and verify
            Optimus through Fabric.
          </p>
        </div>
        <button
          className="button primary"
          onClick={scan}
          disabled={busy || !!poll.data?.active_operation}
        >
          {busy ? <Spinner /> : <Search size={17} />}
          {busy ? "Working…" : "Scan LAN"}
        </button>
      </div>
      <ConfigurationSummary />
      {error && <Notice tone="error">{error}</Notice>}
      <LoadState {...poll} retry={poll.refresh} />
      {data?.warnings?.map((w) => (
        <Notice key={w}>{w}</Notice>
      ))}
      <Panel
        title="LAN candidates"
        description={
          data?.scanned_at
            ? `Scanned ${new Date(data.scanned_at * 1000).toLocaleTimeString()} · ${data.subnet}. Candidates are not enrolled automatically.`
            : "Scan the LAN to find new and existing workers."
        }
        action={
          <button
            className="button primary"
            onClick={inspect}
            disabled={!selected.length || busy || !!poll.data?.active_operation}
          >
            {busy && <Spinner />}
            Configure selected ({selected.length})
          </button>
        }
      >
        {data?.hosts.length ? (
          <Table
            headers={[
              "Select",
              "Hostname",
              "Address",
              "SSH",
              "Optimus",
              "Role",
            ]}
          >
            {data.hosts.map((h) => (
              <tr key={h.ip}>
                <td>
                  <input
                    type="checkbox"
                    aria-label={`Select ${h.hostname}`}
                    checked={selected.includes(h.ip)}
                    disabled={
                      !h.selectable || busy || !!poll.data?.active_operation
                    }
                    onChange={(e) =>
                      setSelected((current) =>
                        e.target.checked
                          ? [...current, h.ip]
                          : current.filter((ip) => ip !== h.ip),
                      )
                    }
                  />
                </td>
                <td>
                  <strong>{h.hostname}</strong>
                </td>
                <td>
                  <code>{h.ip}</code>
                </td>
                <td>{h.ssh_available ? "Reachable" : "Unavailable"}</td>
                <td>
                  {h.is_optimus_worker ? (
                    <Badge status={h.status ?? "AVAILABLE"} />
                  ) : h.managed_by ? (
                    <span className="inline-warning">Managed by {h.managed_by}</span>
                  ) : (
                    <span className="muted">Not installed / not verified</span>
                  )}
                </td>
                <td>
                  {h.is_controller
                    ? "This controller"
                    : h.selectable
                      ? "Worker candidate"
                      : "LAN device"}
                </td>
              </tr>
            ))}
          </Table>
        ) : (
          !poll.loading && (
            <Empty title="No candidates discovered">
              Scan your LAN. Pis must already be booted, connected, and
              SSH-enabled. Install nmap and avahi-utils on this controller.
            </Empty>
          )
        )}
      </Panel>
      {data?.storage_server && (
        <p className="muted onboarding-note">
          Storage source: <strong>{data.storage_server}</strong> · datasets{" "}
          <code>{data.dataset_export}</code> · checkpoints{" "}
          <code>{data.checkpoint_export}</code>
        </p>
      )}
      {operationId && (
        <OperationProgress
          id={operationId}
          onReady={() => setSnapshot(undefined)}
          onRefreshCluster={onScan}
        />
      )}
      <ClusterSharingPanel onJoined={() => { poll.refresh(); onScan(); }} />
      {identities && (
        <Modal
          title="Configure worker nodes"
          onClose={() => setIdentities(undefined)}
        >
          <ConnectionForm
            identities={identities}
            takeover={(data?.hosts ?? [])
              .filter((h) => h.managed_by && identities.some((i) => i.ip === h.ip))
              .map((h) => `${h.hostname} (${h.managed_by})`)}
            onStarted={(id) => {
              setOperation(id);
              setIdentities(undefined);
              poll.refresh();
            }}
          />
        </Modal>
      )}
    </>
  );
}

export function ConnectionForm({
  identities,
  onStarted,
  maintenance,
  takeover = [],
}: {
  identities: Identity[];
  onStarted: (id: string) => void;
  maintenance?: MaintenancePlan;
  takeover?: string[];
}) {
  const [takeOver, setTakeOver] = useState(false);
  const [username, setUsername] = useState("pi");
  const [password, setPassword] = useState("");
  const [sudoPassword, setSudoPassword] = useState("");
  const [sameSudo, setSameSudo] = useState(true);
  const [overrides, setOverrides] = useState<Record<string, string>>({});
  const [accepted, setAccepted] = useState<Record<string, boolean>>({});
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [confirmation, setConfirmation] = useState("");
  const blocked =
    (!maintenance && takeover.length > 0 && !takeOver) ||
    identities.some(
      (h) =>
        h.error ||
        h.trust === "changed" ||
        (h.trust === "unknown" && !accepted[h.ip]),
    );
  async function provision(event: React.FormEvent) {
    event.preventDefault();
    if (blocked || (maintenance && confirmation !== maintenance.confirmation)) return;
    setBusy(true);
    setError("");
    try {
      const result = await api<Operation>(
        maintenance ? "/api/onboarding/maintenance" : "/api/onboarding/provision",
        post({
          ...(maintenance ? { action: maintenance.action, approval_token: maintenance.approval_token, confirmation } : {}),
          username,
          password: password || null,
          same_sudo_password: sameSudo,
          sudo_password: sudoPassword || null,
          ...(maintenance ? {} : { replace_storage: takeOver }),
          nodes: identities.map((h) => ({
            ip: h.ip,
            username: overrides[h.ip] || null,
            fingerprint: h.fingerprint,
            trust: h.trust === "known" || !!accepted[h.ip],
          })),
        }),
      );
      onStarted(result.id);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setPassword("");
      setSudoPassword("");
      setBusy(false);
    }
  }
  return (
    <form className="onboarding-form" onSubmit={provision}>
      <div className="connection-intro">
        <ShieldCheck size={22} />
        <p>
          {maintenance ? "Review the exact targets and removal scope, verify SSH identities, then provide credentials and typed approval." : "Fabric runs on this controller. Each selected worker receives the installer, a local virtual environment, and its daemon configuration."}
        </p>
      </div>
      {maintenance && <div className="maintenance-plan">
        <Notice tone="error">{maintenance.action === "uninstall" ? "Uninstall" : "Re-initialize"} {maintenance.hosts.length} node(s). This stops Optimus services and their training jobs and permanently removes local installation files, logs, caches, and the private Python environment{maintenance.action === "reinitialize" ? ", then reinstalls and enables Optimus" : ""}.</Notice>
        <dl className="config-summary"><div><dt>Paths removed on each node</dt><dd>{maintenance.paths.join(", ")}</dd></div><div><dt>Services</dt><dd>{maintenance.services.join(", ")}</dd></div><div><dt>Repository</dt><dd>{maintenance.repository}</dd></div></dl>
        <p>{maintenance.legacy}</p><p>Shared NFS data is preserved by unmounting first. Only OS packages recorded as installed by Optimus are removed, and shared dependencies are retained. Candidate packages: {maintenance.packages.join(", ")}.</p>
      </div>}
      <h3>1. Verify SSH host identity</h3>
      <p className="muted">
        Compare unknown fingerprints with the Pi’s host-key fingerprint through
        a trusted channel. Changed keys must be resolved before installation.
      </p>
      {identities.map((h) => (
        <div className="fingerprint-card" key={h.ip}>
          <div className="section-title">
            <strong>
              {h.hostname} · {h.ip}
            </strong>
            <Badge
              status={
                h.error || h.trust === "changed"
                  ? "ERROR"
                  : h.trust === "known"
                    ? "AVAILABLE"
                    : "UNCONFIRMED"
              }
            />
          </div>
          {h.error ? (
            <Notice tone="error">{h.error}</Notice>
          ) : (
            <>
              <code className="fingerprint">
                {h.key_type} {h.fingerprint}
              </code>
              {h.trust === "changed" ? (
                <Notice tone="error">
                  Host key changed. Verify this device and correct the
                  controller’s known_hosts entry. Provisioning is blocked.
                </Notice>
              ) : h.trust === "unknown" ? (
                <label className="check-label">
                  <input
                    type="checkbox"
                    checked={!!accepted[h.ip]}
                    onChange={(e) =>
                      setAccepted({ ...accepted, [h.ip]: e.target.checked })
                    }
                  />
                  I verified and trust this host fingerprint
                </label>
              ) : (
                <p className="muted">Matches the controller’s known hosts.</p>
              )}
            </>
          )}
          <label className="field">
            Username override (optional)
            <input
              aria-label={`Username for ${h.ip}`}
              value={overrides[h.ip] ?? ""}
              placeholder="Use shared username"
              pattern="[a-z_][a-z0-9_-]*[$]?"
              onChange={(e) =>
                setOverrides({ ...overrides, [h.ip]: e.target.value })
              }
            />
          </label>
        </div>
      ))}
      {!maintenance && takeover.length > 0 && (
        <Notice>
          <div className="takeover-notice">
            <span>
              <strong>Owned by another controller:</strong> {takeover.join(", ")}. Taking over
              points these workers at this PC: their old storage mounts are detached (data on
              the other controller is untouched) and that controller loses access.
            </span>
            <label className="check-label">
              <input type="checkbox" checked={takeOver} onChange={(e) => setTakeOver(e.target.checked)} />
              Take over these workers
            </label>
          </div>
        </Notice>
      )}
      <h3>2. Connect and provision</h3>
      <div className="form-grid">
        <label className="field">
          Shared SSH username
          <input
            required
            autoComplete="username"
            value={username}
            pattern="[a-z_][a-z0-9_-]*[$]?"
            maxLength={32}
            onChange={(e) => setUsername(e.target.value)}
          />
        </label>
        <label className="field">
          Shared SSH password
          <input
            type="password"
            autoComplete="off"
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            placeholder="Leave empty for SSH keys / agent"
          />
        </label>
      </div>
      <label className="check-label">
        <input
          type="checkbox"
          checked={sameSudo}
          onChange={(e) => setSameSudo(e.target.checked)}
        />
        Use the SSH password for sudo
      </label>
      {!sameSudo && (
        <label className="field">
          Sudo password
          <input
            type="password"
            autoComplete="off"
            value={sudoPassword}
            onChange={(e) => setSudoPassword(e.target.value)}
            placeholder="Leave empty for passwordless sudo"
          />
        </label>
      )}
      <p className="muted">
        Prepare this PC (Storage &amp; data) first so the dataset and checkpoint
        exports exist; workers are granted access to them automatically. Your
        training code is sent with each job, so nothing else needs copying.
      </p>
      <p className="muted">
        Passwords are used in memory for this operation and cleared after
        submission. Run onboarding from the localhost dashboard on this PC, or
        use an SSH tunnel.
      </p>
      {error && <Notice tone="error">{error}</Notice>}
      {maintenance && <label className="field">Type {maintenance.confirmation} to approve this action<input aria-label="Maintenance approval" value={confirmation} onChange={e => setConfirmation(e.target.value)} autoComplete="off" /></label>}
      <div className="form-actions">
        <span className="muted">
          {identities.length} selected workers · sudo required
        </span>
        <button
          type="submit"
          className="button primary"
          disabled={blocked || busy || !!maintenance && confirmation !== maintenance.confirmation}
        >
          {busy && <Spinner />}{busy ? "Starting…" : maintenance ? maintenance.action === "uninstall" ? "Approve and uninstall" : "Approve and re-initialize" : "Install and configure workers"}
        </button>
      </div>
    </form>
  );
}

export function OperationProgress({
  id,
  onReady,
  onRefreshCluster,
}: {
  id: string;
  onReady: () => void;
  onRefreshCluster: () => void;
}) {
  const poll = usePoll<Operation>(
    `/api/onboarding/operations/${encodeURIComponent(id)}`,
    1000,
    { stopOnNotFound: true },
  );
  const status = poll.data?.status;
  useEffect(() => {
    if (status && status !== "running") onReady();
  }, [status]);
  if (poll.notFound)
    return (
      <Notice>
        Previous operation history is no longer available, usually because the
        backend restarted. Monitoring this operation has stopped. Check the nodes
        before retrying; remote installation commands may still be running. A new
        maintenance action requires fresh approval.
      </Notice>
    );
  return (
    <Panel
      title="Worker setup progress"
      description="You can navigate away while setup runs. Restarting the backend clears live operation history; remote commands may continue."
      action={
        <button className="button secondary" onClick={onRefreshCluster}>
          Refresh dashboard
        </button>
      }
    >
      <LoadState {...poll} retry={poll.refresh} />
      {poll.data && (
        <>
          <div className="setup-summary">
            <Badge
              status={
                status === "running"
                  ? "JOB_RUNNING"
                  : status === "completed"
                    ? "JOB_COMPLETED"
                    : status === "cancelled"
                      ? "CANCELLED"
                    : status === "failed"
                      ? "JOB_FAILED"
                      : "UNCONFIRMED"
              }
            />
            <span>
              {poll.data.action === "uninstall" ? "Successfully uninstalled workers are removed from the cluster. Failed nodes retain their logs and can be retried." : "Successful workers are registered individually. Failed workers can be selected and retried."}
            </span>
          </div>
          <div className="workflow-nodes">
            {poll.data.nodes.map(n => <NodeWorkflow key={n.ip} node={n} action={poll.data?.action} operationId={id} refresh={poll.refresh} />)}
          </div>
        </>
      )}
    </Panel>
  );
}

function NodeWorkflow({ node: n, operationId, refresh, action }: { node: OperationNode; operationId: string; refresh: () => void; action?: string }) {
  const [selected, setSelected] = useState<string>();
  const [stopping, setStopping] = useState(false);
  const [stopError, setStopError] = useState("");
  const cancellable = ["pending", "running", "stopping"].includes(n.status);
  const waitingForStop = n.status === "stopping" && !n.stop_error;
  async function stop() {
    setStopping(true);
    setStopError("");
    try {
      await api(`/api/onboarding/operations/${encodeURIComponent(operationId)}/nodes/${encodeURIComponent(n.ip)}/stop`, { method: "POST" });
      refresh();
    } catch (error) {
      setStopError(error instanceof Error ? error.message : String(error));
      refresh();
    } finally {
      setStopping(false);
    }
  }
  const current = stages.find(([step]) => n.steps[step] === "failed")?.[0]
    ?? stages.find(([step]) => n.steps[step] === "running")?.[0] ?? "all";
  const active = selected ?? current;
  return <article className="workflow-node">
    <div className="workflow-heading"><div><h3>{n.identity?.hostname ?? n.hostname}</h3><small>{n.ip}{n.identity ? ` · ${n.identity.architecture} · Python ${n.identity.python}` : ""}</small></div>
      <div className="workflow-actions"><Badge status={n.status === "ready" ? action === "uninstall" ? "UNINSTALLED" : "AVAILABLE" : n.status === "failed" ? "ERROR" : n.status === "cancelled" ? "CANCELLED" : n.status === "stopping" ? "STOPPING" : n.status === "running" ? "JOB_RUNNING" : "PENDING"} />
        {cancellable && <button className="button danger" onClick={stop} disabled={stopping || waitingForStop} aria-label={`Stop installation on ${n.hostname}`} title="Send SIGINT (Ctrl+C) to this node's installer and cancel subsequent steps">
          {stopping || waitingForStop ? <LoaderCircle size={15} className="spin" /> : <Square size={15} />}
          {stopping || waitingForStop ? "Stopping…" : n.stop_error ? "Retry stop" : "Stop"}
        </button>}
      </div>
    </div>
    {(stopError || n.stop_error) && <div className="inset"><Notice tone="error">{stopError || n.stop_error}</Notice></div>}
    {n.status === "stopping" && <p className="inset muted">Stop requested. Waiting for the installer on this node to exit.</p>}
    {n.error && <div className="inset"><Notice tone="error"><pre className="installation-error">{n.error}</pre></Notice></div>}
    <div className="workflow-layout">
      <div className="workflow-steps" aria-label={`${n.hostname} installation steps`}>
        {stages.filter(([step]) => step !== "uninstall" || step in n.steps).filter(([step]) => !('uninstall' in n.steps) || step in n.steps).map(([step, label]) => {
          const state = n.steps[step] ?? "pending";
          const started = n.step_started_at?.[step];
          const ended = n.step_finished_at?.[step] ?? Date.now() / 1000;
          const Icon = state === "running" ? LoaderCircle : state === "failed" ? XCircle : state === "completed" ? CircleDot : state === "cancelled" ? Square : Circle;
          return <button key={step} className={`workflow-step ${state} ${active === step ? "selected" : ""}`} onClick={() => setSelected(step)} aria-label={`${n.hostname} ${label}: ${state}`}>
            <Icon size={17} className={state === "running" ? "spin" : ""} /><span>{label}<small>{state}</small></span>
            {started && <small>{Math.max(0, Math.round(ended - started))}s</small>}
          </button>;
        })}
        <button className={`workflow-step ${active === "all" ? "selected" : ""}`} onClick={() => setSelected("all")}>All output</button>
        {selected && <button className="text-button" onClick={() => setSelected(undefined)}>Follow active step</button>}
      </div>
      <LogConsole label={active === "all" ? `${n.hostname} installation output` : `${n.hostname} · ${stages.find(([step]) => step === active)?.[1]}`}
        text={active === "all" ? n.log_text ?? "" : n.step_output?.[active] ?? ""}
        truncated={n.log_truncated}
        download={`/api/onboarding/operations/${encodeURIComponent(operationId)}/nodes/${encodeURIComponent(n.ip)}/log`} />
    </div>
  </article>;
}

function ConfigurationSummary() {
  const poll = usePoll<{
    config_path: string;
    network: {
      interface: string;
      address: string;
      subnet: string;
      gateway: string;
      gateway_hostname: string;
    };
    worker_api_port: number;
    nfs_server: string;
    worker_dataset_mount: string;
    worker_checkpoint_mount: string;
    warnings: string[];
  }>("/api/config", 10000);
  return (
    <Panel
      title="Active configuration"
      description="API and NFS setup read the same generated config.yaml. Generate config.yaml in the top bar to resweep the current network."
    >
      <LoadState {...poll} retry={poll.refresh} />
      {poll.data?.network && (
        <>
          <dl className="config-summary">
            {Object.entries({
              "Config file": poll.data.config_path,
              "LAN interface": poll.data.network.interface,
              "Controller address": poll.data.network.address,
              Subnet: poll.data.network.subnet,
              Gateway: poll.data.network.gateway,
              "Gateway hostname": poll.data.network.gateway_hostname,
              "Worker API port": String(poll.data.worker_api_port),
              "NFS server": poll.data.nfs_server,
              "Worker dataset mount": poll.data.worker_dataset_mount,
              "Worker checkpoint mount": poll.data.worker_checkpoint_mount,
            }).map(([label, value]) => (
              <div key={label}>
                <dt>{label}</dt>
                <dd>
                  <code>{value || "Not detected"}</code>
                </dd>
              </div>
            ))}
          </dl>
          {(poll.data.warnings ?? []).map((w) => (
            <div className="inset" key={w}>
              <Notice>{w}</Notice>
            </div>
          ))}
        </>
      )}
    </Panel>
  );
}
