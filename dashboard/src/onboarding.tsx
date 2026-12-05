import { useEffect, useState } from "react";
import { Check, Network, Search, ShieldCheck } from "lucide-react";
import { api, usePoll } from "./api";
import { Badge, Empty, LoadState, Modal, Notice, Panel, Table } from "./ui";

type Candidate = {
  ip: string;
  hostname: string;
  ssh_available: boolean;
  is_controller: boolean;
  is_optimus_worker: boolean;
  selectable: boolean;
  status?: string;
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
  identity?: { hostname: string; architecture: string; python: string };
};
type Operation = { id: string; status: string; nodes: OperationNode[] };
const stages = [
  ["ssh", "SSH"],
  ["preflight", "Preflight"],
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
          <Search size={17} />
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
      {identities && (
        <Modal
          title="Configure worker nodes"
          onClose={() => setIdentities(undefined)}
        >
          <ConnectionForm
            identities={identities}
            storage={data?.storage_server ?? ""}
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
  storage,
  onStarted,
}: {
  identities: Identity[];
  storage: string;
  onStarted: (id: string) => void;
}) {
  const [username, setUsername] = useState("pi");
  const [password, setPassword] = useState("");
  const [sudoPassword, setSudoPassword] = useState("");
  const [sameSudo, setSameSudo] = useState(true);
  const [server, setServer] = useState(storage);
  const [overrides, setOverrides] = useState<Record<string, string>>({});
  const [accepted, setAccepted] = useState<Record<string, boolean>>({});
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const blocked = identities.some(
    (h) =>
      h.error ||
      h.trust === "changed" ||
      (h.trust === "unknown" && !accepted[h.ip]),
  );
  async function provision(event: React.FormEvent) {
    event.preventDefault();
    if (blocked) return;
    setBusy(true);
    setError("");
    try {
      const result = await api<Operation>(
        "/api/onboarding/provision",
        post({
          username,
          password: password || null,
          same_sudo_password: sameSudo,
          sudo_password: sudoPassword || null,
          storage_server: server,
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
          Fabric runs on this controller. Each selected worker receives the
          installer, a local virtual environment, and its daemon configuration.
        </p>
      </div>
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
      <label className="field">
        NFS storage server
        <input
          required
          value={server}
          pattern="[A-Za-z0-9_.-]+"
          onChange={(e) => setServer(e.target.value)}
          placeholder="Storage server IP or hostname"
        />
      </label>
      <p className="muted">
        Dataset and checkpoint exports must already exist. Existing active
        mounts from another source are left intact and reported as a setup
        failure. Place custom Python training modules in{" "}
        <code>worker-code/</code> on the controller before provisioning.
      </p>
      <p className="muted">
        Passwords are used in memory for this operation and cleared after
        submission. Run onboarding from the localhost dashboard on this PC, or
        use an SSH tunnel.
      </p>
      {error && <Notice tone="error">{error}</Notice>}
      <div className="form-actions">
        <span className="muted">
          {identities.length} selected workers · sudo required
        </span>
        <button
          type="submit"
          className="button primary"
          disabled={blocked || busy}
        >
          {busy ? "Starting…" : "Install and configure workers"}
        </button>
      </div>
    </form>
  );
}

function OperationProgress({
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
  );
  const status = poll.data?.status;
  useEffect(() => {
    if (status && status !== "running") onReady();
  }, [status]);
  return (
    <Panel
      title="Worker setup progress"
      description="You can navigate away; setup continues in this controller process. Restarting the controller interrupts it."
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
                    : status === "failed"
                      ? "JOB_FAILED"
                      : "UNCONFIRMED"
              }
            />
            <span>
              Successful workers are registered individually. Failed workers can
              be selected and retried.
            </span>
          </div>
          <Table headers={["Node", ...stages.map((s) => s[1]), "Result"]}>
            {poll.data.nodes.map((n) => (
              <tr key={n.ip}>
                <td>
                  <strong>{n.hostname}</strong>
                  <small>{n.ip}</small>
                  {n.identity && (
                    <small>
                      {n.identity.architecture} · Python {n.identity.python}
                    </small>
                  )}
                </td>
                {stages.map(([step, label]) => (
                  <td key={step}>
                    <span
                      className={`setup-step ${n.steps[step]}`}
                      aria-label={`${n.hostname} ${label}: ${n.steps[step]}`}
                    >
                      {n.steps[step] === "completed" ? (
                        <Check size={16} />
                      ) : n.steps[step] === "running" ? (
                        "Running…"
                      ) : n.steps[step] === "failed" ? (
                        "Failed"
                      ) : (
                        "—"
                      )}
                    </span>
                  </td>
                ))}
                <td>
                  <Badge
                    status={
                      n.status === "ready"
                        ? "AVAILABLE"
                        : n.status === "failed"
                          ? "ERROR"
                          : n.status === "running"
                            ? "JOB_RUNNING"
                            : "PENDING"
                    }
                  />
                </td>
              </tr>
            ))}
          </Table>
          {poll.data.nodes
            .filter((n) => n.error)
            .map((n) => (
              <div className="inset" key={n.ip}>
                <Notice tone="error">
                  <strong>{n.hostname}:</strong> {n.error}
                </Notice>
              </div>
            ))}
        </>
      )}
    </Panel>
  );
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
