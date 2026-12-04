import { useState } from "react";
import {
  Activity,
  ArrowUpRight,
  Check,
  Database,
  HardDrive,
  Network,
  Search,
  Server,
  Terminal,
} from "lucide-react";
import { api, bytes, duration, number, usePoll } from "./api";
import type {
  Cache,
  Checkpoint,
  Checkpoints,
  Dataset,
  Host,
  Job,
  Observations,
  Overview,
  StorageNode,
  Worker,
} from "./types";
import {
  Badge,
  Empty,
  LoadState,
  Meter,
  Metric,
  Modal,
  Notice,
  Panel,
  Table,
} from "./ui";

type OverviewPoll = ReturnType<typeof usePoll<Overview>>;
export function OverviewView({
  overview,
  navigate,
}: {
  overview: OverviewPoll;
  navigate: (view: "nodes" | "jobs" | "checkpoints" | "storage") => void;
}) {
  const workers = usePoll<Worker[]>("/api/workers", 1000);
  const jobs = usePoll<Observations>("/api/jobs/observations");
  const o = overview.data;
  return (
    <>
      <LoadState {...overview} retry={overview.refresh} />
      <div className="metrics">
        <Metric
          label="Workers online"
          value={
            o
              ? `${o.available_workers + o.busy_workers} / ${o.total_workers}`
              : "—"
          }
          detail={`${o?.available_workers ?? 0} available for training`}
          icon={<Server size={19} />}
        />
        <Metric
          label="Running jobs"
          value={
            jobs.data
              ? jobs.data.jobs.filter(
                  (j) => j.status === "JOB_RUNNING" && !j.stale,
                ).length
              : "—"
          }
          detail="Observed across configured workers"
          icon={<Activity size={19} />}
        />
        <Metric
          label="Local dataset cache"
          value={o ? bytes(o.total_cached_bytes) : "—"}
          detail="Registered files on worker disks"
          icon={<Database size={19} />}
        />
        <Metric
          label="Workers unavailable"
          value={o?.unavailable_workers ?? "—"}
          detail="Check connectivity and daemon status"
          icon={<Network size={19} />}
        />
      </div>
      <div className="overview-grid">
        <Panel
          title="Worker health"
          description="Live resource usage on your training nodes"
          action={
            <button className="text-button" onClick={() => navigate("nodes")}>
              View nodes <ArrowUpRight size={15} />
            </button>
          }
        >
          <LoadState {...workers} retry={workers.refresh} />
          {workers.data?.length ? (
            <div className="node-grid">
              {workers.data.map((w) => (
                <NodeCard key={w.hostname} worker={w} />
              ))}
            </div>
          ) : (
            !workers.loading && (
              <Empty title="No workers configured">
                Open LAN discovery to find your Pis.
              </Empty>
            )
          )}
        </Panel>
        <Panel
          title="Cluster readiness"
          description="What to check before your next run"
        >
          <ul className="readiness">
            <li>
              <Check size={18} />
              <div>
                <strong>Controller</strong>
                <span>{o?.controller_hostname || "Connecting…"}</span>
              </div>
            </li>
            <li>
              <Server size={18} />
              <div>
                <strong>{o?.available_workers ?? 0} available workers</strong>
                <span>
                  {o?.unavailable_workers
                    ? `${o.unavailable_workers} need attention`
                    : "No unavailable workers reported"}
                </span>
              </div>
            </li>
            <li>
              <HardDrive size={18} />
              <div>
                <strong>Shared storage</strong>
                <span>Verify source mounts before training.</span>
                <button
                  className="text-button"
                  onClick={() => navigate("storage")}
                >
                  Inspect storage
                </button>
              </div>
            </li>
            <li>
              <Terminal size={18} />
              <div>
                <strong>Environment compatibility</strong>
                <span>Workers must use matching PyTorch versions.</span>
                <button
                  className="text-button"
                  onClick={() => navigate("nodes")}
                >
                  Check versions
                </button>
              </div>
            </li>
          </ul>
        </Panel>
      </div>
      <Panel
        title="Recent training jobs"
        description="Live rank observations and saved run history"
        action={
          <button className="text-button" onClick={() => navigate("jobs")}>
            All jobs <ArrowUpRight size={15} />
          </button>
        }
      >
        <LoadState {...jobs} retry={jobs.refresh} />
        {jobs.data?.jobs.length ? (
          <JobsTable
            jobs={jobs.data.jobs.slice(0, 5)}
            onSelect={() => navigate("jobs")}
          />
        ) : (
          !jobs.loading && (
            <Empty title="Ready for your first run">
              Start training with the Python SDK. Jobs and rank progress will
              appear here.
            </Empty>
          )
        )}
      </Panel>
      {o &&
        !["localhost", o.controller_hostname].includes(
          o.configured_controller,
        ) && (
          <Notice>
            The controller is running on{" "}
            <strong>{o.controller_hostname}</strong>. The configuration still
            names <strong>{o.configured_controller}</strong>; storage sources
            are shown separately in Storage &amp; data.
          </Notice>
        )}
    </>
  );
}
function NodeCard({ worker: w }: { worker: Worker }) {
  return (
    <article className="node-card">
      <div className="node-card-title">
        <span className="node-icon">
          <Server size={20} />
        </span>
        <div>
          <h3>{w.hostname}</h3>
          <code>{w.worker_id}</code>
        </div>
        <Badge status={w.status} />
      </div>
      <Meter value={w.cpu_percent} label="CPU utilization" />
      <Meter
        value={
          w.ram_total_mb
            ? ((w.ram_total_mb - w.ram_available_mb) / w.ram_total_mb) * 100
            : 0
        }
        label="Memory used"
      />
      <div className="node-details">
        <span>
          <strong>{number(w.ram_available_mb / 1024)} GB</strong> free RAM
        </span>
        <span>
          <strong>
            {w.temperature_c == null ? "—" : `${number(w.temperature_c)}°C`}
          </strong>{" "}
          temperature
        </span>
        <span>
          <strong>{w.cache_disk_available_gb} GB</strong> free cache disk
        </span>
      </div>
      {w.consecutive_failures > 0 && (
        <p className="inline-warning">
          {w.consecutive_failures} consecutive probe failures
        </p>
      )}
    </article>
  );
}
export function NodesView() {
  const nodes = usePoll<Worker[]>("/api/workers", 1000);
  const storage = usePoll<StorageNode[]>("/api/storage", 10000);
  const versions = new Set(
    storage.data
      ?.filter((n) => n.role === "Worker" && n.torch_version)
      .map((n) => n.torch_version),
  );
  return (
    <>
      <LoadState {...nodes} retry={nodes.refresh} />
      {versions.size > 1 && (
        <Notice tone="error">
          PyTorch versions differ across workers. Align versions before
          launching a DDP job.
        </Notice>
      )}
      <Panel
        title="Training nodes"
        description="CPU, memory, temperature, and worker availability"
      >
        {nodes.data?.length ? (
          <div className="node-grid">
            {nodes.data.map((w) => (
              <NodeCard worker={w} key={w.hostname} />
            ))}
          </div>
        ) : (
          !nodes.loading && (
            <Empty title="No workers yet">
              Use LAN discovery to configure workers.
            </Empty>
          )
        )}
      </Panel>
      <Panel
        title="Environment & diagnostics"
        description="Read-only checks reported by each node"
      >
        <LoadState {...storage} retry={storage.refresh} />
        {storage.data && (
          <Table
            headers={[
              "Node",
              "Role",
              "Architecture",
              "Python",
              "PyTorch",
              "Diagnostics",
            ]}
          >
            {storage.data.map((n) => (
              <tr key={`${n.role}-${n.hostname}`}>
                <td>
                  <strong>{n.hostname}</strong>
                </td>
                <td>{n.role}</td>
                <td>{n.platform || "—"}</td>
                <td>{n.python_version || "—"}</td>
                <td>
                  <code>{n.torch_version || "Not reported"}</code>
                </td>
                <td className="wrap">
                  {n.error ? (
                    <span className="inline-warning">
                      {n.error} · Update optimusd if this endpoint is missing.
                    </span>
                  ) : n.errors.length ? (
                    n.errors.join("; ")
                  ) : (
                    "Environment reported"
                  )}
                </td>
              </tr>
            ))}
          </Table>
        )}
      </Panel>
    </>
  );
}
function JobsTable({
  jobs,
  onSelect,
}: {
  jobs: Job[];
  onSelect: (j: Job) => void;
}) {
  return (
    <Table
      headers={[
        "Job",
        "Dataset",
        "Status",
        "Epoch / step",
        "Loss",
        "Throughput",
        "",
      ]}
    >
      {jobs.map((j) => (
        <tr key={j.job_id}>
          <td>
            <button className="job-link" onClick={() => onSelect(j)}>
              {j.job_id}
            </button>
            <small>
              {j.world_size ?? j.selected_nodes.length} ranks · {j.source}
            </small>
          </td>
          <td>
            {j.dataset_id || "—"}
            <small>{j.dataset_version || ""}</small>
          </td>
          <td>
            <Badge status={j.stale ? "UNCONFIRMED" : j.status} />
          </td>
          <td>
            {j.epoch ?? "—"} / {j.global_step ?? "—"}
          </td>
          <td>{number(j.loss, 4)}</td>
          <td>{j.throughput ? `${number(j.throughput)} samples/s` : "—"}</td>
          <td>
            <button
              className="icon-button"
              aria-label={`Inspect ${j.job_id}`}
              onClick={() => onSelect(j)}
            >
              <ArrowUpRight size={18} />
            </button>
          </td>
        </tr>
      ))}
    </Table>
  );
}
export function JobsView() {
  const poll = usePoll<Observations>("/api/jobs/observations");
  const [selected, setSelected] = useState<string>();
  const [query, setQuery] = useState("");
  const [status, setStatus] = useState("all");
  const jobs = poll.data?.jobs ?? [];
  const visible = jobs.filter(
    (j) =>
      j.job_id.toLowerCase().includes(query.toLowerCase()) &&
      (status === "all" || (j.stale ? "UNCONFIRMED" : j.status) === status),
  );
  const job = jobs.find((j) => j.job_id === selected);
  return (
    <>
      <LoadState {...poll} retry={poll.refresh} />
      <div className="toolbar">
        <label className="search">
          <Search size={17} />
          <input
            aria-label="Search jobs"
            placeholder="Search job IDs…"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
        </label>
        <select
          aria-label="Job status"
          value={status}
          onChange={(e) => setStatus(e.target.value)}
        >
          {[
            "all",
            "JOB_RUNNING",
            "JOB_COMPLETED",
            "JOB_FAILED",
            "JOB_STOPPED",
            "UNCONFIRMED",
          ].map((s) => (
            <option value={s} key={s}>
              {s === "all" ? "All statuses" : s.replace("JOB_", "")}
            </option>
          ))}
        </select>
        <span>{visible.length} jobs</span>
      </div>
      <Panel
        title="Training runs"
        description="Saved artifacts persist across dashboard restarts. Live status comes from the workers."
      >
        {visible.length ? (
          <JobsTable jobs={visible} onSelect={(j) => setSelected(j.job_id)} />
        ) : (
          !poll.loading && (
            <Empty
              title={
                query || status !== "all"
                  ? "No matching runs"
                  : "No training runs found"
              }
            >
              Launch a job from the Optimus Python SDK. This controller reads
              its configured runs directory and queries all workers.
            </Empty>
          )
        )}
      </Panel>
      {poll.data?.errors.length ? (
        <details className="diagnostics">
          <summary>
            {poll.data.errors.length} worker job inventories unavailable
          </summary>
          {poll.data.errors.map((e) => (
            <p key={e.hostname}>
              <strong>{e.hostname}</strong>: {e.error}. Older daemons need an
              update.
            </p>
          ))}
        </details>
      ) : null}
      {job && (
        <Modal title={job.job_id} onClose={() => setSelected(undefined)}>
          <JobDetail job={job} refresh={poll.refresh} />
        </Modal>
      )}
    </>
  );
}
function JobDetail({ job: j, refresh }: { job: Job; refresh: () => void }) {
  const [rank, setRank] = useState("");
  const [confirm, setConfirm] = useState(false);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const placement = j.selected_nodes?.length ? j.selected_nodes : j.ranks;
  const logTargets = j.ranks.length ? j.ranks : placement;
  const selectedRank =
    logTargets.find((r) => `${r.hostname}:${r.rank}` === rank) ?? logTargets[0];
  async function stop() {
    setBusy(true);
    try {
      const r = await api<{ message: string }>(
        `/api/jobs/${encodeURIComponent(j.job_id)}/stop`,
        { method: "POST" },
      );
      setMessage(r.message);
      setConfirm(false);
      refresh();
    } catch (e) {
      setMessage(String(e));
    } finally {
      setBusy(false);
    }
  }
  return (
    <div className="job-detail">
      <div className="detail-top">
        <Badge status={j.stale ? "UNCONFIRMED" : j.status} />
        <span>{j.restarts ?? 0} restarts</span>
        {j.start_time && (
          <span>Started {new Date(j.start_time * 1000).toLocaleString()}</span>
        )}
        {j.stoppable && (
          <button className="button danger" onClick={() => setConfirm(true)}>
            Stop job
          </button>
        )}
      </div>
      {j.stale && (
        <Notice>
          Some ranks are not currently confirmed. Saved running state does not
          prove the job is still active.
        </Notice>
      )}
      {confirm && (
        <Notice>
          Stop all ranks for this job?{" "}
          <button className="button danger" disabled={busy} onClick={stop}>
            {busy ? "Requesting…" : "Confirm stop"}
          </button>{" "}
          <button className="text-button" onClick={() => setConfirm(false)}>
            Keep running
          </button>
        </Notice>
      )}
      {message && <Notice>{message}</Notice>}
      {j.error_message && <pre className="error-log">{j.error_message}</pre>}
      <h3>Rank progress</h3>
      {j.ranks.length ? (
        <Table
          headers={[
            "Node / rank",
            "Status",
            "Epoch",
            "Step",
            "Loss",
            "Samples/s",
          ]}
        >
          {j.ranks.map((r) => (
            <tr key={`${r.hostname}-${r.rank}`}>
              <td>
                {r.hostname}
                <small>Rank {r.rank}</small>
              </td>
              <td>
                <Badge status={r.status} />
              </td>
              <td>{r.epoch}</td>
              <td>{r.global_step}</td>
              <td>{number(r.loss, 4)}</td>
              <td>{number(r.throughput_samples_per_sec)}</td>
            </tr>
          ))}
        </Table>
      ) : (
        <p>No live rank observations. Saved metrics are shown below.</p>
      )}
      {j.ranks
        .filter((r) => r.error_message)
        .map((r) => (
          <pre key={r.hostname} className="error-log">
            Rank {r.rank} · {r.hostname}
            {"\n"}
            {r.error_message}
          </pre>
        ))}
      <h3>Placement</h3>
      {placement.length ? (
        <Table headers={["Node", "Rank", "Cache locality", "Score"]}>
          {placement.map((n) => (
            <tr key={`${n.hostname}-${n.rank}`}>
              <td>{n.hostname}</td>
              <td>{n.rank}</td>
              <td>
                {"cache_locality" in n && n.cache_locality != null
                  ? `${number(n.cache_locality * 100)}%`
                  : "—"}
              </td>
              <td>{"score" in n ? number(n.score, 3) : "—"}</td>
            </tr>
          ))}
        </Table>
      ) : (
        <p>No saved placement available.</p>
      )}
      <CheckpointLoss jobId={j.job_id} />
      <h3>Worker logs</h3>
      {selectedRank ? (
        <>
          <select
            aria-label="Log rank"
            value={`${selectedRank.hostname}:${selectedRank.rank}`}
            onChange={(e) => setRank(e.target.value)}
          >
            {logTargets.map((r) => (
              <option
                key={`${r.hostname}:${r.rank}`}
                value={`${r.hostname}:${r.rank}`}
              >
                {r.hostname} · rank {r.rank}
              </option>
            ))}
          </select>
          <Logs
            jobId={j.job_id}
            hostname={selectedRank.hostname}
            rank={selectedRank.rank}
          />
        </>
      ) : (
        <p>Live rank logs are available when workers report this job.</p>
      )}
      <details>
        <summary>Run configuration</summary>
        <pre>{JSON.stringify(j.config ?? {}, null, 2)}</pre>
      </details>
      <details>
        <summary>Saved training metrics</summary>
        <pre>{JSON.stringify(j.metrics ?? {}, null, 2)}</pre>
      </details>
    </div>
  );
}
function Logs({
  jobId,
  hostname,
  rank,
}: {
  jobId: string;
  hostname: string;
  rank: number;
}) {
  const poll = usePoll<{ text: string; truncated: boolean }>(
    `/api/jobs/${encodeURIComponent(jobId)}/logs?${new URLSearchParams({ hostname, rank: String(rank) })}`,
  );
  return (
    <>
      <LoadState {...poll} retry={poll.refresh} />
      {poll.data && (
        <>
          <pre className="logs" aria-label="Worker log output">
            {poll.data.text || "Log file is empty."}
          </pre>
          <small>
            Last 32 KB · refreshes every 5s
            {poll.data.truncated ? " · earlier output omitted" : ""}
          </small>
        </>
      )}
    </>
  );
}

export function StorageView() {
  const storage = usePoll<StorageNode[]>("/api/storage", 10000);
  const datasets = usePoll<Dataset[]>("/api/datasets", 15000);
  const [dataset, setDataset] = useState("");
  const cache = usePoll<Cache[]>(
    "/api/cache" +
      (dataset
        ? `?${new URLSearchParams({ dataset_id: dataset.split("/")[0], version: dataset.split("/")[1] })}`
        : ""),
    10000,
  );
  return (
    <>
      <Panel
        title="Shared storage"
        description="Active NFS mounts and exports reported by each node"
      >
        <LoadState {...storage} retry={storage.refresh} />
        {storage.data?.map((n) => (
          <div className="storage-node" key={`${n.role}-${n.hostname}`}>
            <div className="section-title">
              <h3>
                <Server size={17} />
                {n.hostname}
              </h3>
              <span>{n.role}</span>
            </div>
            {n.error ? (
              <Notice tone="error">
                {n.error} · Update the worker daemon to enable storage
                inventory.
              </Notice>
            ) : (
              <>
                <Table
                  headers={[
                    "Type",
                    "Source / export",
                    "Mounted at / clients",
                    "Options",
                  ]}
                >
                  {n.mounts.map((m) => (
                    <tr key={m.target}>
                      <td>
                        <span className="tag">Mount</span>
                      </td>
                      <td>
                        <code>{m.source}</code>
                      </td>
                      <td>
                        <code>{m.target}</code>
                      </td>
                      <td className="wrap">{m.options}</td>
                    </tr>
                  ))}
                  {n.exports.map((e, i) => (
                    <tr key={`${e.path}-${i}`}>
                      <td>
                        <span className="tag">Export</span>
                      </td>
                      <td>
                        <code>{e.path}</code>
                      </td>
                      <td className="wrap">{e.clients}</td>
                      <td>Active server export</td>
                    </tr>
                  ))}
                </Table>
                {!n.mounts.length && !n.exports.length && (
                  <p className="muted inset">
                    No active NFS mounts or readable exports reported.
                  </p>
                )}
                {n.errors.map((e) => (
                  <Notice key={e}>{e}</Notice>
                ))}
              </>
            )}
          </div>
        ))}
      </Panel>
      <div className="two-columns">
        <Panel
          title="Dataset versions"
          description="Files under the controller’s configured dataset storage"
        >
          <LoadState {...datasets} retry={datasets.refresh} />
          {datasets.data?.length ? (
            <Table headers={["Dataset", "Version", "Files", "Size"]}>
              {datasets.data.map((d) => (
                <tr key={`${d.dataset_id}/${d.version}`}>
                  <td>
                    <strong>{d.dataset_id}</strong>
                  </td>
                  <td>
                    <code>{d.version}</code>
                  </td>
                  <td>{number(d.files, 0)}</td>
                  <td>{bytes(d.bytes)}</td>
                </tr>
              ))}
            </Table>
          ) : (
            !datasets.loading && (
              <Empty title="No local datasets found">
                Mount the dataset share on this controller or prepare a dataset
                with the SDK.
              </Empty>
            )
          )}
        </Panel>
        <Panel
          title="Worker cache"
          description="Registered local files, separate from NFS mounts"
          action={
            <select
              aria-label="Cache dataset"
              value={dataset}
              onChange={(e) => setDataset(e.target.value)}
            >
              <option value="">All datasets</option>
              {datasets.data?.map((d) => (
                <option
                  key={`${d.dataset_id}/${d.version}`}
                  value={`${d.dataset_id}/${d.version}`}
                >
                  {d.dataset_id}/{d.version}
                </option>
              ))}
            </select>
          }
        >
          <LoadState {...cache} retry={cache.refresh} />
          {cache.data?.length ? (
            <Table headers={["Worker", "Cached", "Files", "Hits / misses"]}>
              {cache.data.map((c) => (
                <tr key={c.hostname}>
                  <td>{c.hostname}</td>
                  {c.error ? (
                    <td colSpan={3} className="wrap inline-warning">
                      {c.error}
                    </td>
                  ) : (
                    <>
                      <td>{bytes(c.cached_bytes)}</td>
                      <td>{c.cached_files}</td>
                      <td>
                        {c.cache_hits} / {c.cache_misses}
                      </td>
                    </>
                  )}
                </tr>
              ))}
            </Table>
          ) : (
            !cache.loading && (
              <Empty title="No worker cache data">
                Configure workers to inspect their local caches.
              </Empty>
            )
          )}
          <p className="muted inset">
            Direct NFS training bypasses the Python cache; zero cached files can
            be normal.
          </p>
        </Panel>
      </div>
    </>
  );
}

export function CheckpointsView() {
  const poll = usePoll<Checkpoints>("/api/checkpoints", 10000);
  const [query, setQuery] = useState("");
  const [node, setNode] = useState("");
  const [selected, setSelected] = useState<Checkpoint>();
  const checkpoints =
    poll.data?.checkpoints.filter(
      (c) =>
        (!node || c.verified_nodes.includes(node)) &&
        `${c.job_id} ${c.dataset_id}`
          .toLowerCase()
          .includes(query.toLowerCase()),
    ) ?? [];
  return (
    <>
      <LoadState {...poll} retry={poll.refresh} />
      <div className="metrics three">
        <Metric
          label="Checkpoints discovered"
          value={poll.data?.summary.total_checkpoints ?? "—"}
          detail="Union of controller and worker inventories"
          icon={<HardDrive size={19} />}
        />
        <Metric
          label="Reported artifact size"
          value={
            poll.data ? bytes(poll.data.summary.total_size_mb * 1048576) : "—"
          }
          detail="Same job/checkpoint counted once"
          icon={<Database size={19} />}
        />
        <Metric
          label="Paths accessible"
          value={
            poll.data
              ? `${poll.data.summary.nodes_accessible_count} / ${poll.data.summary.nodes_count}`
              : "—"
          }
          detail="Directory visibility, not integrity verification"
          icon={<Server size={19} />}
        />
      </div>
      <div className="toolbar">
        <label className="search">
          <Search size={17} />
          <input
            aria-label="Search checkpoints"
            placeholder="Search jobs or datasets…"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
        </label>
        <select
          aria-label="Checkpoint node"
          value={node}
          onChange={(e) => setNode(e.target.value)}
        >
          <option value="">All nodes</option>
          {poll.data?.nodes.map((n) => (
            <option key={`${n.role}-${n.hostname}`} value={n.hostname}>
              {n.hostname}
            </option>
          ))}
        </select>
      </div>
      <Panel
        title="Saved checkpoints"
        description="Visible on any configured node, including artifacts from another controller"
      >
        {checkpoints.length ? (
          <Table
            headers={[
              "Job / checkpoint",
              "Dataset",
              "Epoch / step",
              "Loss",
              "Size",
              "Visible on",
              "",
            ]}
          >
            {checkpoints.map((c) => (
              <tr key={`${c.job_id}/${c.checkpoint_name}`}>
                <td>
                  <strong>{c.job_id}</strong>
                  <small>
                    {c.checkpoint_name}{" "}
                    {c.is_latest && <span className="tag">Latest</span>}
                  </small>
                </td>
                <td>
                  {c.dataset_id || "—"}
                  <small>{c.dataset_version}</small>
                </td>
                <td>
                  {c.epoch} / {c.global_step}
                </td>
                <td>{number(c.loss, 4)}</td>
                <td>{bytes(c.total_size_mb * 1048576)}</td>
                <td>{c.verified_nodes.join(", ")}</td>
                <td>
                  <button
                    className="text-button"
                    onClick={() => setSelected(c)}
                  >
                    Inspect
                  </button>
                </td>
              </tr>
            ))}
          </Table>
        ) : (
          !poll.loading && (
            <Empty title="No checkpoints found">
              Check the path diagnostics below. Checkpoints appear after rank 0
              saves an epoch.
            </Empty>
          )
        )}
      </Panel>
      <Panel
        title="Path diagnostics"
        description="A shared path may point to one NFS source from several nodes"
      >
        {poll.data && (
          <Table
            headers={["Node", "Checkpoint directory", "Access", "Artifacts"]}
          >
            {poll.data.nodes.map((n) => (
              <tr key={`${n.role}-${n.hostname}`}>
                <td>
                  {n.hostname}
                  <small>{n.role}</small>
                </td>
                <td>
                  <code>{n.checkpoint_dir}</code>
                  {n.error_message && (
                    <small className="inline-warning">{n.error_message}</small>
                  )}
                </td>
                <td>
                  <Badge status={n.accessible ? "AVAILABLE" : "ERROR"} />
                </td>
                <td>{n.checkpoints_count}</td>
              </tr>
            ))}
          </Table>
        )}
      </Panel>
      {selected && (
        <Modal
          title={selected.checkpoint_name}
          onClose={() => setSelected(undefined)}
        >
          <div className="job-detail">
            <p>
              <strong>{selected.job_id}</strong> · epoch {selected.epoch} · loss{" "}
              {number(selected.loss, 4)}
            </p>
            <h3>Reported locations</h3>
            {selected.locations?.map((l) => (
              <p key={l.hostname}>
                <strong>{l.hostname}</strong>
                <br />
                <code>{l.path || "Path not reported"}</code>
              </p>
            ))}
            <h3>Saved files</h3>
            <div className="file-list">
              {selected.saved_files.map((f) => (
                <span className="tag" key={f}>
                  {f}
                </span>
              ))}
            </div>
            <Notice>
              Visibility is based on directory inventories. Matching names do
              not verify identical contents or independent replicas.
            </Notice>
            <details>
              <summary>Checkpoint inventory</summary>
              <pre>{JSON.stringify(selected, null, 2)}</pre>
            </details>
          </div>
        </Modal>
      )}
    </>
  );
}

export function DiscoveryView({ onScan }: { onScan: () => void }) {
  const poll = usePoll<Host[]>("/api/discovery", 30000);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const [error, setError] = useState("");
  async function scan() {
    setBusy(true);
    setError("");
    try {
      const result = await api<{
        config_updated: boolean;
        warnings: string[];
        hosts: Host[];
      }>("/api/discovery/scan", { method: "POST" });
      setMessage(
        `${result.hosts.length} workers found. ${result.config_updated ? "Worker configuration updated." : "Configuration unchanged."} ${result.warnings.join(" ")}`,
      );
      poll.refresh();
    } catch (e) {
      setError(String(e));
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
          <h2>Find your training workers</h2>
          <p>
            Scan the LAN for optimusd, verify worker responses, and update the
            controller’s worker list.
          </p>
        </div>
        <button className="button primary" onClick={scan} disabled={busy}>
          <Search size={17} />
          {busy ? "Scanning LAN…" : "Scan for workers"}
        </button>
      </div>
      {message && (
        <Notice tone="success">
          {message}{" "}
          <button className="text-button" onClick={onScan}>
            Refresh cluster views
          </button>
        </Notice>
      )}
      {error && <Notice tone="error">{error}</Notice>}
      <LoadState {...poll} retry={poll.refresh} />
      <Panel
        title="LAN inventory"
        description="Discovered hosts may include devices that do not run Optimus"
      >
        {poll.data?.length ? (
          <Table headers={["Hostname", "Address", "Role", "Status"]}>
            {poll.data.map((h) => (
              <tr key={h.ip}>
                <td>
                  <strong>{h.hostname || "Unknown host"}</strong>
                </td>
                <td>
                  <code>{h.ip}</code>
                </td>
                <td>
                  {h.is_controller
                    ? "Controller"
                    : h.is_optimus_worker
                      ? "Worker"
                      : h.is_gateway
                        ? "Gateway"
                        : "LAN host"}
                </td>
                <td>
                  {h.status ? (
                    <Badge status={h.status} />
                  ) : (
                    <span className="muted">Not probed</span>
                  )}
                </td>
              </tr>
            ))}
          </Table>
        ) : (
          !poll.loading && (
            <Empty title="No hosts discovered">
              Run a scan. Ensure nmap is installed on the controller.
            </Empty>
          )
        )}
      </Panel>
    </>
  );
}

function CheckpointLoss({ jobId }: { jobId: string }) {
  const poll = usePoll<Checkpoints>("/api/checkpoints", 15000);
  const points = (
    poll.data?.checkpoints.filter((c) => c.job_id === jobId) ?? []
  ).sort((a, b) => a.epoch - b.epoch);
  const max = Math.max(...points.map((p) => p.loss), 1e-6),
    min = Math.min(...points.map((p) => p.loss), 0);
  const first = points[0]?.epoch ?? 0,
    last = points.at(-1)?.epoch ?? 1;
  const coords = points.map(
    (p) =>
      `${40 + ((p.epoch - first) / Math.max(1, last - first)) * 620},${160 - ((p.loss - min) / (max - min)) * 130}`,
  );
  return (
    <>
      <h3>Checkpoint loss</h3>
      <LoadState {...poll} retry={poll.refresh} />
      {points.length ? (
        <div className="loss-chart">
          <svg
            viewBox="0 0 700 205"
            role="img"
            aria-label={`Checkpoint training loss: ${points.map((p) => `epoch ${p.epoch}, loss ${p.loss}`).join("; ")}`}
          >
            <line x1="40" y1="160" x2="660" y2="160" stroke="var(--border)" />
            <line x1="40" y1="30" x2="660" y2="30" stroke="var(--border)" />
            <polyline
              points={coords.join(" ")}
              fill="none"
              stroke="var(--blue)"
              strokeWidth="2.5"
            />
            {points.map((p, i) => {
              const [x, y] = coords[i].split(",");
              return (
                <g key={p.checkpoint_name}>
                  <circle cx={x} cy={y} r="4" fill="var(--blue)" />
                  <text
                    x={x}
                    y="185"
                    textAnchor="middle"
                    fontSize="12"
                    fill="var(--muted)"
                  >
                    {p.epoch}
                  </text>
                </g>
              );
            })}
            <text x="40" y="18" fontSize="12" fill="var(--muted)">
              Loss · max {number(max, 4)}
            </text>
            <text x="660" y="202" fontSize="12" fill="var(--muted)" textAnchor="end">
              Epoch
            </text>
          </svg>
          <p className="muted">
            Recorded checkpoint losses only. Checkpoint retention may omit
            earlier epochs.
          </p>
        </div>
      ) : !poll.loading ? (
        <p>No checkpoint loss history available for this job.</p>
      ) : null}
    </>
  );
}
