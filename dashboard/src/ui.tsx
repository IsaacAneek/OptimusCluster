import { useEffect, useId, useRef, useState, type ReactNode } from "react";
import { AlertCircle, Inbox, LoaderCircle, Pause, Play, RefreshCw, X } from "lucide-react";
export function Spinner() {
  return <LoaderCircle size={16} className="spin" aria-hidden="true" />;
}
export function ClusterTopology({
  statuses,
  hostnames = [],
}: {
  statuses: string[];
  hostnames?: string[];
}) {
  const [paused, setPaused] = useState(false);
  const nodes = statuses.slice(0, 3);
  const svgHeight = nodes.length <= 1 ? 78 : nodes.length === 2 ? 112 : 148;
  const midY = svgHeight / 2;
  const rowStep = nodes.length <= 1 ? 0 : 42;
  const firstY = midY - ((nodes.length - 1) * rowStep) / 2;
  return (
    <figure className="cluster-topology">
      <div className="topology-header">
        <figcaption>
          <span className="topology-label">LIVE CLUSTER TOPOLOGY</span>
          <strong>
            One controller → {statuses.length}{" "}
            {statuses.length === 1 ? "worker" : "workers"}
          </strong>
          <span>
            REST control plane · Gloo DDP
            {statuses.length > 3 ? " · first 3 shown" : ""}
          </span>
        </figcaption>
        <button
          className="button secondary compact topology-replay"
          aria-pressed={paused}
          aria-label={paused ? "Resume topology animation" : "Pause topology animation"}
          title={paused ? "Resume topology animation" : "Pause topology animation"}
          onClick={() => setPaused((p) => !p)}
        >
          {paused ? <Play size={14} aria-hidden="true" /> : <Pause size={14} aria-hidden="true" />}
          {paused ? "Resume" : "Pause"}
        </button>
      </div>
      <svg
        viewBox={`0 0 420 ${svgHeight}`}
        aria-hidden="true"
        className={`topology-graphic${paused ? " motion-paused" : ""}`}
      >
        <defs>
          <linearGradient id="optimus-ctrl-grad" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stopColor="#0d9488" />
            <stop offset="100%" stopColor="#0284c7" />
          </linearGradient>
        </defs>
        <g
          className="topology-wires"
          fill="none"
          stroke="currentColor"
          strokeWidth="1.75"
          strokeLinecap="round"
          strokeLinejoin="round"
        >
          <path d={`M122 ${midY}H190`} />
          <path d={`M122 ${midY}H190`} className="topology-wire-flow" />
          {nodes.map((status, i) => {
            const y = firstY + i * rowStep;
            const broken = status === "UNAVAILABLE";
            return (
              <g key={i}>
                <path
                  d={`M190 ${midY}V${y}H276`}
                  strokeDasharray={broken ? "4 4" : undefined}
                  className={broken ? "topology-wire-broken" : undefined}
                />
                {!broken && (
                  <path
                    d={`M190 ${midY}V${y}H276`}
                    className="topology-wire-flow"
                  />
                )}
              </g>
            );
          })}
        </g>
        <circle
          className="topology-signal"
          cx="126"
          cy={midY}
          r="3.8"
          fill="var(--blue)"
        />
        {nodes.map((status, i) => {
          if (status === "UNAVAILABLE") return null;
          const y = firstY + i * rowStep;
          const tone = ["AVAILABLE", "BUSY"].includes(status)
            ? "online"
            : "unknown";
          return (
            <circle
              key={`pulse-${i}`}
              className={`topology-branch-pulse ${tone}`}
              cx="192"
              cy={y}
              r="3.4"
              style={{ animationDelay: `${i * 160}ms` }}
            />
          );
        })}
        <g className="topology-controller">
          <rect
            x="10"
            y={midY - 26}
            width="112"
            height="52"
            rx="11"
            fill="url(#optimus-ctrl-grad)"
          />
          <circle cx="28" cy={midY - 7} r="4" fill="#99f6e4" className="topology-node-led" />
          <text
            x="38"
            y={midY - 3}
            fill="#ffffff"
            fontSize="11.5"
            fontWeight="600"
            fontFamily="Plex, system-ui, sans-serif"
          >
            Controller
          </text>
          <text
            x="38"
            y={midY + 13}
            fill="#e0f2fe"
            fontSize="9.5"
            fontFamily="PlexMono, monospace"
          >
            mDNS · LAN
          </text>
        </g>
        {nodes.map((status, i) => {
          const y = firstY + i * rowStep;
          const tone = ["AVAILABLE", "BUSY"].includes(status)
            ? "online"
            : status === "UNAVAILABLE"
              ? "offline"
              : "unknown";
          const label = (hostnames[i] || `worker-${i + 1}`)
            .replace(/\.local$/, "")
            .slice(0, 14);
          return (
            <g key={i} className={`topology-node ${tone}`}>
              <rect
                x="276"
                y={y - 15}
                width="134"
                height="30"
                rx="8"
                strokeWidth="1.4"
              />
              <circle
                cx="293"
                cy={y}
                r="3.8"
                fill="currentColor"
                className={tone === "online" ? "topology-node-led" : undefined}
              />
              <text
                x="305"
                y={y + 4}
                fill="#0f172a"
                fontSize="11"
                fontWeight="600"
                fontFamily="PlexMono, monospace"
              >
                {label}
              </text>
            </g>
          );
        })}
      </svg>
    </figure>
  );
}
export function StorageFlowGraphic({
  datasetCount,
  workerCount,
  staleCount,
  cachedBytes,
}: {
  datasetCount: number;
  workerCount: number;
  staleCount: number;
  cachedBytes: string;
}) {
  const [paused, setPaused] = useState(false);
  const healthy = staleCount === 0;
  return (
    <figure className={`cluster-topology storage-flow ${healthy ? "" : "degraded"}`}>
      <div className="topology-header">
        <figcaption>
          <span className="topology-label">DATA PIPELINE</span>
          <strong>
            {healthy
              ? `NFS export → SHA-256 verify → ${workerCount} worker ${workerCount === 1 ? "cache" : "caches"}`
              : `${staleCount} worker ${staleCount === 1 ? "mount" : "mounts"} pinned to stale IP`}
          </strong>
          <span>
            {datasetCount} {datasetCount === 1 ? "dataset version" : "dataset versions"} · {cachedBytes} cached locally
          </span>
        </figcaption>
        <button
          className="button secondary compact topology-replay"
          aria-pressed={paused}
          aria-label={paused ? "Resume data pipeline animation" : "Pause data pipeline animation"}
          title={paused ? "Resume data pipeline animation" : "Pause data pipeline animation"}
          onClick={() => setPaused((p) => !p)}
        >
          {paused ? <Play size={14} aria-hidden="true" /> : <Pause size={14} aria-hidden="true" />}
          {paused ? "Resume" : "Pause"}
        </button>
      </div>
      <svg viewBox="0 0 420 72" aria-hidden="true" className={`storage-flow-graphic${paused ? " motion-paused" : ""}`}>
        <defs>
          <linearGradient id="optimus-nfs-grad" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stopColor="#0d9488" />
            <stop offset="100%" stopColor="#0284c7" />
          </linearGradient>
        </defs>
        <g fill="none" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round">
          <path
            d="M124 36H168"
            className={healthy ? "flow-wire" : "flow-wire broken"}
            strokeDasharray={healthy ? undefined : "4 4"}
          />
          {healthy && <path d="M124 36H168" className="flow-wire-active" />}
          <path d="M254 36H296" className="flow-wire" />
          {healthy && <path d="M254 36H296" className="flow-wire-active" />}
        </g>
        {healthy && (
          <>
            <circle className="flow-packet packet-a" cx="128" cy="36" r="3.4" fill="var(--blue)" />
            <circle className="flow-packet packet-b" cx="258" cy="36" r="3.4" fill="var(--success)" />
          </>
        )}
        <g className="topology-controller">
          <rect x="10" y="13" width="114" height="46" rx="10" fill="url(#optimus-nfs-grad)" />
          <text x="67" y="33" textAnchor="middle" fill="#ffffff" fontSize="11" fontWeight="600" fontFamily="Plex, system-ui, sans-serif">NFS Export</text>
          <text x="67" y="48" textAnchor="middle" fill="#e0f2fe" fontSize="9.5" fontFamily="PlexMono, monospace">mDNS · ro</text>
        </g>
        <g className={`topology-node ${healthy ? "online" : "offline"}`}>
          <rect x="168" y="15" width="86" height="42" rx="9" strokeWidth="1.4" />
          <text x="211" y="34" textAnchor="middle" fill="#0f172a" fontSize="10.5" fontWeight="600" fontFamily="PlexMono, monospace">SHA-256</text>
          <text x="211" y="47" textAnchor="middle" fill="currentColor" fontSize="9" fontFamily="Plex, system-ui, sans-serif">manifest</text>
        </g>
        <g className="topology-node online">
          <rect x="296" y="13" width="114" height="46" rx="9" strokeWidth="1.4" />
          <text x="353" y="33" textAnchor="middle" fill="#0f172a" fontSize="11" fontWeight="600" fontFamily="Plex, system-ui, sans-serif">Local Cache</text>
          <text x="353" y="48" textAnchor="middle" fill="currentColor" fontSize="9.5" fontFamily="PlexMono, monospace">SD / SQLite</text>
        </g>
      </svg>
    </figure>
  );
}
export function DDPSyncGraphic({
  worldSize,
  status,
}: {
  worldSize: number;
  status: string;
}) {
  const [paused, setPaused] = useState(false);
  const count = Math.max(1, Math.min(3, worldSize || 1));
  const active = status === "JOB_RUNNING";
  const failed = status === "JOB_FAILED";
  return (
    <figure className="cluster-topology ddp-flow">
      <div className="topology-header">
        <figcaption>
          <span className="topology-label">GLOO DDP ALLREDUCE</span>
          <strong>
            {worldSize || 1} {(worldSize || 1) === 1 ? "rank" : "ranks"} · Rank 0 commits atomic checkpoints
          </strong>
          <span>Synchronized weights per step · no controller merge needed</span>
        </figcaption>
        <button
          className="button secondary compact topology-replay"
          aria-pressed={paused}
          aria-label={paused ? "Resume DDP sync animation" : "Pause DDP sync animation"}
          title={paused ? "Resume DDP sync animation" : "Pause DDP sync animation"}
          onClick={() => setPaused((p) => !p)}
        >
          {paused ? <Play size={14} aria-hidden="true" /> : <Pause size={14} aria-hidden="true" />}
          {paused ? "Resume" : "Pause"}
        </button>
      </div>
      <svg viewBox="0 0 420 72" aria-hidden="true" className={`storage-flow-graphic${paused ? " motion-paused" : ""}`}>
        <defs>
          <linearGradient id="optimus-ckpt-grad" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stopColor="#0d9488" />
            <stop offset="100%" stopColor="#4f46e5" />
          </linearGradient>
        </defs>
        <g fill="none" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round">
          {count > 1 && <path d="M110 36H192" className={`flow-wire ${failed ? "broken" : ""}`} strokeDasharray={failed ? "4 4" : undefined} />}
          {count > 1 && !failed && <path d="M110 36H192" className="flow-wire-active" />}
          <path d="M276 36H312" className="flow-wire" />
          {!failed && <path d="M276 36H312" className="flow-wire-active" />}
        </g>
        {!failed && count > 1 && (
          <>
            <circle className="flow-packet ddp-left" cx="114" cy="36" r="3.4" fill="var(--blue)" />
            <circle className="flow-packet ddp-right" cx="188" cy="36" r="3.4" fill="var(--accent-2)" />
          </>
        )}
        {!failed && <circle className="flow-packet ddp-commit" cx="280" cy="36" r="3.2" fill="var(--accent-indigo)" />}
        <g className={`topology-node ${failed ? "offline" : "online"}`}>
          <rect x="10" y="15" width="100" height="42" rx="9" strokeWidth="1.4" />
          <text x="60" y="34" textAnchor="middle" fill="#0f172a" fontSize="11" fontWeight="600" fontFamily="PlexMono, monospace">Rank 0</text>
          <text x="60" y="47" textAnchor="middle" fill="currentColor" fontSize="9" fontFamily="Plex, system-ui, sans-serif">rendezvous</text>
        </g>
        <g className={`topology-node ${failed ? "offline" : active ? "online" : "unknown"}`}>
          <rect x="192" y="15" width="84" height="42" rx="9" strokeWidth="1.4" />
          <text x="234" y="34" textAnchor="middle" fill="#0f172a" fontSize="11" fontWeight="600" fontFamily="PlexMono, monospace">
            {count > 1 ? `Rank 1${count > 2 ? "+" : ""}` : "Single"}
          </text>
          <text x="234" y="47" textAnchor="middle" fill="currentColor" fontSize="9" fontFamily="Plex, system-ui, sans-serif">AllReduce</text>
        </g>
        <g className="topology-controller">
          <rect x="312" y="15" width="98" height="42" rx="10" fill="url(#optimus-ckpt-grad)" />
          <text x="361" y="34" textAnchor="middle" fill="#ffffff" fontSize="10.5" fontWeight="600" fontFamily="PlexMono, monospace">Checkpoint</text>
          <text x="361" y="47" textAnchor="middle" fill="#e0e7ff" fontSize="9" fontFamily="Plex, system-ui, sans-serif">NFS atomic</text>
        </g>
      </svg>
    </figure>
  );
}
export function Badge({ status }: { status: string }) {
  const value = status.replace("JOB_", "");
  const tone = ["AVAILABLE", "COMPLETED", "ONLINE"].includes(value)
    ? "good"
    : ["FAILED", "UNAVAILABLE", "ERROR"].includes(value)
      ? "bad"
      : ["UNKNOWN", "UNCONFIRMED", "STALE", "STOPPING", "CANCELLED"].includes(value)
        ? "caution"
      : ["RUNNING", "BUSY"].includes(value)
        ? "live"
        : "neutral";
  return (
    <span className={`badge ${tone}`}>
      <i />
      {value === "UNKNOWN" ? "Not probed" : value.toLowerCase().replaceAll("_", " ")}
    </span>
  );
}
export function Panel({
  title,
  description,
  action,
  children,
}: {
  title: string;
  description?: string;
  action?: ReactNode;
  children: ReactNode;
}) {
  return (
    <section className="panel">
      <div className="panel-heading">
        <div>
          <h2>{title}</h2>
          {description && <p>{description}</p>}
        </div>
        {action}
      </div>
      {children}
    </section>
  );
}
export function Empty({
  title,
  children,
}: {
  title: string;
  children?: ReactNode;
}) {
  return (
    <div className="empty">
      <Inbox size={28} />
      <h3>{title}</h3>
      <p>{children}</p>
    </div>
  );
}
export function Notice({
  children,
  tone = "warning",
}: {
  children: ReactNode;
  tone?: string;
}) {
  return (
    <div
      className={`notice ${tone}`}
      role={tone === "error" ? "alert" : "status"}
    >
      <AlertCircle size={18} />
      <div>{children}</div>
    </div>
  );
}
export function LoadState({
  loading,
  error,
  retry,
}: {
  loading: boolean;
  error: string;
  retry: () => void;
}) {
  return (
    <>
      {loading && (
        <p className="loading" role="status">
          <RefreshCw size={16} className="spin" /> Loading cluster data…
        </p>
      )}
      {error && (
        <Notice tone="error">
          Could not refresh: {error}{" "}
          <button className="text-button" onClick={retry}>
            Retry
          </button>
        </Notice>
      )}
    </>
  );
}
export function Metric({
  label,
  value,
  detail,
  icon,
}: {
  label: string;
  value: ReactNode;
  detail: ReactNode;
  icon: ReactNode;
}) {
  return (
    <div className="metric">
      <div className="metric-label">
        {label}
        {icon}
      </div>
      <strong>{value}</strong>
      <small>{detail}</small>
    </div>
  );
}
export function Meter({ value, label }: { value: number; label: string }) {
  const normalized = Number.isFinite(value) ? Math.min(100, Math.max(0, value)) : 0;
  return (
    <div className="meter-group">
      <div>
        <span>{label}</span>
        <span>{Math.round(normalized)}%</span>
      </div>
      <meter min={0} max={100} value={normalized} aria-label={label} />
    </div>
  );
}
export function Modal({
  title,
  onClose,
  children,
}: {
  title: string;
  onClose: () => void;
  children: ReactNode;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  const titleId = useId();
  useEffect(() => {
    const dialog = ref.current;
    const trigger = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    dialog?.showModal();
    return () => {
      dialog?.close();
      if (trigger?.isConnected) trigger.focus({ preventScroll: true });
    };
  }, []);
  return (
    <dialog
      ref={ref}
      aria-labelledby={titleId}
      onCancel={onClose}
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="dialog-heading">
        <h2 id={titleId}>{title}</h2>
        <button
          aria-label="Close dialog"
          className="icon-button"
          onClick={onClose}
        >
          <X size={20} />
        </button>
      </div>
      {children}
    </dialog>
  );
}
export function Table({
  headers,
  children,
}: {
  headers: string[];
  children: ReactNode;
}) {
  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            {headers.map((h) => (
              <th key={h} scope="col">
                {h}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>{children}</tbody>
      </table>
    </div>
  );
}
