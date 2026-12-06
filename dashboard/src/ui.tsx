import { useEffect, useId, useRef, useState, type ReactNode } from "react";
import { AlertCircle, Inbox, LoaderCircle, RefreshCw, RotateCcw, X } from "lucide-react";
export function Spinner() {
  return <LoaderCircle size={16} className="spin" aria-hidden="true" />;
}
export function ClusterTopology({ statuses }: { statuses: string[] }) {
  const [replay, setReplay] = useState(0);
  const nodes = statuses.slice(0, 3);
  return (
    <figure className="cluster-topology">
      <svg key={replay} viewBox="0 0 248 100" aria-hidden="true" className="topology-graphic">
        <g className="topology-wires" fill="none" stroke="currentColor" strokeWidth="1.5">
          <path d="M60 50H124" />
          {nodes.map((_, i) => {
            const y = (100 / (nodes.length + 1)) * (i + 1);
            return <path key={i} d={`M124 50V${y}H196`} />;
          })}
        </g>
        <circle className="topology-signal" cx="65" cy="50" r="3" fill="var(--blue)" />
        <g className="topology-controller">
          <rect x="20" y="30" width="40" height="40" rx="10" fill="var(--blue)" />
          <path d="M30 42h20v12H30zM36 59h8M40 54v5" fill="none" stroke="white" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
        </g>
        {nodes.map((status, i) => {
          const y = (100 / (nodes.length + 1)) * (i + 1);
          const tone = ["AVAILABLE", "BUSY"].includes(status) ? "online" : status === "UNAVAILABLE" ? "offline" : "unknown";
          return (
            <g key={i} className={`topology-node ${tone}`}>
              <rect x="196" y={y - 11} width="32" height="22" rx="5" />
              <path d={`M203 ${y - 3}h10M203 ${y + 3}h10`} stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
              <circle cx="220" cy={y} r="2" fill="currentColor" />
            </g>
          );
        })}
      </svg>
      <figcaption>
        <span className="topology-label">CLUSTER TOPOLOGY</span>
        <strong>One controller. {statuses.length} {statuses.length === 1 ? "worker" : "workers"}.</strong>
        <span>Configured connections{statuses.length > 3 ? " · first 3 shown" : ""}</span>
      </figcaption>
      <button className="icon-button topology-replay" aria-label="Replay topology animation" title="Replay topology animation" onClick={() => setReplay(n => n + 1)}>
        <RotateCcw size={16} aria-hidden="true" />
      </button>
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
