import { useEffect, useRef, type ReactNode } from "react";
import { AlertCircle, Inbox, RefreshCw, X } from "lucide-react";
export function Badge({ status }: { status: string }) {
  const value = status.replace("JOB_", "");
  const tone = ["AVAILABLE", "COMPLETED", "ONLINE"].includes(value)
    ? "good"
    : ["FAILED", "UNAVAILABLE", "ERROR"].includes(value)
      ? "bad"
      : ["RUNNING", "BUSY"].includes(value)
        ? "live"
        : "neutral";
  return (
    <span className={`badge ${tone}`}>
      <i />
      {value.toLowerCase().replaceAll("_", " ")}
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
  return (
    <div className="meter-group">
      <div>
        <span>{label}</span>
        <span>{Math.round(value)}%</span>
      </div>
      <meter min={0} max={100} value={value} aria-label={label} />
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
  useEffect(() => {
    ref.current?.showModal();
    return () => ref.current?.close();
  }, []);
  return (
    <dialog
      ref={ref}
      onCancel={onClose}
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="dialog-heading">
        <h2>{title}</h2>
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
