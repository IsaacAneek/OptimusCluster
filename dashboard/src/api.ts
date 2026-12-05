import { useCallback, useEffect, useRef, useState } from "react";
export class HttpError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}
export async function api<T>(
  path: string,
  options: RequestInit = {},
): Promise<T> {
  const response = await fetch(path, {
    ...options,
    signal: options.signal ?? AbortSignal.timeout(45000),
  });
  if (!response.ok) {
    let message = `${response.status} ${response.statusText}`;
    try {
      const body = await response.json();
      message = body.detail || body.error_message || message;
    } catch {
      /* retain HTTP status */
    }
    throw new HttpError(
      response.status,
      typeof message === "string" ? message : JSON.stringify(message),
    );
  }
  return response.json() as Promise<T>;
}
export function usePoll<T>(
  path: string,
  interval = 5000,
  options: { stopOnNotFound?: boolean } = {},
) {
  const [data, setData] = useState<T>();
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);
  const [notFound, setNotFound] = useState(false);
  const [updated, setUpdated] = useState<Date>();
  const [revision, setRevision] = useState(0);
  const busy = useRef(false);
  const stopOnNotFound = options.stopOnNotFound ?? false;
  useEffect(() => {
    let active = true;
    let terminal = false;
    const controller = new AbortController();
    busy.current = false;
    setData(undefined);
    setError("");
    setLoading(true);
    setNotFound(false);
    async function refresh() {
      if (terminal || busy.current || document.hidden) return;
      busy.current = true;
      try {
        const result = await api<T>(path, { signal: controller.signal });
        if (active) {
          setData(result);
          setError("");
          setUpdated(new Date());
        }
      } catch (e) {
        if (active) {
          setError(e instanceof Error ? e.message : String(e));
          const missing = e instanceof HttpError && e.status === 404;
          setNotFound(missing);
          terminal = missing && stopOnNotFound;
        }
      } finally {
        if (active) {
          setLoading(false);
          busy.current = false;
        }
      }
    }
    void refresh();
    const timer = window.setInterval(refresh, interval);
    document.addEventListener("visibilitychange", refresh);
    return () => {
      active = false;
      controller.abort();
      clearInterval(timer);
      document.removeEventListener("visibilitychange", refresh);
    };
  }, [path, interval, revision, stopOnNotFound]);
  const refresh = useCallback(() => setRevision((n) => n + 1), []);
  return { data, error, loading, updated, refresh, notFound };
}
export const bytes = (n = 0) =>
  n >= 1073741824
    ? `${(n / 1073741824).toFixed(1)} GB`
    : n >= 1048576
      ? `${(n / 1048576).toFixed(1)} MB`
      : n >= 1024
        ? `${(n / 1024).toFixed(1)} KB`
        : `${n} B`;
export const number = (n: number | undefined, digits = 1) =>
  n == null
    ? "—"
    : n.toLocaleString(undefined, { maximumFractionDigits: digits });
export const duration = (n = 0) =>
  n >= 3600
    ? `${Math.floor(n / 3600)}h ${Math.floor((n % 3600) / 60)}m`
    : `${Math.floor(n / 60)}m`;
