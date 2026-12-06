import { useState } from "react";
import { CircleCheck, Copy, KeyRound, Link2, ServerCog, XCircle } from "lucide-react";
import { api, usePoll } from "./api";
import type { ControllerStatus, PrepareResult } from "./types";
import { LoadState, Notice, Panel, Spinner } from "./ui";

const post = (body: unknown) => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

/** One-time root setup of this PC: replaces the README's manual sudo block. */
export function ControllerSetupPanel({ compact = false }: { compact?: boolean }) {
  const status = usePoll<ControllerStatus>("/api/controller/status", 15000);
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState<PrepareResult>();
  const raw = result?.status ?? status.data;
  // Only trust a well-formed status (older backends or errors render nothing).
  const s = raw && Array.isArray(raw.checks) ? raw : undefined;
  if (compact && (!s || s.ready)) return null;
  async function prepare(event: React.FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError("");
    try {
      const res = await api<PrepareResult>(
        "/api/controller/prepare",
        { ...post({ sudo_password: password || null }), signal: AbortSignal.timeout(900000) },
      );
      setResult(res);
      if (!res.ok) setError(res.error || "Setup failed.");
      status.refresh();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setPassword("");
      setBusy(false);
    }
  }
  const hostMode = s?.mode !== "join";
  return (
    <Panel
      title="Prepare this PC as controller"
      description={
        hostMode
          ? "One-time setup: storage folders owned by you, datasets (read-only) and checkpoints shared with your workers over NFS."
          : `One-time setup: mount the shared datasets and checkpoints from ${s?.storage_server} on this PC.`
      }
    >
      <LoadState {...status} retry={status.refresh} />
      {s && (
        <ul className="setup-checks" aria-label="Controller readiness">
          {s.checks.map((c) => (
            <li key={c.id} className={c.ok ? "ok" : "todo"}>
              {c.ok ? <CircleCheck size={16} aria-hidden="true" /> : <XCircle size={16} aria-hidden="true" />}
              <span>{c.label}</span>
              <small>{c.detail}</small>
            </li>
          ))}
        </ul>
      )}
      {s?.ready && !result && <div className="inset"><Notice tone="success">This PC is ready to train.</Notice></div>}
      {s && (!s.ready || result) && (
        <form className="setup-form" onSubmit={prepare}>
          <label className="field">
            Your sudo password on this PC
            <input
              type="password"
              autoComplete="off"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder="Leave empty if sudo needs no password"
            />
          </label>
          <p className="muted">
            Used once for this setup and never stored.{" "}
            {hostMode && s.subnet ? <>Exports are limited to <code>{s.subnet}</code>.</> : null}
          </p>
          <div className="form-actions">
            <span className="muted">Runs from the localhost dashboard only</span>
            <button className="button primary" type="submit" disabled={busy} aria-busy={busy}>
              {busy ? <Spinner /> : <ServerCog size={16} aria-hidden="true" />}
              {busy ? "Preparing…" : s.ready ? "Run setup again" : "Prepare this PC"}
            </button>
          </div>
        </form>
      )}
      {error && <div className="inset"><Notice tone="error">{error}</Notice></div>}
      {result && (
        <div className="inset">
          {result.ok && <Notice tone="success">Controller prepared: {result.steps.map((x) => x.name).join(" → ")}.</Notice>}
          {result.output && (
            <details className="setup-output">
              <summary>Setup output</summary>
              <pre>{result.output}</pre>
            </details>
          )}
        </div>
      )}
    </Panel>
  );
}

/** Let a second developer PC use the same workers (replaces copying the secret off a Pi). */
export function ClusterSharingPanel({ onJoined }: { onJoined?: () => void }) {
  const [token, setToken] = useState("");
  const [shown, setShown] = useState("");
  const [busy, setBusy] = useState<"" | "invite" | "join">("");
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");
  const [copied, setCopied] = useState(false);
  async function invite() {
    setBusy("invite");
    setError("");
    try {
      const res = await api<{ token: string }>("/api/cluster/invite");
      setShown(res.token);
      setCopied(false);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy("");
    }
  }
  async function join(event: React.FormEvent) {
    event.preventDefault();
    setBusy("join");
    setError("");
    setMessage("");
    try {
      const res = await api<{ cluster_name: string; workers: string[]; storage_server: string }>(
        "/api/cluster/join",
        post({ token: token.trim() }),
      );
      setMessage(
        `Joined '${res.cluster_name}' with ${res.workers.length} worker(s): ${res.workers.join(", ")}. Next: Prepare this PC to mount storage from ${res.storage_server}.`,
      );
      setToken("");
      onJoined?.();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy("");
    }
  }
  async function copy() {
    await navigator.clipboard?.writeText(shown);
    setCopied(true);
  }
  return (
    <Panel
      title="Share this cluster"
      description="Give another developer's PC access to these workers, or join a cluster someone else set up."
    >
      <div className="sharing-grid">
        <section>
          <h3><KeyRound size={16} aria-hidden="true" /> Invite a developer</h3>
          <p className="muted">The token contains the cluster secret. Send it privately.</p>
          {shown ? (
            <>
              <code className="fingerprint invite-token">{shown}</code>
              <div className="form-actions">
                <span className="muted">On the other PC: Join cluster, or <code>optimus join &lt;token&gt;</code></span>
                <button className="button secondary" onClick={copy}>
                  <Copy size={16} aria-hidden="true" /> {copied ? "Copied" : "Copy token"}
                </button>
              </div>
            </>
          ) : (
            <button className="button secondary" onClick={invite} disabled={!!busy} aria-busy={busy === "invite"}>
              {busy === "invite" ? <Spinner /> : <KeyRound size={16} aria-hidden="true" />}
              Create invite token
            </button>
          )}
        </section>
        <form onSubmit={join}>
          <h3><Link2 size={16} aria-hidden="true" /> Join a cluster</h3>
          <label className="field">
            Invite token
            <input
              value={token}
              onChange={(e) => setToken(e.target.value)}
              placeholder="optimus1.…"
              autoComplete="off"
              spellCheck={false}
            />
          </label>
          <button className="button primary" type="submit" disabled={!token.trim() || !!busy} aria-busy={busy === "join"}>
            {busy === "join" && <Spinner />}
            {busy === "join" ? "Joining…" : "Join cluster"}
          </button>
        </form>
      </div>
      {error && <div className="inset"><Notice tone="error">{error}</Notice></div>}
      {message && <div className="inset"><Notice tone="success">{message}</Notice></div>}
    </Panel>
  );
}
