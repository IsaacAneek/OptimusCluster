import { useEffect, useRef, useState } from "react";
import { Download, Pause, Play, Terminal } from "lucide-react";
import { usePoll } from "./api";
import { Badge, Empty, LoadState, Notice, Panel } from "./ui";

export function LogConsole({ text, label, truncated = false, download }: {
  text: string; label: string; truncated?: boolean; download?: string;
}) {
  const [paused, setPaused] = useState(false);
  const [snapshot, setSnapshot] = useState(text);
  const [follow, setFollow] = useState(true);
  const viewport = useRef<HTMLPreElement>(null);
  const visible = paused ? snapshot : text;
  useEffect(() => {
    if (follow && !paused && viewport.current) viewport.current.scrollTop = viewport.current.scrollHeight;
  }, [visible, follow, paused]);
  function save() {
    const blob = new Blob([visible], { type: "text/plain" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "optimus-node.log";
    link.click();
    URL.revokeObjectURL(url);
  }
  return <div className="log-console">
    <div className="console-toolbar">
      <span><Terminal size={15} aria-hidden="true" /> {label}</span>
      <div>
        <label><input type="checkbox" checked={follow} onChange={e => setFollow(e.target.checked)} /> Follow</label>
        <button className="text-button" onClick={() => { setSnapshot(text); setPaused(!paused); }}>
          {paused ? <Play size={14} aria-hidden="true" /> : <Pause size={14} aria-hidden="true" />} {paused ? "Resume" : "Pause"}
        </button>
        {download ? <a className="text-button" href={download} download><Download size={14} aria-hidden="true" /> Download log</a>
          : <button className="text-button" onClick={save}><Download size={14} aria-hidden="true" /> Save view</button>}
      </div>
    </div>
    {truncated && <p className="console-note">Showing the latest 64 KiB. Earlier output is outside this view.</p>}
    <pre ref={viewport} tabIndex={0} aria-label={label}>{visible || "Waiting for output…"}</pre>
  </div>;
}

type Node = { hostname: string; role: string; status: string; last_error?: string };
type Logs = { text: string; truncated: boolean; sources: { id: string; label: string }[] };

function NodeConsole({ node }: { node: Node }) {
  const [source, setSource] = useState("daemon");
  const logs = usePoll<Logs>(`/api/monitoring/logs?${new URLSearchParams({ hostname: node.hostname, source })}`, 1000);
  return <>
    <div className="toolbar">
      <strong>{node.hostname} · {node.role}</strong><Badge status={node.status} />
      <label>Log source <select value={source} onChange={e => setSource(e.target.value)} aria-label="Log source">
        {(logs.data?.sources ?? [{ id: "daemon", label: "Daemon / service" }]).map(s => <option key={s.id} value={s.id}>{s.label}</option>)}
      </select></label>
    </div>
    {node.last_error && <Notice tone="error">{node.last_error}</Notice>}
    <LoadState {...logs} retry={logs.refresh} />
    <LogConsole text={logs.data?.text ?? ""} truncated={logs.data?.truncated} label={`${node.hostname} logs`} />
  </>;
}

export function MonitoringView() {
  const nodes = usePoll<{ nodes: Node[] }>("/api/monitoring", 1000);
  const [selected, setSelected] = useState("");
  const active = nodes.data?.nodes.find(n => n.hostname === selected) ?? nodes.data?.nodes[0];
  return <Panel title="Node log monitoring" description="Live daemon and training output, refreshed every second. Installation output is available in LAN discovery. Logs from an offline daemon cannot be fetched through its API.">
    <LoadState {...nodes} retry={nodes.refresh} />
    <div className="monitor-layout">
      <div className="monitor-nodes" aria-label="Choose a node">
        {nodes.data?.nodes.map(n => <button key={n.hostname} className={active?.hostname === n.hostname ? "selected" : ""} onClick={() => setSelected(n.hostname)}>
          <strong>{n.hostname}</strong><small>{n.role}</small><Badge status={n.status} />
        </button>)}
      </div>
      <div className="monitor-output">{active ? <NodeConsole node={active} key={active.hostname} /> : <Empty title="No nodes configured">Generate config.yaml to prepare your controller.</Empty>}</div>
    </div>
  </Panel>;
}
