import { StrictMode, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Activity,
  Boxes,
  ChevronRight,
  Database,
  HardDrive,
  LayoutDashboard,
  Network,
  RefreshCw,
  Server,
  Terminal,
} from "lucide-react";
import { usePoll, api } from "./api";
import type { Overview } from "./types";
import {
  OverviewView,
  NodesView,
  JobsView,
  StorageView,
  CheckpointsView,
  DiscoveryView,
} from "./views";
import "./style.css";
import { Notice } from "./ui";
import { MonitoringView } from "./monitoring";
const navigation = [
  {
    id: "overview",
    label: "Overview",
    icon: LayoutDashboard,
    description: "Your training cluster, at a glance.",
  },
  {
    id: "nodes",
    label: "Nodes",
    icon: Server,
    description: "Resource health and environment readiness.",
  },
  {
    id: "monitoring",
    label: "Monitoring",
    icon: Terminal,
    description: "Live daemon, training, and installation diagnostics.",
  },
  {
    id: "jobs",
    label: "Training jobs",
    icon: Activity,
    description: "Follow every rank. Find the failure.",
  },
  {
    id: "storage",
    label: "Storage & data",
    icon: Database,
    description: "Shared storage, dataset versions, and local cache.",
  },
  {
    id: "checkpoints",
    label: "Checkpoints",
    icon: HardDrive,
    description: "Training artifacts across your cluster.",
  },
  {
    id: "discovery",
    label: "LAN discovery",
    icon: Network,
    description: "Find workers and inspect your network.",
  },
] as const;
type View = (typeof navigation)[number]["id"];
export function App() {
  const [view, setView] = useState<View>("overview");
  const [revision, setRevision] = useState(0);
  const [probing, setProbing] = useState(false);
  const [actionError, setActionError] = useState("");
  const [generating, setGenerating] = useState(false);
  const [configMessage, setConfigMessage] = useState("");
  const overview = usePoll<Overview>("/api/overview", 1000);
  const config = usePoll<{ generated_this_session: boolean }>("/api/config", 10000);
  const needsConfig = !config.data?.generated_this_session && !configMessage;
  const current = navigation.find((n) => n.id === view)!;
  async function refresh() {
    setProbing(true);
    setActionError("");
    try {
      await api("/api/probe", { method: "POST" });
      overview.refresh();
      config.refresh();
      setRevision((n) => n + 1);
    } catch (e) {
      setActionError(String(e));
    } finally {
      setProbing(false);
    }
  }
  async function generateConfig() {
    setGenerating(true);
    setActionError("");
    setConfigMessage("");
    try {
      const result = await api<{
        config_path: string;
        network: { subnet: string; gateway: string };
        warnings: string[];
      }>("/api/config/generate", {
        method: "POST",
        signal: AbortSignal.timeout(300000),
      });
      setConfigMessage(
        `Generated ${result.config_path}. Subnet: ${result.network.subnet || "unavailable"}; gateway: ${result.network.gateway || "none detected"}. ${result.warnings.join(" ")}`,
      );
      overview.refresh();
      config.refresh();
      setRevision((n) => n + 1);
    } catch (error) {
      setActionError(error instanceof Error ? error.message : String(error));
    } finally {
      setGenerating(false);
    }
  }
  return (
    <div className="shell">
      <aside className="sidebar">
        <a
          className="brand"
          href="#"
          onClick={(e) => {
            e.preventDefault();
            setView("overview");
          }}
        >
          <span className="brand-symbol">
            <Boxes size={25} />
          </span>
          <span>
            optimus<small>CLUSTER CONSOLE</small>
          </span>
        </a>
        <div className="workspace">
          <span className="workspace-icon">
            <Terminal size={17} />
          </span>
          <div>
            <strong>Development cluster</strong>
            <small>{overview.data?.controller_hostname || "Connecting…"}</small>
          </div>
          <span className="mvp">MVP</span>
        </div>
        <div className="nav-label">WORKSPACE</div>
        <nav aria-label="Main navigation">
          {navigation.map((n) => (
            <button
              key={n.id}
              aria-current={view === n.id ? "page" : undefined}
              className={view === n.id ? "active" : ""}
              onClick={() => setView(n.id)}
            >
              <n.icon size={19} />
              {n.label}
              {view === n.id && (
                <ChevronRight size={15} className="nav-chevron" />
              )}
            </button>
          ))}
        </nav>
        <div className="sidebar-bottom">
          <div className="connection">
            <i className={overview.error ? "offline" : ""} />
            {overview.error ? "Controller unreachable" : "Controller connected"}
          </div>
          <p>
            Small machines.
            <br />
            One training cluster.
          </p>
          <span>Optimus / 0.1</span>
        </div>
      </aside>
      <div className="content">
        <header className="topbar">
          <div>
            <span>Workspace</span>
            <ChevronRight size={14} />
            <strong>{current.label}</strong>
          </div>
          <div className="refresh-status">
            <span>
              {overview.error
                ? "Updates unavailable"
                : overview.updated
                  ? `Updated ${overview.updated.toLocaleTimeString()}`
                  : "Connecting…"}
            </span>
            <button
              className={`button primary ${needsConfig ? "generate-highlight" : ""}`}
              onClick={generateConfig}
              disabled={generating || probing}
              title="Rescan the current LAN, detect routes, regenerate config.yaml, and reload backend settings"
            >
              <RefreshCw size={15} className={generating ? "spin" : ""} />
              {generating ? "Generating…" : "Generate config.yaml"}
            </button>
            <button
              title="Probe configured workers and refresh dashboard data; does not scan the LAN or rewrite config.yaml"
              className="button secondary"
              onClick={refresh}
              disabled={probing || generating}
            >
              <RefreshCw size={15} className={probing ? "spin" : ""} />
              {probing ? "Probing…" : "Probe Nodes"}
            </button>
          </div>
        </header>
        <main id="main">
          <div className="page-title">
            <div>
              <div className="eyebrow">
                OPTIMUS / {current.id.toUpperCase()}
              </div>
              <h1>{current.label}</h1>
              <p>{current.description}</p>
            </div>
            <span className="live-label">
              <i />
              Auto refresh
            </span>
          </div>
          {actionError && (
            <div className="notice error" role="alert">
              {actionError}
            </div>
          )}
          {configMessage && <Notice tone="success">{configMessage}</Notice>}
          {needsConfig && <div className="setup-guide"><Network size={20} /><div><strong>Start with Generate config.yaml</strong><p>Detect your LAN and use this PC as the default NFS server. Discovery runs only when you request it.</p></div></div>}
          <div key={`${view}-${revision}`}>
            {view === "overview" && (
              <OverviewView overview={overview} navigate={setView} />
            )}
            {view === "nodes" && <NodesView />}
            {view === "monitoring" && <MonitoringView />}
            {view === "jobs" && <JobsView />}
            {view === "storage" && <StorageView />}
            {view === "checkpoints" && <CheckpointsView />}
            {view === "discovery" && (
              <DiscoveryView
                onScan={() => {
                  overview.refresh();
                  setRevision((n) => n + 1);
                }}
              />
            )}
          </div>
          <footer>
            Optimus distributed training{" "}
            <span>Local control plane · Gloo / CPU</span>
          </footer>
        </main>
      </div>
    </div>
  );
}
const root = document.getElementById("root");
if (root)
  createRoot(root).render(
    <StrictMode>
      <App />
    </StrictMode>,
  );
