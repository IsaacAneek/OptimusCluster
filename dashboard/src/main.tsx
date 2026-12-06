import { StrictMode, useLayoutEffect, useState } from "react";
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
  Radar,
  Settings2,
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
import { ControllerSetupPanel } from "./setup";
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
const VALID_VIEWS = new Set<string>(navigation.map((n) => n.id));
function initialView(): View {
  try {
    const param = new URLSearchParams(window.location.search).get("tab");
    if (param && VALID_VIEWS.has(param)) return param as View;
  } catch {
    /* ignore invalid location */
  }
  return "overview";
}
export function App() {
  const [view, setViewState] = useState<View>(initialView);
  function setView(next: View) {
    setViewState(next);
    try {
      const url = new URL(window.location.href);
      if (next === "overview") url.searchParams.delete("tab");
      else url.searchParams.set("tab", next);
      window.history.replaceState(null, "", url.toString());
    } catch {
      /* ignore history restrictions */
    }
  }
  const [revision, setRevision] = useState(0);
  const [probing, setProbing] = useState(false);
  const [actionError, setActionError] = useState("");
  const [generating, setGenerating] = useState(false);
  const [configMessage, setConfigMessage] = useState("");
  const overview = usePoll<Overview>("/api/overview", 1000);
  const config = usePoll<{ generated_this_session: boolean }>("/api/config", 10000);
  const needsConfig = !!config.data && !config.data.generated_this_session && !configMessage;
  const connectionState = overview.error ? "offline" : overview.data ? "connected" : "connecting";
  const current = navigation.find((n) => n.id === view)!;
  useLayoutEffect(() => {
    if (window.scrollY > 0) window.scrollTo({ top: 0, behavior: "instant" });
  }, [view]);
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
      <a className="skip-link" href="#main">Skip to content</a>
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
            <Boxes size={25} aria-hidden="true" />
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
            <strong>Local cluster</strong>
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
              <n.icon size={19} aria-hidden="true" />
              {n.label}
              {view === n.id && (
                <ChevronRight size={15} className="nav-chevron" />
              )}
            </button>
          ))}
        </nav>
        <div className="sidebar-bottom">
          <div className="connection">
            <i className={connectionState} />
            {connectionState === "offline" ? "Controller unreachable" : connectionState === "connected" ? "Controller connected" : "Connecting to controller…"}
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
              className={`button ${needsConfig ? "primary generate-highlight" : "secondary"}`}
              onClick={generateConfig}
              aria-busy={generating}
              disabled={generating || probing}
              title="Rescan the current LAN, detect routes, regenerate config.yaml, and reload backend settings"
            >
              {generating ? <RefreshCw size={16} className="spin" aria-hidden="true" /> : <Settings2 size={16} aria-hidden="true" />}
              {generating ? "Generating…" : "Generate config.yaml"}
            </button>
            <button
              title="Probe configured workers and refresh dashboard data; does not scan the LAN or rewrite config.yaml"
              className="button secondary"
              onClick={refresh}
              aria-busy={probing}
              disabled={probing || generating}
            >
              {probing ? <RefreshCw size={16} className="spin" aria-hidden="true" /> : <Radar size={16} aria-hidden="true" />}
              {probing ? "Probing…" : "Probe Nodes"}
            </button>
          </div>
        </header>
        <main id="main" tabIndex={-1}>
          <div className="page-title" key={view}>
            <div>
              <h1>{current.label}</h1>
              <p>{current.description}</p>
            </div>
            <span className={`live-label ${connectionState}`}>
              <i />
              {overview.error ? "Updates unavailable" : overview.data ? "Live updates" : "Connecting…"}
            </span>
          </div>
          {actionError && (
            <div className="notice error" role="alert">
              {actionError}
            </div>
          )}
          {configMessage && <Notice tone="success">{configMessage}</Notice>}
          {needsConfig && (
            <div className="setup-guide">
              <div>
                <strong>Start with Generate config.yaml</strong>
                <p>Detect your active LAN IP and discover connected Raspberry Pi workers.</p>
              </div>
              <button
                className="button primary compact"
                onClick={generateConfig}
                aria-busy={generating}
                disabled={generating || probing}
              >
                {generating ? <RefreshCw size={14} className="spin" aria-hidden="true" /> : <Settings2 size={14} aria-hidden="true" />}
                {generating ? "Generating…" : "Generate now"}
              </button>
            </div>
          )}
          <div className="view-content" key={`${view}-${revision}`}>
            {view === "overview" && config.data && <ControllerSetupPanel compact />}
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
