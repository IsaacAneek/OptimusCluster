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
function App() {
  const [view, setView] = useState<View>("overview");
  const [revision, setRevision] = useState(0);
  const [probing, setProbing] = useState(false);
  const [actionError, setActionError] = useState("");
  const overview = usePoll<Overview>("/api/overview", 1000);
  const current = navigation.find((n) => n.id === view)!;
  async function refresh() {
    setProbing(true);
    setActionError("");
    try {
      await api("/api/probe", { method: "POST" });
      overview.refresh();
      setRevision((n) => n + 1);
    } catch (e) {
      setActionError(String(e));
    } finally {
      setProbing(false);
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
              className="button secondary"
              onClick={refresh}
              disabled={probing}
            >
              <RefreshCw size={15} className={probing ? "spin" : ""} />
              {probing ? "Probing…" : "Refresh cluster"}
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
          <div key={`${view}-${revision}`}>
            {view === "overview" && (
              <OverviewView overview={overview} navigate={setView} />
            )}
            {view === "nodes" && <NodesView />}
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
createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
