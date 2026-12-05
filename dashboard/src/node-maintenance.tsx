import { useState } from "react";
import { api, usePoll } from "./api";
import { ConnectionForm, OperationProgress, type MaintenancePlan } from "./onboarding";
import { Modal, Notice } from "./ui";

export function useNodeMaintenance(onFinished: () => void) {
  const [plan, setPlan] = useState<MaintenancePlan>();
  const [operation, setOperation] = useState<string>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const history = usePoll<{ last_maintenance_operation?: string }>("/api/onboarding/candidates");
  async function open(action: "reinitialize" | "uninstall", hostnames: string[]) {
    setBusy(true);
    setError("");
    try {
      const result = await api<MaintenancePlan>("/api/onboarding/maintenance/plan", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action, hostnames }), signal: AbortSignal.timeout(120000),
      });
      setPlan(result);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }
  const id = operation ?? history.data?.last_maintenance_operation;
  return { open, busy, content: <>
    {error && <Notice tone="error">{error}</Notice>}
    {id && <OperationProgress id={id} onReady={onFinished} onRefreshCluster={onFinished} />}
    {plan && <Modal title={plan.action === "uninstall" ? "Approve node uninstall" : "Approve node re-initialization"} onClose={() => setPlan(undefined)}>
      <ConnectionForm identities={plan.hosts} storage={plan.storage_server} maintenance={plan} onStarted={id => { setOperation(id); setPlan(undefined); history.refresh(); }} />
    </Modal>}
  </> };
}
