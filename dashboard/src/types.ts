export interface Worker {
  worker_id: string;
  hostname: string;
  port: number;
  status: string;
  cpu_percent: number;
  ram_total_mb: number;
  ram_available_mb: number;
  cache_disk_available_gb: number;
  temperature_c: number | null;
  active_jobs: number;
  uptime_seconds: number;
  consecutive_failures: number;
}
export interface Overview {
  controller_hostname: string;
  configured_controller: string;
  total_workers: number;
  available_workers: number;
  busy_workers: number;
  unavailable_workers: number;
  active_jobs: number;
  total_cached_bytes: number;
  total_checkpoints: number;
  subnet: string;
}
export interface Rank {
  hostname: string;
  port: number;
  rank: number;
  status: string;
  epoch: number;
  global_step: number;
  loss: number;
  throughput_samples_per_sec: number;
  error_message: string;
}
export interface Placement {
  hostname: string;
  rank: number;
  score?: number;
  cache_locality?: number;
  port?: number;
}
export interface Job {
  job_id: string;
  dataset_id?: string;
  dataset_version?: string;
  world_size?: number;
  status: string;
  epoch?: number;
  global_step?: number;
  loss?: number;
  throughput?: number;
  restarts?: number;
  start_time?: number;
  completion_time?: number;
  selected_nodes: Placement[];
  ranks: Rank[];
  config: Record<string, unknown>;
  metrics: Record<string, unknown>;
  source: string;
  stale?: boolean;
  stoppable: boolean;
  error_message?: string;
  last_checkpoint_path?: string;
}
export interface Observations {
  jobs: Job[];
  errors: { hostname: string; error: string }[];
}
export interface Checkpoint {
  job_id: string;
  checkpoint_name: string;
  epoch: number;
  loss: number;
  global_step: number;
  dataset_id: string;
  dataset_version: string;
  world_size: number;
  model_size_mb: number;
  total_size_mb: number;
  is_latest: boolean;
  verified_nodes: string[];
  saved_files: string[];
  mtime: number;
  path: string;
  locations: { hostname: string; path: string }[];
}
export interface Checkpoints {
  summary: {
    total_checkpoints: number;
    total_size_mb: number;
    nodes_accessible_count: number;
    nodes_count: number;
  };
  nodes: {
    hostname: string;
    role: string;
    accessible: boolean;
    checkpoint_dir: string;
    checkpoints_count: number;
    error_message?: string;
  }[];
  checkpoints: Checkpoint[];
}
export interface StorageNode {
  hostname: string;
  role: string;
  python_version?: string;
  torch_version?: string | null;
  platform?: string;
  mounts: {
    source: string;
    target: string;
    filesystem: string;
    options: string;
    stale_addr?: boolean;
    mounted_addr?: string;
    expected_addr?: string;
  }[];
  exports: { path: string; clients: string }[];
  errors: string[];
  error?: string;
  exports_source?: string;
  nfs_statistics?: string;
  stale_mounts?: string[];
  features?: string[];
  mount_health?: {
    checked_at: number;
    server_ips?: string[];
    mounts: { path: string; ok: boolean; stale: boolean; error?: string | null }[];
    last_heal?: { at: number; ok: boolean; reason: string; output: string } | null;
  } | null;
}
export interface SetupCheck {
  id: string;
  label: string;
  ok: boolean;
  detail: string;
}
export interface ControllerStatus {
  mode: "host" | "join";
  ready: boolean;
  storage_server: string;
  subnet: string;
  checks: SetupCheck[];
}
export interface PrepareResult {
  ok: boolean;
  error?: string;
  output: string;
  steps: { name: string; status: string }[];
  status: ControllerStatus;
}
export interface Dataset {
  dataset_id: string;
  version: string;
  files: number;
  bytes: number;
  classes?: number;
  has_manifest?: boolean;
  manifest_files?: number;
  manifest_stale?: boolean;
}
export interface Cache {
  hostname: string;
  cached_files: number;
  cached_bytes: number;
  cache_hits: number;
  cache_misses: number;
  error?: string;
}
export interface Host {
  ip: string;
  hostname: string;
  is_optimus_worker: boolean;
  is_controller: boolean;
  is_gateway: boolean;
  status?: string;
  port?: number;
}
