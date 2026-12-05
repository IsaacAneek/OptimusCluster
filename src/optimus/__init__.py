"""Optimus public API, loaded lazily so configuration needs no ML runtime."""
from importlib import import_module

__version__ = "0.1.0"
_EXPORTS = {
    "OptimusConfig": "optimus.cluster", "load_config": "optimus.cluster",
    "WorkerClient": "optimus.controller.communication", "WorkerClientManager": "optimus.controller.communication",
    "ProbeManager": "optimus.controller.probing", "WorkerNodeState": "optimus.controller.probing",
    "Dataset": "optimus.dataset", "DatasetManifest": "optimus.dataset",
    "Optimus": "optimus.sdk", "Trainer": "optimus.trainer", "WorkerServer": "optimus.worker.server",
    "OptimusDaemon": "optimus.worker.optimusd", "WorkerDaemon": "optimus.worker.optimusd",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module 'optimus' has no attribute {name!r}")
    value = getattr(import_module(_EXPORTS[name]), name)
    globals()[name] = value
    return value
