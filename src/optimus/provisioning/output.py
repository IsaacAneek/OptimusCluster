"""Line-buffered Fabric output: secrets are removed before any storage/UI use."""

import threading


def redact(text, secrets):
    for secret in sorted((s for s in secrets if s), key=len, reverse=True):
        text = text.replace(secret, "[redacted]")
    return text


def failure_message(step, exc):
    result = getattr(exc, "result", None)
    if result is None:
        return f"{step}: {type(exc).__name__}: {exc}"
    detail = str(getattr(result, "stderr", "") or getattr(result, "stdout", ""))
    lines = [line for line in detail.splitlines() if line.strip()]
    tail = "\n".join(lines[-8:])
    return f'{step}: command exited {getattr(result, "exited", "unknown")}\n{tail}'.rstrip()


class NodeOutput:
    def __init__(self, append, secrets):
        self.append = append
        self.secrets = tuple(secrets)
        self.pending = ""
        self.lock = threading.Lock()

    def write(self, value):
        with self.lock:
            self.pending += value.replace("\r", "\n")
            while "\n" in self.pending:
                line, self.pending = self.pending.split("\n", 1)
                self.append(redact(line + "\n", self.secrets))
        return len(value)

    def finish(self):
        with self.lock:
            if self.pending:
                self.append(redact(self.pending, self.secrets))
                self.pending = ""

    def flush(self):
        # Fabric may flush between writes that split a password. Only publish
        # incomplete lines once the entire command has finished.
        pass

    def isatty(self):
        return False
