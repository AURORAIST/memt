"""Shared infrastructure for the E1-E7 experiment suite.

Kept dependency free (stdlib only) so it runs against a live server exactly as
a client would: start/stop a server, drive /memt/control and /generate, and
summarize per-request latency and worker metrics.
"""

import json
import os
import signal
import socket
import statistics
import subprocess
import sys
import time
import uuid
from pathlib import Path

PYTHON = sys.executable
EXP_DIR = Path(__file__).resolve().parent
INFERENCE_DIR = EXP_DIR.parents[1]
REPO_ROOT = INFERENCE_DIR.parent
# In the unified monorepo the GMMR checkout lives under components/memt_stack.matrix_memory.
STACK_ROOT = REPO_ROOT.parent
GMMR_ROOT = STACK_ROOT / "packages" / "memt_stack.matrix_memory"
RESULTS_DIR = EXP_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Checkpoint locations are deployment-specific: point MEMT_MODEL_ROOT at the
# directory holding them, or pass --model to a script. The repository checkout
# keeps checkpoints one level above the stack root.
MODEL_ROOT = os.environ.get("MEMT_MODEL_ROOT", str(STACK_ROOT.parent / "models"))
DEFAULT_MODEL = str(Path(MODEL_ROOT) / "MemT-Qwen2-0.5B-Initial")
SECOND_MODEL = str(Path(MODEL_ROOT) / "MemT-Qwen3.5-0.8B-Initial")
BASE_MODEL = str(Path(MODEL_ROOT) / "Qwen3.5-0.8B")
GM_MR_PATH = str(GMMR_ROOT) if GMMR_ROOT.exists() else ""


def now_tag():
    return time.strftime("%Y%m%d-%H%M%S") + f"-{int(time.time() * 1000) % 1000:03d}"


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def port_open(port, timeout=0.3):
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=timeout):
            return True
    except OSError:
        return False


class Server:
    """A MemT (or vanilla SGLang) server with a fixed state directory."""

    def __init__(
        self,
        *,
        model=DEFAULT_MODEL,
        port=None,
        state_dir=None,
        capacity=2,
        commits=2,
        backend="file",
        env=None,
        extra_args=None,
        kind="memt",
        hierarchical_cache=True,
        log_name="server.log",
        startup_timeout=240,
    ):
        self.model = model
        self.port = port or free_port()
        self.state_dir = Path(
            state_dir or (EXP_DIR / "runs" / f"server-{uuid.uuid4().hex[:8]}")
        )
        self.capacity = capacity
        self.commits = commits
        self.backend = backend
        self.env = dict(env or {})
        self.extra_args = list(extra_args or [])
        self.kind = kind
        self.hierarchical_cache = hierarchical_cache
        self.startup_timeout = startup_timeout
        self.log_path = self.state_dir / "logs" / log_name
        self.proc = None
        self._log = None

    def command(self):
        if self.kind == "memt":
            cmd = [
                PYTHON,
                "-m",
                "memt_stack.inference.launch",
                "--model-path",
                self.model,
                "--state-directory",
                str(self.state_dir),
                "--state-layout",
                "paged",
                "--max-sessions-per-rank",
                str(self.capacity),
                "--tp-size",
                "1",
                "--enable-streaming-session",
                "--stream-interval",
                "1",
                "--max-inflight-commits-per-rank",
                str(self.commits),
                "--port",
                str(self.port),
            ]
        else:
            cmd = [
                PYTHON,
                "-m",
                "sglang.launch_server",
                "--model-path",
                self.model,
                "--host",
                "127.0.0.1",
                "--port",
                str(self.port),
                "--tp-size",
                "1",
                "--context-length",
                "32768",
            ]
            if self.hierarchical_cache:
                cmd += [
                    "--enable-hierarchical-cache",
                    "--hicache-ratio",
                    "2",
                    "--hicache-write-policy",
                    "write_through",
                ]
        return cmd + self.extra_args

    def _environment(self):
        env = os.environ.copy()
        paths = [
            str(INFERENCE_DIR),
            str(GMMR_ROOT),
            str(GMMR_ROOT / "memt_stack.snapshot_store"),
        ]
        env["PYTHONPATH"] = ":".join(path for path in paths if path) + (
            ":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
        )
        env["LD_LIBRARY_PATH"] = "/usr/lib/x86_64-linux-gnu:" + env.get(
            "LD_LIBRARY_PATH", ""
        )
        # The launcher has no --state-backend: the snapshot backend is an
        # environment choice. "file" is the default safetensors layout;
        # memt_stack.matrix_memory adds the crash-safe per-rank copy.
        env["MEMT_STATE_BACKEND"] = self.backend
        env.setdefault("MEMT_PREFETCH_SESSIONS", "2")
        env.update(self.env)
        return env

    def start(self):
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = open(self.log_path, "ab")
        cmd = self.command()
        self.proc = subprocess.Popen(
            cmd,
            cwd="/tmp",
            env=self._environment(),
            stdout=self._log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        deadline = time.monotonic() + self.startup_timeout
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(
                    f"server exited with {self.proc.returncode}; log: {self.log_path}\n"
                    + self.log_tail()
                )
            try:
                status, _ = http_get(self.port, "/health", timeout=1.0)
                if status == 200:
                    if self.kind == "memt":
                        status, _ = http_get(
                            self.port, "/memt/capabilities", timeout=2.0
                        )
                        if status == 200:
                            return self
                    else:
                        return self
            except OSError:
                pass
            time.sleep(0.25)
        self.stop()
        raise RuntimeError(
            f"server did not become healthy; log: {self.log_path}\n" + self.log_tail()
        )

    def stop(self, grace=8.0):
        if self.proc is None:
            return
        if self.proc.poll() is None:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self.proc.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                # ``kill`` also waits for the process and clears ``self.proc``.
                self.kill()
        self.proc = None
        if self._log is not None:
            self._log.close()
            self._log = None

    def kill(self):
        """Hard kill, as a crash would: no drain, no cleanup."""
        if self.proc is not None and self.proc.poll() is None:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
        self.proc = None
        if self._log is not None:
            self._log.close()
            self._log = None
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline and port_open(self.port):
            time.sleep(0.1)

    def restart(self):
        self.kill()
        return self.start()

    def log_tail(self, lines=30):
        try:
            with open(self.log_path, "rb") as stream:
                return b"".join(stream.readlines()[-lines:]).decode("utf-8", "replace")
        except OSError:
            return ""

    def cleanup(self):
        """Remove this server's state directory (KV copies can be large)."""
        import shutil

        shutil.rmtree(self.state_dir, ignore_errors=True)

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()
        return False


def http_get(port, path, timeout=30.0):
    import urllib.error
    import urllib.request

    request = urllib.request.Request(f"http://127.0.0.1:{port}{path}")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.loads(response.read() or b"{}")
    except urllib.error.HTTPError as error:
        try:
            body = json.loads(error.read() or b"{}")
        except ValueError:
            body = {}
        return error.code, body


class Client:
    def __init__(self, port, timeout=300.0):
        self.port = port
        self.timeout = timeout

    def _post(self, path, payload, timeout=None):
        import urllib.error
        import urllib.request

        request = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(
                request, timeout=timeout or self.timeout
            ) as response:
                return response.status, json.loads(response.read() or b"{}")
        except urllib.error.HTTPError as error:
            try:
                body = json.loads(error.read() or b"{}")
            except ValueError:
                body = {}
            return error.code, body
        except Exception as error:  # connection refused mid-crash
            return 0, {"error": {"type": type(error).__name__, "message": str(error)}}

    def control(self, action, session=None, **kwargs):
        return self._post(
            "/memt/control",
            {"epoch": None, "action": action, "session": session, **kwargs},
        )

    def create(self, session, retain_kv=True, **kwargs):
        return self.control("create", session, retain_kv=retain_kv, **kwargs)

    def acquire(self, session, ttl=300):
        return self.control("acquire", session, ttl=ttl)

    def release(self, session, lease):
        return self.control("release", session, lease=lease)

    def evict(self, session=None):
        return self.control("evict", session)

    def reset(self, session):
        return self.control("reset", session)

    def close(self, session):
        return self.control("close", session)

    def status(self, session):
        return self.control("status", session)

    def release_kv(self, session, lease):
        """Drop native KV for a session that no longer needs it."""
        return self.control("release_kv", session, lease=lease)

    def begin(self, session, lease, transaction):
        return self.control("begin", session, transaction=transaction, lease=lease)

    def publish(self, session, lease, transaction, memory_read=None):
        payload = {"transaction": transaction, "lease": lease}
        if memory_read is not None:
            payload["memory_read"] = memory_read
        return self.control("publish", session, **payload)

    def commit(self, session, lease, transaction, input_ids):
        payload = {
            "rid": f"memt|{session}|commit:{len(input_ids)}|{uuid.uuid4().hex}",
            "input_ids": input_ids,
            "sampling_params": {"max_new_tokens": 0, "n": 1, "ignore_eos": False},
            "memt_lease": lease,
            "memt_transaction": transaction,
            "stream": False,
        }
        return self._post("/generate", payload)

    def chat_turn(self, session, input_ids, *, max_new_tokens=8, commit=True):
        """One logical turn: query, then commit the Q/A pair into memory."""
        import time

        status, lease_body = acquire_with_retry(self, session)
        if status != 200:
            return {
                "status": status,
                "body": lease_body,
                "latency_ms": 0.0,
                "commit_status": None,
            }
        lease = lease_body["lease"]
        started = time.perf_counter()
        status, body = self.generate(
            session, input_ids, lease=lease, max_new_tokens=max_new_tokens
        )
        latency_ms = (time.perf_counter() - started) * 1000.0
        output = list((body or {}).get("output_ids") or [])
        commit_status = None
        error = None
        if status == 200 and commit:
            transaction = uuid.uuid4().hex
            begin_status, begin_body = 0, {}
            for attempt in range(80):
                begin_status, begin_body = self.begin(session, lease, transaction)
                if begin_status == 200:
                    break
                if "capacity exhausted" in error_text(begin_body).lower():
                    time.sleep(min(0.05, 0.004 * (attempt + 1)))
                    continue
                break
            if begin_status != 200:
                commit_status = begin_status
                error = begin_body
            else:
                tokens = list(input_ids) + output
                commit_status, error = self.commit(session, lease, transaction, tokens)
                if commit_status == 200:
                    publish_status, publish_body = self.publish(
                        session, lease, transaction
                    )
                    if publish_status != 200:
                        commit_status = publish_status
                        error = publish_body
                else:
                    self.control("abort", session, transaction=transaction, lease=lease)
        else:
            error = None
        self.release(session, lease)
        return {
            "status": status,
            "body": body,
            "latency_ms": latency_ms,
            "commit_status": commit_status,
            "error": None if commit_status in (None, 200) else error,
        }

    def metrics(self, reset=False):
        return http_get(
            self.port,
            f"/memt/metrics?reset={'true' if reset else 'false'}",
            timeout=120,
        )

    def metrics_aggregate(self, reset=False):
        status, body = self.metrics(reset=reset)
        if status != 200:
            return {}
        return body.get("aggregate") or {}

    def generate(
        self,
        session,
        input_ids,
        lease=None,
        max_new_tokens=8,
        greedy=True,
        timeout=None,
        ignore_eos=False,
        append=None,
    ):
        sampling = {
            "max_new_tokens": max_new_tokens,
            "n": 1,
            "skip_special_tokens": False,
            "ignore_eos": ignore_eos,
        }
        if greedy:
            sampling.update({"temperature": 0.0, "top_p": 1.0, "top_k": 1})
        payload = {
            "rid": f"memt|{session}|query|{uuid.uuid4().hex}",
            "input_ids": input_ids,
            "sampling_params": sampling,
            "stream": False,
        }
        if lease is not None:
            payload["memt_lease"] = lease
        if append is not None:
            payload["memt_append"] = append
        return self._post("/generate", payload, timeout=timeout)

    def generate_native(
        self, input_ids, max_new_tokens=8, timeout=None, ignore_eos=True
    ):
        sampling = {
            "max_new_tokens": max_new_tokens,
            "n": 1,
            "skip_special_tokens": False,
            "ignore_eos": ignore_eos,
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 1,
        }
        payload = {
            "rid": uuid.uuid4().hex,
            "input_ids": input_ids,
            "sampling_params": sampling,
            "stream": False,
        }
        return self._post("/generate", payload, timeout=timeout)


def percentile(values, fraction):
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, int(round(fraction * len(ordered))))
    return ordered[min(rank, len(ordered)) - 1]


def summarize(values, prefix="latency"):
    values = [float(value) for value in values]
    if not values:
        return {f"{prefix}_count": 0}
    return {
        f"{prefix}_count": len(values),
        f"{prefix}_mean_ms": statistics.fmean(values),
        f"{prefix}_p50_ms": percentile(values, 0.50),
        f"{prefix}_p95_ms": percentile(values, 0.95),
        f"{prefix}_p99_ms": percentile(values, 0.99),
        f"{prefix}_min_ms": min(values),
        f"{prefix}_max_ms": max(values),
    }


def error_text(body):
    error = (body or {}).get("error") or {}
    if isinstance(error, dict):
        return f"{error.get('type')}: {error.get('message')}"
    return str(error)


def is_capacity_error(status, body):
    return status in (409, 429, 503)


def create_with_retry(client, session, *, retain_kv=True, attempts=120, deadline=120.0):
    started = time.monotonic()
    last = (0, {})
    for attempt in range(attempts):
        status, body = client.create(session, retain_kv=retain_kv)
        last = (status, body)
        if status == 200:
            return status, body
        if not is_capacity_error(status, body):
            return status, body
        if time.monotonic() - started > deadline:
            break
        time.sleep(min(0.05, 0.004 * (attempt + 1)))
    return last


def acquire_with_retry(client, session, *, ttl=300, attempts=60, deadline=60.0):
    started = time.monotonic()
    last = (0, {})
    for attempt in range(attempts):
        status, body = client.acquire(session, ttl=ttl)
        last = (status, body)
        if status == 200:
            return status, body
        message = error_text(body).lower()
        if "unknown session" not in message and not is_capacity_error(status, body):
            return status, body
        if time.monotonic() - started > deadline:
            break
        time.sleep(min(0.05, 0.004 * (attempt + 1)))
    return last


def warmup(port, *, retain_kv=True, session="warmup"):
    """One throwaway turn so the first measured request is not the cold one."""
    client = Client(port)
    status, body = create_with_retry(client, session, retain_kv=retain_kv)
    if status != 200:
        return False
    status, lease_body = acquire_with_retry(client, session)
    if status != 200:
        return False
    lease = lease_body["lease"]
    client.generate(session, [1, 2, 3, 4, 5, 6, 7, 8], lease=lease, max_new_tokens=4)
    client.release(session, lease)
    client.evict(session)
    return True


def _model_tag(payload):
    """Filesystem-safe tag for every configured model, so ``latest`` never mixes."""
    config = payload.get("config") or {}
    models = config.get("models") or config.get("model") or "unknown"
    if isinstance(models, str):
        models = [part for part in models.split(",") if part]
    names = [Path(model).name for model in models] or ["unknown"]
    return "-".join(
        "".join(
            character if character.isalnum() or character in "._-" else "-"
            for character in name
        )
        for name in names
    )


def write_result(name, payload):
    text = json.dumps(payload, indent=2, sort_keys=True)
    path = RESULTS_DIR / f"{name}-{now_tag()}.json"
    path.write_text(text)
    # Model-tagged latest: a Qwen3.5 appendix run must never overwrite the
    # Qwen2 main-result file.
    latest = RESULTS_DIR / f"latest-{name}-{_model_tag(payload)}.json"
    latest.write_text(text)
    return path


def print_table(rows, columns):
    widths = {column: len(column) for column in columns}
    for row in rows:
        for column in columns:
            widths[column] = max(widths[column], len(str(row.get(column, ""))))
    header = "  ".join(column.ljust(widths[column]) for column in columns)
    print(header)
    print("  ".join("-" * widths[column] for column in columns))
    for row in rows:
        print(
            "  ".join(
                str(row.get(column, "")).ljust(widths[column]) for column in columns
            )
        )
