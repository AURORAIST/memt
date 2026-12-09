"""One entry point for native MemT training and published benchmark evaluation.

This module orchestrates existing implementations. It neither implements a
training algorithm nor substitutes a scoring rule when a provider is absent.
"""
import argparse
import fcntl
import hashlib
import json
import os
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from memt_stack.training.artifacts import (
    Blocked,
    checkpoint_digest,
    dump,
    native_checkpoint,
    read_json,
    sha256,
)
from memt_stack.training.benchmarks import get_benchmark
from memt_stack.training.config import load_config

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent
TRAINING_ROOT = PACKAGE.parent
PROJECT_ROOT = TRAINING_ROOT.parent


def judge_environment(config):
    if config["evaluation"]["judge_provider"] != "ollama":
        raise Blocked("当前精简流程使用本机 Ollama judge；请设置 judge_provider=ollama")
    from memt_stack.training.evaluation.judge import prepare
    return prepare(config)


def generation_settings(config, run_directory):
    """Scoring-only changes must not trigger new training or generation."""
    result = json.loads(json.dumps(config))
    result.pop("eval_python", None)
    for key in ("judge_provider", "ollama_judge", "judge_model", "judge_env_file", "judge_runs", "judge_workers", "nlp_options"):
        result["evaluation"].pop(key, None)
    trained = result.get("trained_checkpoint", "")
    prefix = str(Path(run_directory).resolve())
    if trained.startswith(prefix + os.sep):
        result["trained_checkpoint"] = "{run_directory}" + trained[len(prefix):]
    return result


def provenance_sources(config):
    c = config
    files = [Path(c["memt_repo"]) / "src/memt_stack/inference/client/native.py",
             Path(c["memt_repo"]) / "src/memt_stack/inference/client/session.py",
             Path(c["memt_repo"]) / "src/memt_stack/inference/client/chat_format.py",
             Path(c["memt_repo"]) / "src/memt_stack/inference/models/common/snapshot_identity.py",
             Path(c["memt_repo"]) / "src/memt_stack/inference/launch.py"]
    files.extend(Path(c["eval_repo"]) / relative for relative in get_benchmark(c).public_sources)
    files.extend(sorted((PACKAGE / "benchmarks").glob("*.py")))
    files.extend(sorted((Path(c["memt_repo"]) / "src/memt_stack/inference/models/qwen2").glob("*.py")))
    files.extend(sorted((Path(c["memt_repo"]) / "src/memt_stack/inference/models/qwen35").glob("*.py")))
    files.extend(sorted((TRAINING_ROOT / "vendor/memt_nano_hf").glob("*.py")))
    files.extend([Path(c["memt_repo"]) / "src/memt_stack/inference/models/qwen/layer.py",
                  Path(c["memt_repo"]) / "src/memt_stack/inference/models/qwen/ops/packed.py"])
    files.extend(PACKAGE / name for name in (
        "artifacts.py", "config.py", "data/prepare.py", "train/native.py",
        "models/memory.py", "models/qwen35.py", "evaluation/native_inference.py",
        "evaluation/validate_native.py", "train/export.py"))
    return files


def compatible_generation(config, root):
    pointer = Path(root) / "report.json"
    if not pointer.is_file():
        return None
    try:
        latest = read_json(pointer)
        if latest.get("relocation"):
            return None
        run = Path(latest["run_directory"]).resolve()
        if not run.is_relative_to(Path(root).resolve()):
            return None
        old = read_json(run / "config.json")
        if generation_settings(old, run) != generation_settings(config, run):
            return None
        for name in ("before", "train", "after"):
            stage = latest["stages"][name]
            if stage["status"] != "complete" or any(not Path(p).is_file() or sha256(p) != digest for p, digest in stage["artifact_hashes"].items()):
                return None
        for path, digest in read_json(run / "provenance.json")["files"].items():
            if not Path(path).is_file() or sha256(path) != digest:
                return None
        # Training, memory and inference sources are included in provenance.
        return run
    except (OSError, KeyError, ValueError):
        return None


def publish_judge_result(report, comparison):
    qualified = comparison.get("judge", {}).get("basic_controls_passed", True)
    before, after = comparison["before"]["accuracy"], comparison["after"]["accuracy"]
    required = comparison.get("judge_required", True)
    report.update(judge=comparison.get("judge", {}), judge_required=required,
                  judge_qualified=qualified if required else None, score_valid=qualified,
                  raw_judge_scores={"before": before, "after": after},
                  accuracy_before=before if qualified else None, accuracy_after=after if qualified else None,
                  public_score_improved=(after > before) if qualified else None)


class Flow:
    def __init__(self, config, run_root=None):
        self.config = json.loads(json.dumps(config))
        self.root = Path(run_root or config["run_root"])
        material = json.dumps(config, sort_keys=True).encode()
        for path in [PACKAGE / name for name in (
                "pipeline/flow.py", "evaluation/native_inference.py",
                "evaluation/score_locomo.py", "evaluation/score_personamem.py",
                "train/export.py", "train/native.py", "models/memory.py",
                "serving/serve.py", "evaluation/validate_native.py",
                "evaluation/judge.py")]:
            material += path.read_bytes()
        for path in provenance_sources(config):
            material += path.read_bytes()
        revision = hashlib.sha256(material).hexdigest()[:16]
        reused = compatible_generation(config, self.root)
        self.reusing_generation = reused is not None
        self.output = reused or self.root / revision
        self.identity = read_json(self.output / "report.json")["workflow_id"] if reused else revision
        self.output.mkdir(parents=True, exist_ok=True)
        if self.config.get("trained_checkpoint"):
            self.config["trained_checkpoint"] = self.config["trained_checkpoint"].format(run_directory=str(self.output))
        self.path = self.output / "report.json"
        self.report = read_json(self.path) if self.path.exists() else {
            "workflow_id": self.identity, "status": "pending", "stages": {},
            "dataset": get_benchmark(config).name,
            "scope": config["evaluation"]["scope"], "official_memt_full_reproduction": False,
            "accuracy_before": None, "accuracy_after": None}
        self.report["evaluation_revision"] = revision
        if reused:
            self.report["generation_reused_without_retraining"] = True
        dump(self.output / "config.json", self.config)

    def save(self):
        self.report["updated_utc"] = datetime.now(timezone.utc).isoformat()
        dump(self.path, self.report)
        dump(self.root / "report.json", self.report | {"run_directory": str(self.output)})

    def stage(self, name, action, *, cache=False, signature=None):
        previous = self.report["stages"].get(name, {})
        if cache and previous.get("status") == "complete" and previous.get("input_signature") == signature and all(Path(p).is_file() and sha256(p) == digest for p, digest in previous.get("artifact_hashes", {}).items()):
            print(f"[复用] {name}", flush=True)
            return previous.get("result")
        self.report["status"] = "running"
        self.report["stages"][name] = {"status": "running", "attempt": previous.get("attempt", 0) + 1, "input_signature": signature}
        self.save()
        print(f"[执行] {name}", flush=True)
        try:
            result = action() or {}
            self.report["stages"][name].update(status="complete", result=result,
                artifact_hashes={str(path): sha256(path) for path in result.get("artifacts", [])})
            self.save()
            return result
        except BaseException as exc:
            state = "blocked" if isinstance(exc, Blocked) else "failed"
            self.report["status"] = state
            self.report["stages"][name].update(status=state, error=str(exc))
            self.save()
            raise

    def command(self, stage, argv, *, cwd=None, env=None):
        attempts = self.report["stages"].get(stage, {}).get("attempt", 1)
        log = self.output / "logs" / f"{stage}-{attempts}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("w") as stream:
            result = subprocess.run(argv, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT, check=False)
        if result.returncode:
            raise RuntimeError(f"{stage} 命令失败（{result.returncode}），日志：{log}")
        return log

    def environment(self):
        c = self.config
        for key in ("python", "eval_python"):
            if not Path(c[key]).is_file():
                raise Blocked(f"Python 环境不存在：{c[key]}")
        files = provenance_sources(c)
        if any(not item.is_file() for item in files):
            raise Blocked("缺少 MemT 原生客户端或 OmniMemEval 源文件")
        provenance = {"files": {str(item): sha256(item) for item in files}}
        for key in ("memt_repo", "eval_repo"):
            provenance[key] = subprocess.check_output(["git", "-C", c[key], "rev-parse", "HEAD"], text=True).strip()
        # Do not silently use a locally edited scoring rule.
        for relative in get_benchmark(c).public_sources:
            original = subprocess.check_output(["git", "-C", c["eval_repo"], "show", "HEAD:" + relative])
            if original != (Path(c["eval_repo"]) / relative).read_bytes():
                raise Blocked(f"官方评分实现被修改：{relative}")
        path = self.output / "provenance.json"
        dump(path, provenance)
        return {"artifacts": [str(path)], "free_gib": shutil.disk_usage(self.root).free / 1024**3}

    def prepare_model(self):
        c = self.config
        target = Path(c["initial_checkpoint"])
        if not target.exists():
            self.command("prepare_model", [c["python"], str(TRAINING_ROOT / "export_checkpoint.py"),
                "--base", c["adaptation"]["base_checkpoint"], "--output", str(target)])
        info = native_checkpoint(target)
        return {"checkpoint": info, "artifacts": [str(target / name) for name in ("config.json", "memory.safetensors", "model.safetensors.index.json")]}

    def data(self):
        path = self.output / "data-manifest.json"
        log = self.command("data", [self.config["python"], str(TRAINING_ROOT / "prepare_data.py"),
            "--config", str(self.output / "config.json"), "--output", str(path)])
        return {"artifacts": [str(path)], "log": str(log), **read_json(path)}

    def readiness(self):
        c = self.config
        issues = []
        info = None
        try:
            info = native_checkpoint(c.get("initial_checkpoint"))
        except Blocked as exc:
            issues.append(str(exc))
        if not c["trainer"].get("argv") or not c["trainer"].get("implementation_source"):
            issues.append("缺少训练入口及来源：trainer.argv / implementation_source；不会调用之前自定义的训练脚本代替")
        if not c.get("trained_checkpoint") or c.get("trained_checkpoint") == c.get("initial_checkpoint"):
            issues.append("需要独立的 trained_checkpoint 输出目录，禁止覆盖初始权重")
        available = shutil.disk_usage(self.root).free / 1024**3
        # A verified rescore only writes small logs/judgments, not checkpoints.
        required_free = min(c["minimum_free_gib"], 0.05) if self.reusing_generation else c["minimum_free_gib"]
        if available < required_free:
            issues.append(f"磁盘仅剩 {available:.3f} GiB，低于当前阶段要求 {required_free} GiB")
        benchmark = get_benchmark(c)
        try:
            benchmark.manifest()
        except (OSError, ValueError) as exc:
            issues.append(f"数据未就绪：{exc}；先运行同一配置的 --prepare-data")
        modules = (["openai", "dotenv", "nltk", "rouge_score", "bert_score", "scipy", "tiktoken", "transformers", "rich", "numpy"]
                   if benchmark.requires_judge else ["numpy", "pandas", "openpyxl", "huggingface_hub"])
        result = subprocess.run([c["eval_python"], "-c", "import importlib.util,json;names=" + repr(modules) + ";print(json.dumps([x for x in names if importlib.util.find_spec(x) is None]))"], text=True, capture_output=True)
        missing = json.loads(result.stdout) if not result.returncode else ["评分环境无法启动"]
        if missing:
            issues.append("OmniMemEval 评分环境缺少依赖：" + ", ".join(missing))
        judge_pending = None
        if benchmark.requires_judge:
            try:
                judge_environment(c)
            except (Blocked, OSError, ValueError) as exc:
                judge_pending = str(exc)
                issues.append("Ollama judge 未就绪：" + judge_pending)
        if issues:
            dump(self.output / "requirements.json", {"ready": False, "issues": issues})
            raise Blocked("\n".join(issues))
        return {"checkpoint": info, "judge_required": benchmark.requires_judge,
                "judge_model": c["evaluation"].get("judge_model") if benchmark.requires_judge else None, "judge_pending": judge_pending,
                "free_gib": available, "required_free_gib": required_free, "reuse_verified_generation": self.reusing_generation}

    @contextmanager
    def native_server(self, checkpoint, phase):
        c = self.config
        native_checkpoint(checkpoint)
        port = c["server"]["port"]
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", port)) == 0:
                raise Blocked(f"原生服务端口 {port} 已占用；不会连接或停止不属于本流程的服务")
        values = dict(c["server"], python=c["python"], checkpoint=str(checkpoint), port=str(port),
                      state_directory=str(self.output / phase / "states"))
        argv = [part.format_map(values) for part in c["server"]["argv"]]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", OMP_NUM_THREADS="4", TOKENIZERS_PARALLELISM="false",
                   MEMT_NO_AUTOTUNE="1", MEMT_EXPERIMENT_PREFILL_GRAPH="0", MEMT_EXPERIMENT_DECODE_GRAPH="0", MEMT_EXPERIMENT_MEMORY_DECODE_GRAPH="0")
        env["PYTHONPATH"] = str(Path(c["memt_repo"]) / "src") + os.pathsep + env.get("PYTHONPATH", "")
        log = self.output / "logs" / f"{phase}-server.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a") as stream:
            server = subprocess.Popen(argv, cwd=Path(c["memt_repo"]), env=env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                deadline = time.monotonic() + c["server"]["startup_timeout_seconds"]
                while True:
                    if server.poll() is not None:
                        raise RuntimeError(f"原生服务启动失败，日志：{log}")
                    try:
                        with urllib.request.urlopen(f"http://127.0.0.1:{port}/memt/capabilities", timeout=2) as response:
                            if json.load(response).get("protocol"):
                                break
                    except (OSError, ValueError):
                        pass
                    if time.monotonic() >= deadline:
                        raise RuntimeError(f"原生服务启动超时，日志：{log}")
                    time.sleep(0.5)
                yield f"http://127.0.0.1:{port}"
            finally:
                if server.poll() is None:
                    os.killpg(server.pid, signal.SIGTERM)
                    try:
                        server.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        os.killpg(server.pid, signal.SIGKILL)
                        server.wait()

    def inference(self, phase, checkpoint):
        target = self.output / phase
        target.mkdir(exist_ok=True)
        with self.native_server(checkpoint, phase) as url:
            log = self.command(phase, [self.config["python"], str(TRAINING_ROOT / "native_inference.py"),
                                      "--config", str(self.output / "config.json"), "--checkpoint", checkpoint,
                                      "--url", url, "--output", str(target)])
        alignment_log = self.command(phase + "-alignment", [self.config["python"], str(TRAINING_ROOT / "validate_native.py"),
            "--config", str(self.output / "config.json"), "--checkpoint", checkpoint, "--phase-directory", str(target)])
        return {"artifacts": [str(target / "responses.json"), str(target / "inference.json"), str(target / "native-alignment.json")],
                "log": str(log), "alignment_log": str(alignment_log), "checkpoint_sha256": checkpoint_digest(checkpoint)}

    def train(self):
        c = self.config
        destination = Path(c["trained_checkpoint"])
        if destination.exists() and any(destination.iterdir()):
            raise Blocked("训练输出目录已非空，需由训练器提供明确的 resume 行为，不能直接覆盖")
        values = {"python": c["python"], "initial_checkpoint": c["initial_checkpoint"],
                  "trained_checkpoint": c["trained_checkpoint"], "run_directory": str(self.output)}
        before = checkpoint_digest(c["initial_checkpoint"])
        log = self.command("train", [part.format_map(values) for part in c["trainer"]["argv"]])
        native_checkpoint(destination)
        if before != checkpoint_digest(c["initial_checkpoint"]):
            raise RuntimeError("训练改变了初始权重目录，无法保持训练前后比较")
        if before == checkpoint_digest(destination):
            raise RuntimeError("训练后权重未改变，不能把复制权重当作训练完成")
        metadata = self.output / "training-checkpoint.json"
        dump(metadata, {"implementation_source": c["trainer"]["implementation_source"], "checkpoint": str(destination), "hashes": checkpoint_digest(destination)})
        return {"artifacts": [str(metadata), str(destination / "config.json"), str(destination / "memory.safetensors"), str(destination / "model.safetensors.index.json")], "log": str(log)}

    def score(self):
        benchmark = get_benchmark(self.config)
        argv = [self.config["eval_python"], str(TRAINING_ROOT / benchmark.scoring_script), "--run", str(self.output)]
        artifacts = []
        if benchmark.requires_judge:
            judge_environment(self.config)
            from memt_stack.training.evaluation.judge import running
            with running(self.config, self.output):
                log = self.command("score", argv)
            artifacts += [str(self.output / name) for name in ("judge-provenance.json", "local-judge-controls.json")]
        else:
            log = self.command("score", argv)
        path = self.output / "comparison.json"
        publish_judge_result(self.report, read_json(path))
        return {"artifacts": [str(path), *artifacts], "log": str(log)}

    def auxiliary(self):
        if not get_benchmark(self.config).requires_judge:
            return {"applicable": False, "reason": "Published multiple-choice accuracy has no lexical auxiliary metric"}
        log = self.command("auxiliary", [self.config["eval_python"], str(TRAINING_ROOT / "score_locomo.py"), "--run", str(self.output), "--auxiliary-only"])
        path = self.output / "auxiliary-comparison.json"
        self.report["auxiliary_metrics"] = read_json(path)
        return {"artifacts": [str(path)], "log": str(log)}

    def deploy(self):
        deployment = self.config.get("deployment", {})
        if not deployment.get("enabled"):
            return {"enabled": False}
        unit_name = deployment["unit_name"]
        if unit_name != "memt-server.service":
            raise ValueError("Only this task's memt-server.service can be managed")
        unit = Path.home() / ".config/systemd/user" / unit_name
        unit.parent.mkdir(parents=True, exist_ok=True)
        if unit.is_symlink():
            unit.unlink()
        pointer = self.root / "deployed.json"
        dump(pointer, {"run_directory": str(self.output)})
        entry = " ".join(shlex.quote(part) for part in [self.config["python"], str(TRAINING_ROOT / "serve.py"), "--run-root", str(self.root)])
        unit.write_text("[Unit]\nDescription=MemT native single-GPU workflow server\nAfter=network-online.target\n\n[Service]\nType=simple\nExecStart=" + entry +
                        "\nRestart=on-failure\nRestartSec=10\nTimeoutStopSec=60\nKillMode=control-group\nUMask=0077\nEnvironment=PYTHONUNBUFFERED=1\n\n[Install]\nWantedBy=default.target\n")
        self.command("deploy-enable", ["systemctl", "--user", "enable", "--force", unit_name])
        for action in ("daemon-reload", "restart"):
            argv = ["systemctl", "--user", action] + ([unit_name] if action == "restart" else [])
            self.command("deploy-" + action, argv)
        deadline = time.monotonic() + self.config["server"]["startup_timeout_seconds"]
        url = f"http://127.0.0.1:{deployment['port']}"
        while time.monotonic() < deadline:
            try:
                with urllib.request.urlopen(url + "/memt/capabilities", timeout=2) as response:
                    capabilities = json.load(response)
                    if capabilities.get("protocol"):
                        return {"artifacts": [str(unit), str(pointer)], "url": url, "native_protocol": capabilities["protocol"], "model": capabilities.get("model")}
            except (OSError, ValueError):
                pass
            time.sleep(0.5)
        raise RuntimeError("原生服务部署未就绪；查看 journalctl --user -u memt-server.service")

    def run(self, check_only=False):
        if not check_only:
            self.report.update(accuracy_before=None, accuracy_after=None)
            self.report.pop("public_score_improved", None)
        self.stage("environment", self.environment)
        if not check_only:
            self.stage("data", self.data)
            self.stage("prepare_model", self.prepare_model, cache=True)
        readiness = self.stage("readiness", self.readiness)
        if check_only:
            self.report["status"] = "ready" if not readiness["judge_pending"] else "ready_except_judge"
        else:
            signature = {"provenance": sha256(self.output / "provenance.json"), "data": sha256(self.output / "data-manifest.json"),
                         "initial_checkpoint": checkpoint_digest(self.config["initial_checkpoint"])}
            self.stage("before", lambda: self.inference("before", self.config["initial_checkpoint"]), cache=True, signature=signature)
            self.stage("train", self.train, cache=True, signature=signature)
            signature = dict(signature, trained_checkpoint=checkpoint_digest(self.config["trained_checkpoint"]))
            self.stage("after", lambda: self.inference("after", self.config["trained_checkpoint"]), cache=True, signature=signature)
            active = subprocess.run(["systemctl", "--user", "is-active", "--quiet", "memt-server.service"], check=False).returncode == 0
            self.stage("deploy", self.deploy, cache=active, signature=signature)
            self.stage("auxiliary", self.auxiliary, cache=True, signature=signature)
            if (self.output / "auxiliary-comparison.json").exists():
                self.report["auxiliary_metrics"] = read_json(self.output / "auxiliary-comparison.json")
            judge_path = self.config["evaluation"].get("judge_env_file")
            score_signature = {"responses": {phase: sha256(self.output / phase / "responses.json") for phase in ("before", "after")},
                               "judge_config": sha256(judge_path) if judge_path and Path(judge_path).is_file() else None,
                               "scoring_wrapper": sha256(PACKAGE / "evaluation/score_locomo.py")}
            benchmark = get_benchmark(self.config)
            score_signature["scoring_wrapper"] = sha256(PACKAGE / "evaluation" / benchmark.scoring_script)
            score_signature["public_sources"] = {relative: sha256(Path(self.config["eval_repo"]) / relative) for relative in benchmark.public_sources}
            if benchmark.requires_judge:
                from memt_stack.training.evaluation.judge import fingerprint
                score_signature["ollama_judge"] = dict(fingerprint(self.config), implementation=sha256(PACKAGE / "evaluation/judge.py"))
            self.stage("score", self.score, cache=True, signature=score_signature)
            comparison = read_json(self.output / "comparison.json")
            publish_judge_result(self.report, comparison)
            self.report["status"] = "complete" if self.report["score_valid"] else "complete_unqualified_judge"
        self.save()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/personamem_v2.json")
    parser.add_argument("--run-root", type=Path)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--check", action="store_true", help="Check requirements without training or publishing a report")
    actions.add_argument("--prepare-data", action="store_true", help="Download/validate configured data without loading a model")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="Override a configured parameter; repeat as needed")
    args = parser.parse_args(argv)
    config = load_config(args.config, args.set)
    root = Path(args.run_root or config["run_root"])
    config["run_root"] = str(root)
    root.mkdir(parents=True, exist_ok=True)
    if args.prepare_data:
        benchmark = get_benchmark(config)
        manifest = benchmark.prepare()
        path = benchmark.root / "prepared-manifest.json"
        dump(path, manifest)
        print(f"[数据就绪] {benchmark.name}；清单：{path}")
        return 0
    if args.check:
        try:
            with tempfile.TemporaryDirectory(prefix=".check-", dir=root) as temporary:
                flow = Flow(config, run_root=temporary)
                flow.run(check_only=True)
            print("[检查通过] 环境、数据和配置已就绪")
            return 0
        except (Blocked, OSError, ValueError) as exc:
            print(f"[缺少条件] {exc}", file=sys.stderr)
            return 2
    lock_path = root / ".lock"
    with lock_path.open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("同一 run_root 已有流程在运行")
        flow = Flow(config, args.run_root)
        try:
            flow.run(args.check)
        except Blocked as exc:
            print(f"[缺少条件]\n{exc}\n统一报告：{flow.root / 'report.json'}", file=sys.stderr)
            return 2
        except Exception as exc:
            print(f"[失败] {exc}\n统一报告：{flow.root / 'report.json'}", file=sys.stderr)
            return 1
    print(f"[完成] 状态={flow.report['status']}；报告：{flow.root / 'report.json'}")
    if flow.report["status"] == "complete_unqualified_judge":
        print("本地 judge 未通过基本判别自检；原始判分已保存，但未作为有效准确率发布。", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
