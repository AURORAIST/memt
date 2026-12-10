#!/usr/bin/env bash
# Start, stop and inspect a local MemT dev server with the validated
# MemT-Qwen3.5-0.8B configuration (port 30362 by default).
#
# Usage:
#   scripts/dev-up.sh [start|stop|restart|status|logs]
#
# Everything is overridable from the environment, e.g.:
#   DEV_PORT=30400 DEV_GPUS=1 make dev-up
#   DEV_MODEL=/models/MemT-Qwen2-0.5B-Initial DEV_STATE_DIR=/tmp/memt-qwen2 make dev-up
#
# The state directory is never deleted by this script: snapshots, KV copies and
# continuation sidecars are the durable session state.
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
action=${1:-start}

host=${DEV_HOST:-127.0.0.1}
port=${DEV_PORT:-30362}
state_dir=${DEV_STATE_DIR:-/tmp/memt-dev-state}
pidfile="$state_dir/dev-server.pid"
logfile="$state_dir/logs/dev-server.log"
model_root=${MEMT_MODEL_ROOT:-"$root/../models"}
model=${DEV_MODEL:-"$model_root/MemT-Qwen3.5-0.8B-Initial"}

if [[ -n ${DEV_VENV:-} ]]; then
	venv=$DEV_VENV
elif [[ -x "$root/../.venv-memt/bin/python" ]]; then
	venv="$root/../.venv-memt"
elif [[ -x "$root/.venv/bin/python" ]]; then
	venv="$root/.venv"
else
	echo "no virtualenv found; set DEV_VENV or run 'make install'" >&2
	exit 1
fi
python="$venv/bin/python"
pythonpath="$root/src:$root/../.sglang-native-e28-hicache-graphs/patched/python"
if [[ -n ${PYTHONPATH:-} ]]; then
	pythonpath="$pythonpath:$PYTHONPATH"
fi

health_code() {
	curl -s -o /dev/null -w '%{http_code}' --max-time 2 \
		"http://$host:$port/health" 2>/dev/null || true
}

port_ready() {
	[[ $(health_code) == 200 ]] &&
		curl -sf --max-time 2 "http://$host:$port/memt/capabilities" >/dev/null 2>&1
}

running_pid() {
	[[ -f $pidfile ]] || return 1
	local pid
	pid=$(cat "$pidfile" 2>/dev/null || true)
	[[ -n $pid ]] && kill -0 "$pid" 2>/dev/null || return 1
	printf '%s' "$pid"
}

start() {
	local pid
	if pid=$(running_pid); then
		echo "already running: pid $pid on $host:$port"
		return 0
	fi
	if [[ $(health_code) == 200 ]]; then
		echo "port $port is already serving; refusing to start a second server" >&2
		echo "stop the existing process or set DEV_PORT to another port" >&2
		return 1
	fi
	[[ -f $model/config.json ]] || {
		echo "model checkpoint not found: $model" >&2
		echo "set DEV_MODEL or MEMT_MODEL_ROOT" >&2
		return 1
	}
	mkdir -p "$state_dir/logs"
	rm -f "$pidfile"

	local args=(
		-m memt_stack.inference.launch
		--model-path "$model"
		--state-layout paged
		--host "$host"
		--port "$port"
		--state-directory "$state_dir"
		--tp-size 1
		--ep 1
		--dp-size 1
		--max-sessions-per-rank "${DEV_MAX_SESSIONS:-4}"
		--max-inflight-commits-per-rank "${DEV_COMMITS:-2}"
		--min-kv-tokens "${DEV_MIN_KV_TOKENS:-2048}"
		--max-total-tokens "${DEV_MAX_TOTAL_TOKENS:-65536}"
		--max-running-requests "${DEV_MAX_RUNNING:-5}"
		--max-prefill-tokens "${DEV_MAX_PREFILL:-4096}"
		--context-length "${DEV_CONTEXT:-8192}"
		--mem-fraction-static "${DEV_MEM_FRACTION:-0.3}"
		--random-seed "${DEV_SEED:-42}"
		--dtype bfloat16
		--attention-backend triton
		--sampling-backend pytorch
		--linear-attn-backend triton
		--mamba-ssm-dtype float32
		--moe-runner-backend triton
		--disable-custom-all-reduce
		--stream-interval 1
		--enable-streaming-session
	)
	if [[ -n ${DEV_EXTRA_ARGS:-} ]]; then
		read -r -a extra <<<"$DEV_EXTRA_ARGS"
		args+=("${extra[@]}")
	fi

	export LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
	export PYTHONPATH="$pythonpath"
	export CUDA_VISIBLE_DEVICES="${DEV_GPUS:-0}"
	export MEMT_NO_AUTOTUNE=1
	export TRANSFORMERS_NO_FLASH_ATTENTION=1
	export HF_HUB_OFFLINE=1
	if [[ -n ${DEV_STATE_BACKEND:-} ]]; then
		export MEMT_STATE_BACKEND="$DEV_STATE_BACKEND"
	fi

	echo "starting MemT dev server: model=$model port=$port state=$state_dir"
	# A new session keeps the server alive after the invoking shell exits. The
	# wrapper writes its own pid (it execs Python in place), so this also works
	# on hosts where setsid forks and $! is only a short-lived parent.
	setsid bash -c 'echo $$ >"$1"; shift; exec "$@"' _ "$pidfile" "$python" "${args[@]}" \
		>>"$logfile" 2>&1 </dev/null &
	for _ in $(seq 1 50); do
		[[ -s $pidfile ]] && break
		sleep 0.1
	done
	if [[ ! -s $pidfile ]]; then
		echo "server did not record its pid; last log lines:" >&2
		tail -n 30 "$logfile" >&2 || true
		return 1
	fi
	pid=$(cat "$pidfile")

	local deadline=$((SECONDS + ${DEV_START_TIMEOUT:-300}))
	while ((SECONDS < deadline)); do
		if ! kill -0 "$pid" 2>/dev/null; then
			rm -f "$pidfile"
			echo "server exited during startup; last log lines:" >&2
			tail -n 30 "$logfile" >&2 || true
			return 1
		fi
		if port_ready; then
			echo "ready: pid $pid, $host:$port, log $logfile"
			return 0
		fi
		sleep 2
	done
	echo "server did not become healthy within ${DEV_START_TIMEOUT:-300}s" >&2
	tail -n 30 "$logfile" >&2 || true
	return 1
}

stop() {
	local pid
	if ! pid=$(running_pid); then
		rm -f "$pidfile"
		echo "not running"
		return 0
	fi
	echo "stopping pid $pid"
	kill -TERM "$pid" 2>/dev/null || true
	local deadline=$((SECONDS + ${DEV_STOP_TIMEOUT:-60}))
	while ((SECONDS < deadline)); do
		kill -0 "$pid" 2>/dev/null || break
		sleep 1
	done
	if kill -0 "$pid" 2>/dev/null; then
		echo "forcing pid $pid" >&2
		kill -KILL "$pid" 2>/dev/null || true
	fi
	rm -f "$pidfile"
	echo "stopped"
}

status() {
	local pid
	if pid=$(running_pid); then
		echo "running: pid $pid on $host:$port"
	else
		rm -f "$pidfile"
		if [[ $(health_code) == 200 ]]; then
			echo "port $port is serving, but no dev-up pidfile ($pidfile)"
			return 0
		fi
		echo "stopped"
		return 0
	fi
	if port_ready; then
		echo "healthy: http://$host:$port"
		curl -s --max-time 2 "http://$host:$port/memt/capabilities"
		echo
	else
		echo "process exists but the health check is not ready"
	fi
	echo "state: $state_dir"
	echo "log:   $logfile"
}

logs() {
	[[ -f $logfile ]] || {
		echo "no log yet: $logfile" >&2
		return 1
	}
	tail -n "${DEV_LOG_LINES:-80}" "$logfile"
}

case $action in
start) start ;;
stop) stop ;;
restart)
	stop
	start
	;;
status) status ;;
logs) logs ;;
*)
	echo "usage: $0 [start|stop|restart|status|logs]" >&2
	exit 2
	;;
esac
