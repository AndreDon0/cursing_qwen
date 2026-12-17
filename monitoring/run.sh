#!/usr/bin/env bash
# Keep both children attached to this foreground process. Ctrl+C stops the stack.
set -euo pipefail
cd "$(dirname "$0")/.."
base="$PWD/.monitor"
export CURSING_DASHBOARDS="$PWD/monitoring/dashboards"
export GF_PATHS_DATA="$base/state" GF_PATHS_LOGS="$base/logs" GF_PATHS_PLUGINS="$base/plugins"
export GF_PATHS_PROVISIONING="$PWD/monitoring/provisioning"
mkdir -p "$base"/{logs,state,plugins,tsdb}
mkdir -p "$GF_PATHS_PROVISIONING"/{access-control,alerting,plugins}
if [[ ! -x "$base/grafana/bin/grafana" || ! -x "$base/prometheus/prometheus" ]]; then
  echo 'Run bash monitoring/install.sh first' >&2
  exit 1
fi
"$base/prometheus/promtool" check config monitoring/prometheus.yml
"$base/prometheus/prometheus" --config.file=monitoring/prometheus.yml \
  --web.listen-address=127.0.0.1:19091 --storage.tsdb.path="$base/tsdb" \
  --storage.tsdb.retention.time=365d >"$base/logs/prometheus.log" 2>&1 &
prom=$!
"$base/grafana/bin/grafana" server --homepath "$base/grafana" --config "$PWD/monitoring/grafana.ini" \
  >"$base/logs/grafana.log" 2>&1 &
graf=$!
trap 'kill "$graf" "$prom" 2>/dev/null || true; wait || true' EXIT
trap 'exit 0' INT TERM
echo 'Grafana: http://127.0.0.1:13021/d/dota-ru/training'
wait -n "$graf" "$prom"
