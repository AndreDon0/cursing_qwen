#!/usr/bin/env bash
# Standalone Linux x86_64 archives. No system install or container engine needed.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .monitor
install_archive() {
  local name=$1 sha=$2 url=$3
  local archive=.monitor/$name.tar.gz
  if [[ ! -f $archive ]]; then
    curl -fsSL --retry 2 --max-filesize 500000000 -o "$archive.part" "$url"
    mv "$archive.part" "$archive"
  fi
  echo "$sha  $archive" | sha256sum -c -
  mkdir -p ".monitor/$name"
  tar -xzf "$archive" --no-same-owner --strip-components=1 -C ".monitor/$name"
}
install_archive prometheus 69b8fa6c5edd912da5f5ad1d8a89520c325cd859a0838b30bf98621e593dac89 \
  https://github.com/prometheus/prometheus/releases/download/v3.13.7/prometheus-3.13.7.linux-amd64.tar.gz
install_archive grafana 536489fe267a1679697abd4b389223e0ed3a58a94837590ca4cf422ffe8c8d23 \
  https://dl.grafana.com/grafana/release/13.4.0/grafana_13.4.0_47910217634_linux_amd64.tar.gz
