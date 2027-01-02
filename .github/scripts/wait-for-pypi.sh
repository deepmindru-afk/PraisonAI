#!/usr/bin/env bash
# Wait until pip and uv can install a release:
#   wait-for-pypi.sh <distribution> <version>
set -euo pipefail

package="${1:?expected a PyPI distribution name}"
version="${2:?expected a version}"
max_wait=600
interval=30
start=$(date +%s)

while true; do
  # Installers read the simple index, which can lag the JSON API.
  if curl -fsSL --max-time 30 "https://pypi.org/pypi/${package}/${version}/json" >/dev/null &&
     curl -fsSL --max-time 30 -H "Accept: application/vnd.pypi.simple.v1+json" "https://pypi.org/simple/${package}/" |
       jq -e --arg v "$version" '.versions | index($v)' >/dev/null; then
    echo "✅ ${package}==${version} is available on PyPI"
    exit 0
  fi
  elapsed=$(( $(date +%s) - start ))
  if [ "$elapsed" -ge "$max_wait" ]; then
    echo "❌ Timeout waiting for ${package}==${version} on PyPI"
    exit 1
  fi
  echo "⏳ Waiting for ${package}==${version} ($(( max_wait - elapsed ))s remaining...)"
  sleep "$interval"
done
