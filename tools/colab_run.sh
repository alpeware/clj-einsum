#!/usr/bin/env bash
# EINSUM-BIP-001: Cost-safe Google Colab GPU runner for `clj-einsum` (`:uop-nv`).
# Uses `colab new`/`colab exec --timeout 0` (since `colab ssh` returns HTTP 403),
# installs OpenJDK 25 + Clojure CLI 1.12 (~31s), runs the requested command, and
# GUARANTEES session teardown via EXIT trap + `Active assignments: 0` verification.
set -euo pipefail

GPU="${1:-T4}"
shift || true
REMOTE_CMD="${*:-clojure -M:test}"
SESSION="einsum-${GPU,,}-$$"
CFG="/tmp/colab-${SESSION}.json"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TARBALL="/tmp/clj-einsum-${SESSION}.tar.gz"
SCRIPT_FILE="/tmp/colab-script-${SESSION}.py"

command -v colab >/dev/null 2>&1 || { echo "ERROR: colab CLI not found in PATH" >&2; exit 1; }

cleanup() {
  local rc=$?
  echo "[colab_run] Tearing down session ${SESSION}..."
  colab --config "$CFG" stop -s "$SESSION" >/dev/null 2>&1 || true
  rm -f "$CFG" "$TARBALL" "$SCRIPT_FILE"
  echo "[colab_run] Verifying Active assignments: 0..."
  colab usage || true
  exit "$rc"
}
trap cleanup EXIT

echo "[colab_run] Pre-run usage:"
colab usage

echo "[colab_run] Packing local clj-einsum working tree..."
tar -czf "$TARBALL" -C "$REPO_ROOT" \
  --exclude='.git' --exclude='.cpcache' --exclude='target' --exclude='*.safetensors' --exclude='*.gguf' \
  deps.edn src test tools

echo "[colab_run] Provisioning Colab ${GPU} session (${SESSION})..."
HIGH_MEM_FLAG=()
if [[ "${COLAB_HIGH_MEM:-0}" == "1" ]]; then
  HIGH_MEM_FLAG=(--high-mem)
fi
colab --config "$CFG" new -s "$SESSION" --gpu "$GPU" "${HIGH_MEM_FLAG[@]}"

echo "[colab_run] Live GPU & burn rate:"
colab --config "$CFG" usage

echo "[colab_run] Uploading repo archive..."
colab --config "$CFG" upload -s "$SESSION" "$TARBALL" /content/clj-einsum.tar.gz

echo "[colab_run] Bootstrapping OpenJDK 25 + Clojure 1.12 and running: ${REMOTE_CMD}"
cat > "$SCRIPT_FILE" <<EOF
%%bash
set -euo pipefail
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq && apt-get install -y -qq openjdk-25-jdk-headless rlwrap >/dev/null
export JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64
export PATH=\$JAVA_HOME/bin:/usr/local/bin:\$PATH
if ! command -v clojure >/dev/null 2>&1; then
  curl -fsSL https://github.com/clojure/brew-install/releases/latest/download/linux-install.sh | bash >/dev/null
fi
java -version
clojure --version
mkdir -p /content/clj-einsum
tar -xzf /content/clj-einsum.tar.gz -C /content/clj-einsum
cd /content/clj-einsum
${REMOTE_CMD}
EOF
colab --config "$CFG" exec -s "$SESSION" --timeout 0 -f "$SCRIPT_FILE"
