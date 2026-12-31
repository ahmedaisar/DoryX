#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${1:-.cache/models/Dory2.0-4B-Q4_K_M.gguf}"
REPORT_PATH="${2:-dory2-q4km-inspection.txt}"
MODEL_URL="https://huggingface.co/ai-laboratories/Dory2.0-4B-GGUF/resolve/main/Dory2.0-4B-Q4_K_M.gguf"
EXPECTED_SHA256="33983d7eaee7fb9617af05f98b6cad81e636153d6cb4bd12c90c115f014ddd99"

mkdir -p "$(dirname "$MODEL_PATH")" "$(dirname "$REPORT_PATH")"

if [[ ! -f "$MODEL_PATH" ]]; then
  echo "Downloading Dory2.0 Q4_K_M checkpoint (approximately 2.69 GB)..."
  curl --fail --location --retry 3 --retry-delay 2 --output "$MODEL_PATH" "$MODEL_URL"
fi

echo "$EXPECTED_SHA256  $MODEL_PATH" | sha256sum --check --status || {
  echo "Checkpoint SHA-256 mismatch: refusing to inspect unverified model." >&2
  exit 1
}

echo "Checkpoint SHA-256 verified."
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DDORYX_BUILD_TESTS=ON
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure
./build/doryx-gguf-inspect --dory2 --decode-samples --matvec-smoke "$MODEL_PATH" | tee "$REPORT_PATH"
echo "Inspection report written to $REPORT_PATH"
