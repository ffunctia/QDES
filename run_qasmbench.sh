#!/bin/bash
# QASMBench: fidelity against Qiskit Aer, then run time and memory of ml, none, rule and SV-GF.
# usage: bash run_qasmbench.sh <QASMBench_dir>
# Writes only logs/qasmbench_*; a restart continues with the runs that are still missing.

set -e

QASM_DIR="$(cd "${1:?usage: bash run_qasmbench.sh <QASMBench_dir>}" && pwd)"
MIN_QUBITS="${MIN_QUBITS:-16}"                     # smallest circuit in the run-time benchmark
MAX_FIDELITY_QUBITS="${MAX_FIDELITY_QUBITS:-23}"   # largest circuit in the fidelity test
SEED=42

cd "$(dirname "${BASH_SOURCE[0]}")"
PYTHON_BIN="${PYTHON_BIN:-python3}"
export PYTHONPATH="$PWD/src:$PWD/tests"
export QDES_MODEL_PATH="${QDES_MODEL_PATH:-$PWD/model_files/entanglement_model.onnx}"
[ -f "$QDES_MODEL_PATH" ] || { echo "ERROR: model not found: $QDES_MODEL_PATH" >&2; exit 1; }

mkdir -p logs
OUT=logs/qasmbench_results.csv
FID=logs/qasmbench_fidelity.log
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

$PYTHON_BIN tests/qasmbench.py prepare "$QASM_DIR" "$WORK"

if ! grep -q '^SUMMARY' "$FID" 2>/dev/null; then
    echo "Fidelity test..."
    $PYTHON_BIN tests/qasmbench.py fidelity "$WORK" "$MAX_FIDELITY_QUBITS" > "$FID"
fi
tail -n 1 "$FID"

[ -f "$OUT" ] || echo "circuit,n_qubits,n_gates,n_measurements,mode,speed_s,memory_MB,avg_BSI,max_BSI,infer_calls,infer_time_s,verify_calls,verify_time_s,splits,split_err_sum,split_err_bound,model_MB,model_load_rss_MB" > "$OUT"
while read -r name n gates meas; do
    [ "$n" -ge "$MIN_QUBITS" ] || continue
    for mode in ml none rule sv_gf; do
        grep -q "^$name,$n,$gates,$meas,$mode," "$OUT" && continue
        echo "$(date +%H:%M:%S) $name ($n qubits, $gates gates) $mode"
        if [ "$mode" = sv_gf ]; then
            res="$($PYTHON_BIN tests/run_sv_gf.py "$WORK/$name.pkl" "$n" "$SEED" < /dev/null)" && res="$res,,,,,,,,,,," || res=""
        else
            res="$($PYTHON_BIN tests/run_qdes.py "$WORK/$name.pkl" "$n" "$mode" "$SEED" < /dev/null)" || res=""
        fi
        if [ -n "$res" ]; then echo "$name,$n,$gates,$meas,$mode,$res" >> "$OUT"; else echo "ERROR: $name $mode" >&2; fi
    done
done < "$WORK/manifest.txt"
echo "Completed: $OUT"
