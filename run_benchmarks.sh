#!/bin/bash
# Ablation / cost benchmark: ML-QDES (ml), ML disabled (none), interaction-graph rule (rule), SV-GF.
# usage: bash run_benchmarks.sh [TESTS_PER_QUBIT]
# RUN_SV_GF=0 skips the slow SV-GF runs and keeps the SV-GF columns already stored in
# final_performance_results.csv (the circuits are identical for the same TESTS_PER_QUBIT).

set -e

TESTS_PER_QUBIT="${1:-25}"
RUN_SV_GF="${RUN_SV_GF:-1}"
MODES=(ml none rule)
echo "Tests per qubit: $TESTS_PER_QUBIT"

APP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$APP_ROOT"
WORK_DIR="${APP_ROOT}/temp/circuits"
mkdir -p "$WORK_DIR"
TMP_DIR="${APP_ROOT}/temp/benchmarks"
mkdir -p "$TMP_DIR"

PYTHON_BIN="${PYTHON_BIN:-${PYTHON:-python3}}"
export QDES_MODEL_PATH="${QDES_MODEL_PATH:-${APP_ROOT}/model_files/entanglement_model.onnx}"

# Environment / software revision
{
    echo "date: $(date -Iseconds)"
    echo "git: $(git rev-parse HEAD 2>/dev/null)$(git diff --quiet 2>/dev/null || echo ' (dirty)')"
    echo "cpu: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs)"
    echo "cores/threads: $(lscpu -p=core 2>/dev/null | grep -v '^#' | sort -u | wc -l)/$(nproc)"
    echo "ram: $(free -h | awk '/^Mem:/{print $2}')"
    echo "OMP_NUM_THREADS: ${OMP_NUM_THREADS:-unset}"
    echo "gcc: $(gcc -dumpfullversion 2>/dev/null)"
    $PYTHON_BIN -c "import sys, numpy, onnxruntime; print('python:', sys.version.split()[0]); print('numpy:', numpy.__version__); print('onnxruntime:', onnxruntime.__version__)"
    [ -f "$QDES_MODEL_PATH" ] && echo "model: $QDES_MODEL_PATH sha256=$(sha256sum "$QDES_MODEL_PATH" | cut -d' ' -f1)" || echo "model: MISSING ($QDES_MODEL_PATH)"
} > benchmark_environment.txt
cat benchmark_environment.txt

QDES_COLS="speed_s,memory_MB,avg_BSI,max_BSI,infer_calls,infer_time_s,verify_calls,verify_time_s,splits,split_err_sum,split_err_bound,model_MB,model_load_rss_MB"
echo "Test_no,n_qubits,n_gates,avg_gate_distance,n_multi_gates,max_depth,n_measurements" > "$TMP_DIR/temp_circuits.csv"
CSV_FILES=("$TMP_DIR/temp_circuits.csv")
for mode in "${MODES[@]}"; do
    echo "$QDES_COLS" | sed "s/\([^,]*\)/QDES_${mode}_\1/g" > "$TMP_DIR/temp_qdes_${mode}.csv"
    CSV_FILES+=("$TMP_DIR/temp_qdes_${mode}.csv")
done
if [ "$RUN_SV_GF" = "1" ]; then
    echo "SV_speed_s,SV_memory_MB" > "$TMP_DIR/temp_sv.csv"
    CSV_FILES+=("$TMP_DIR/temp_sv.csv")
fi
if [ "$RUN_SV_GF" = "0" ] && head -n 1 final_performance_results.csv 2>/dev/null | grep -q ',SV_speed_s,SV_memory_MB$'; then
    if [ "$(wc -l < final_performance_results.csv)" -eq $((4 * TESTS_PER_QUBIT + 1)) ]; then
        echo "SV-GF: keeping the stored results"
        awk -F, -v OFS=, '{print $(NF-1), $NF}' final_performance_results.csv > "$TMP_DIR/temp_sv.csv"
        CSV_FILES+=("$TMP_DIR/temp_sv.csv")
    fi
fi
NAN_QDES=$(echo "$QDES_COLS" | sed 's/[^,]*/nan/g')

QUBIT_CONFIGS=(16 20 24 28)
test_no=1

echo "Tests Producing..."
for n_qubits in "${QUBIT_CONFIGS[@]}"; do
    for (( t=1; t<=TESTS_PER_QUBIT; t++ )); do
        formatted_test_no=$(printf "%03d" "$test_no")
        pkl_file="$WORK_DIR/test_${formatted_test_no}_${n_qubits}q.pkl"
        branch_seed=$((1000 + test_no))

        echo "Circuit Producing: Test ${formatted_test_no} (${n_qubits} Qubit)"

        circuit_line=$($PYTHON_BIN tests/controller.py "$test_no" "$n_qubits" "$WORK_DIR")
        echo "$circuit_line" >> "$TMP_DIR/temp_circuits.csv"

        n_gates=$(echo "$circuit_line" | cut -d',' -f3)
        echo "Running: Test ${formatted_test_no} (${n_qubits} Qubit, ${n_gates} Gates)"

        for mode in "${MODES[@]}"; do
            if ! $PYTHON_BIN tests/run_qdes.py "$pkl_file" "$n_qubits" "$mode" "$branch_seed" >> "$TMP_DIR/temp_qdes_${mode}.csv"; then
                echo "ERROR: run_qdes.py ($mode) failed for Test ${formatted_test_no} (${n_qubits} Qubit)" >&2
                echo "$NAN_QDES" >> "$TMP_DIR/temp_qdes_${mode}.csv"
            fi
        done

        if [ "$RUN_SV_GF" = "1" ]; then
            if ! $PYTHON_BIN tests/run_sv_gf.py "$pkl_file" "$n_qubits" "$branch_seed" >> "$TMP_DIR/temp_sv.csv"; then
                echo "ERROR: run_sv_gf.py failed for Test ${formatted_test_no} (${n_qubits} Qubit)" >&2
                echo "nan,nan" >> "$TMP_DIR/temp_sv.csv"
            fi
        fi

        rm -f "$pkl_file"

        test_no=$((test_no + 1))
    done
done

paste -d ',' "${CSV_FILES[@]}" > final_performance_results.csv
rm -f "${CSV_FILES[@]}"
rmdir "$TMP_DIR" 2>/dev/null || true
rm -rf "$WORK_DIR"

echo "Completed: 'final_performance_results.csv' (environment: 'benchmark_environment.txt')"
