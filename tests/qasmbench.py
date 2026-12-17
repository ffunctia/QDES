# QASMBench circuits for run_qasmbench.sh.
#   prepare  <qasmbench_dir> <work_dir>   convert the circuits to the .pkl format of run_qdes.py / run_sv_gf.py
#   fidelity <work_dir> <max_qubits>      compare the final states with Qiskit Aer
# Selection (fixed before the run): original (not transpiled) circuits with 2-28 qubits and at most
# 1000 gates, without reset and classically controlled gates. Final measurements are replaced by
# the sampling step of the benchmark; intermediate measurements are kept.
import glob
import os
import pickle
import re
import sys
import numpy as np
from qiskit import qasm2, transpile

from qdes.constants import MAX_QUBITS

MAX_GATES = 1000
BASIS = ["x", "y", "z", "h", "s", "sdg", "t", "tdg", "sx", "cx", "cz", "swap", "rx", "ry", "rz", "p", "u3",
         "cp", "crx", "cry", "crz", "rxx", "ryy", "rzz"]

def load(path):
    qc = qasm2.load(path, custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS)
    qc = transpile(qc, basis_gates=BASIS, optimization_level=0)
    ops = qc.count_ops()
    # Qiskit 1.x stores classical control as a gate condition, Qiskit 2.x as if_else.
    if "reset" in ops or "if_else" in ops or any(getattr(i.operation, "condition", None) for i in qc.data):
        raise ValueError("reset or classical control")
    qc.remove_final_measurements()
    plan = []
    for inst in qc.data:
        name, qubits = inst.operation.name, [qc.find_bit(q).index for q in inst.qubits]
        if name == "measure":
            plan.append(("MEASURE", qubits[0]))
        elif name not in ("barrier", "id"):
            plan.append(("GATE", name.upper(), tuple(float(p) for p in inst.operation.params), qubits))
    gates = sum(step[0] == "GATE" for step in plan)
    if not 0 < gates <= MAX_GATES:
        raise ValueError(f"{gates} gates")
    return qc, plan, gates

def prepare(qasm_dir, work_dir):
    rows = []
    for path in glob.glob(os.path.join(qasm_dir, "*", "*", "*_n*.qasm")):
        name = os.path.basename(path)[:-5]
        m = re.fullmatch(r".+_n(\d+)", name)
        if not m or not 2 <= int(m[1]) <= MAX_QUBITS:
            continue
        try:
            if os.path.getsize(path) > 500_000:
                raise ValueError("more than 1000 gates")
            qc, plan, gates = load(path)
        except Exception as e:
            print(f"skipped {name}: {str(e).splitlines()[0][:100]}", file=sys.stderr)
            continue
        with open(os.path.join(work_dir, name + ".pkl"), "wb") as f:
            pickle.dump(plan, f)
        with open(os.path.join(work_dir, name + ".qc"), "wb") as f:
            pickle.dump(qc, f)
        rows.append((qc.num_qubits, name, gates, len(plan) - gates))
    with open(os.path.join(work_dir, "manifest.txt"), "w") as f:
        for n, name, gates, n_meas in sorted(rows):
            f.write(f"{name} {n} {gates} {n_meas}\n")
    print(f"{len(rows)} circuits selected", file=sys.stderr)

def fidelity(work_dir, max_qubits):
    from qiskit_aer import AerSimulator
    from qdes.gates import make_gate
    from qdes.simulator import QuantumSystem
    from qdes.sv_simulator_gf import StateVectorQuantumSystem
    from uni_test import compute_fidelity, reconstruct_full_statevector
    worst, n_tests = {}, 0
    for line in open(os.path.join(work_dir, "manifest.txt")):
        name, n, gates, n_meas = line.split()
        n = int(n)
        if n > max_qubits or int(n_meas):
            continue
        plan = pickle.load(open(os.path.join(work_dir, name + ".pkl"), "rb"))
        qc = pickle.load(open(os.path.join(work_dir, name + ".qc"), "rb"))
        # Aer runs the circuit read by Qiskit, so the conversion is checked as well.
        qc.save_statevector()
        ref = np.asarray(AerSimulator(method="statevector").run(qc).result().get_statevector())
        ref = ref.reshape([2] * n).transpose(range(n - 1, -1, -1)).ravel()  # little- to big-endian
        infid, bound = {}, 0.0
        for mode in ("ml", "none", "rule", "SV-GF"):
            if mode == "SV-GF":
                sv = StateVectorQuantumSystem(n)
                for _, op, params, targets in plan:
                    sv.apply(make_gate(op, *params), targets)
                state = sv.full_state()[0]
            else:
                qs = QuantumSystem(n, resplit_mode=mode)
                for _, op, params, targets in plan:
                    qs.apply(op, targets, *params)
                state = reconstruct_full_statevector(qs, n)
                bound = max(bound, qs.split_error_bound())
            infid[mode] = abs(1.0 - compute_fidelity(state / np.linalg.norm(state), ref))
            worst[mode] = max(worst.get(mode, 0.0), infid[mode])
        n_tests += 1
        print(f"{name} qubits={n} gates={gates} " + " ".join(f"{k}:|1-F|={v:.2e}" for k, v in infid.items())
              + f" split_err_bound={bound:.2e}", flush=True)
    print(f"SUMMARY circuits={n_tests} " + " ".join(f"{k}:max|1-F|={v:.3e}" for k, v in worst.items()))

if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare(sys.argv[2], sys.argv[3])
    else:
        fidelity(sys.argv[2], int(sys.argv[3]))
