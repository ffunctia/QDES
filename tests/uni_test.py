import argparse
import random
import numpy as np
from qdes.constants import (
    MAX_QUBITS,
    TEST_FIDELITY_TOL,
    CALCULATE_STEPS,
    DEFAULT_TEST_SEED,
    CPP_ENTANGLED_TOL,
)
from qdes.simulator import QuantumSystem, _get_inference
from qdes.sv_simulator import StateVectorQuantumSystem
from qdes.sv_simulator_gf import StateVectorQuantumSystem as StateVectorGF
from qdes.utils_cside import measure_probability
from qdes.utils_pyside import generate_circuit, make_gate, find_true_blocks_cpp
#+
def compute_fidelity(sv_custom, sv_ref):
    inner_product = np.vdot(sv_ref, sv_custom)
    return float(np.abs(inner_product) ** 2)

#+
def reconstruct_full_statevector(qs, n_qubits):
    sv, qubits_order = qs.full_state()
    
    tensor = sv.reshape([2] * len(qubits_order))
    perm = [qubits_order.index(i) for i in range(n_qubits)]
    tensor = np.transpose(tensor, perm)
    
    return tensor.flatten()

def run_interleaved_sim(actions, n_qubits, mode, split_tol):
    # Outcome probabilities are compared before every measurement; the branch is
    # drawn from the reference probability and applied to both simulators.
    qs = QuantumSystem(n_qubits, resplit_mode=mode, split_tol=split_tol)
    qs_ref = StateVectorQuantumSystem(n_qubits)
    max_dp = 0.0
    for action in actions:
        if action[0] == 'GATE':
            _, op_name, params, targets = action
            qs.apply(op_name, targets, *params)
            qs_ref.apply(make_gate(op_name, *params), targets)
        elif action[0] == 'MEASURE':
            _, q = action
            p_ref = measure_probability(qs_ref.state, q)
            max_dp = max(max_dp, abs(qs.prob_one(q) - p_ref))
            r = int(np.random.random() < p_ref)
            qs.measure(q, outcome=r)
            qs_ref.measure(q, outcome=r)
    return qs, qs_ref.state, max_dp

#+
def classify_groups(custom, ref):
    # exact: same qubit sets; coarse: every reference block lies inside one custom group (safe);
    # wrong: a truly entangled block was split.
    if custom == ref:
        return "exact"
    if all(any(set(b) <= set(g) for g in custom) for b in ref):
        return "coarse"
    return "wrong"

#+
def run_test(n_tests, n_qubits=MAX_QUBITS // 2, seed=DEFAULT_TEST_SEED, mode="ml",
             split_tol=CPP_ENTANGLED_TOL, tol=TEST_FIDELITY_TOL):
    random.seed(seed)
    np.random.seed(seed)
    inf = _get_inference() if mode == "ml" else None
    classes = {"exact": 0, "coarse": 0, "wrong": 0}
    n_fid_ok, max_dp_all, max_infid, max_bound = 0, 0.0, 0.0, 0.0
    tp = fp = fn = 0

    print(f"Running interleaved tests: n={n_qubits}, mode={mode}, split_tol={split_tol:g}, seed={seed}")
    for t in range(n_tests):
        steps = generate_circuit(n_qubits, random.randint(n_qubits, CALCULATE_STEPS(n_qubits)))
        qs, sv_ref, max_dp = run_interleaved_sim(steps, n_qubits, mode, split_tol)

        sv_custom = reconstruct_full_statevector(qs, n_qubits)
        fidelity = compute_fidelity(sv_custom / np.linalg.norm(sv_custom), sv_ref)
        ok_fid = abs(1.0 - fidelity) < tol
        ref_blocks = find_true_blocks_cpp(sv_ref.copy(), n_qubits)
        cls = classify_groups(qs.custom_groups(), sorted(ref_blocks))

        n_fid_ok += ok_fid
        classes[cls] += 1
        max_dp_all = max(max_dp_all, max_dp)
        max_infid = max(max_infid, abs(1.0 - fidelity))
        max_bound = max(max_bound, qs.split_error_bound())

        # Transformer P matrix vs. true blocks on active pairs
        if inf is not None:
            P = inf.predict(qs.gate_history)
            block_of = {q: i for i, b in enumerate(ref_blocks) for q in b}
            for i in range(n_qubits):
                for j in range(i + 1, n_qubits):
                    truth, pred = block_of[i] == block_of[j], P[i, j] > 0.5
                    tp += truth and pred; fp += pred and not truth; fn += truth and not pred

        print(f"{'PASS' if ok_fid and cls != 'wrong' else 'FAIL'} {t + 1}/{n_tests} steps={len(steps)} "
              f"fid={fidelity:.15f} max|dp|={max_dp:.2e} groups={cls} "
              f"splits={qs.stats['splits_accepted']} split_err_sum={qs.stats['split_error_sum']:.2e}"
              + ("" if cls == "exact" else f" custom={qs.custom_groups()} ref={sorted(ref_blocks)}"))

    print("TEST SUMMARY")
    print(f"Fidelity ok            : {n_fid_ok}/{n_tests} (max |1-F| = {max_infid:.3e})")
    print(f"Max |p1_qdes - p1_ref| : {max_dp_all:.3e}")
    print(f"Groups exact/coarse/wrong: {classes['exact']}/{classes['coarse']}/{classes['wrong']}")
    print(f"Max split error bound  : {max_bound:.3e}")
    if inf is not None:
        prec, rec = tp / max(1, tp + fp), tp / max(1, tp + fn)
        print(f"P-matrix (thr 0.5)     : precision={prec:.4f} recall={rec:.4f} "
              f"F1={2 * prec * rec / max(1e-12, prec + rec):.4f}")
    return classes, n_fid_ok

#+
def run_aer(steps, n_qubits):
    from qiskit import QuantumCircuit
    from qiskit_aer import AerSimulator
    qc = QuantumCircuit(n_qubits)
    for _, name, params, targets in steps:
        # Aer is little-endian and the first qubit of a unitary is its LSB; QDES uses q0 = MSB.
        qc.unitary(make_gate(name, *params), [n_qubits - 1 - q for q in reversed(targets)])
    qc.save_statevector()
    return np.asarray(AerSimulator(method="statevector").run(qc).result().get_statevector())

#+
def aer_test(n_tests, n_qubits=8, seed=DEFAULT_TEST_SEED, mode="ml"):
    # Final-state fidelity of QDES, SV and SV-GF against Qiskit Aer on measurement-free circuits.
    random.seed(seed)
    np.random.seed(seed)
    worst = {"QDES": [0.0, 0.0], "SV": [0.0, 0.0], "SV-GF": [0.0, 0.0]}
    for t in range(n_tests):
        steps = [s for s in generate_circuit(n_qubits, CALCULATE_STEPS(n_qubits)) if s[0] == "GATE"]
        sv_aer = run_aer(steps, n_qubits)
        qs, sv, gf = QuantumSystem(n_qubits, resplit_mode=mode), StateVectorQuantumSystem(n_qubits), StateVectorGF(n_qubits)
        for _, name, params, targets in steps:
            qs.apply(name, targets, *params)
            sv.apply(make_gate(name, *params), targets)
            gf.apply(make_gate(name, *params), targets)
        states = {"QDES": reconstruct_full_statevector(qs, n_qubits), "SV": sv.state, "SV-GF": gf.full_state()[0]}
        for key, st in states.items():
            worst[key][0] = max(worst[key][0], abs(1.0 - compute_fidelity(st, sv_aer)))
            worst[key][1] = max(worst[key][1], float(np.max(np.abs(st - sv_aer))))
        print(f"[{t + 1}/{n_tests}] gates={len(steps)} " +
              " ".join(f"{k}:|1-F|={abs(1 - compute_fidelity(v, sv_aer)):.2e}" for k, v in states.items()))
    for key, (infid, elem) in worst.items():
        print(f"{key:6s} vs Aer: tests={n_tests} max|1-F|={infid:.3e} max element error={elem:.3e} "
              f"{'PASS' if infid < TEST_FIDELITY_TOL else 'FAIL'}")

#+
def split_tol_test(eps=1e-3, ks=(1, 10, 100, 1000), tols=(1e-8, 1e-6, 1e-4)):
    # H(q0) followed by k small-angle CRY(eps): every accepted split truncates weak entanglement,
    # and the error accumulates with k. Illustrative example, not a guarantee.
    print(f"split_tol,k,splits,infidelity,split_error_sum,split_error_bound  (eps={eps:g})")
    for tol in tols:
        for k in ks:
            qs = QuantumSystem(2, resplit_mode="none", split_tol=tol)
            ref = StateVectorQuantumSystem(2)
            qs.apply("H", [0]); ref.apply(make_gate("H"), [0])
            for _ in range(k):
                qs.apply("CRY", [0, 1], eps); ref.apply(make_gate("CRY", eps), [0, 1])
            infid = 1.0 - compute_fidelity(reconstruct_full_statevector(qs, 2) /
                                           np.linalg.norm(reconstruct_full_statevector(qs, 2)), ref.state)
            print(f"{tol:g},{k},{qs.stats['splits_accepted']},{infid:.3e},"
                  f"{qs.stats['split_error_sum']:.3e},{qs.split_error_bound():.3e}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("test", choices=["interleaved", "aer", "splittol"])
    ap.add_argument("--n-tests", type=int, default=100)
    ap.add_argument("--qubits", type=int, default=MAX_QUBITS // 2)
    ap.add_argument("--seed", type=int, default=DEFAULT_TEST_SEED)
    ap.add_argument("--mode", choices=["ml", "rule", "none"], default="ml")
    ap.add_argument("--split-tol", type=float, default=CPP_ENTANGLED_TOL)
    ap.add_argument("--eps", type=float, default=1e-3)
    a = ap.parse_args()
    if a.test == "interleaved":
        run_test(a.n_tests, n_qubits=a.qubits, seed=a.seed, mode=a.mode, split_tol=a.split_tol)
    elif a.test == "aer":
        aer_test(a.n_tests, n_qubits=a.qubits, seed=a.seed, mode=a.mode)
    else:
        split_tol_test(eps=a.eps)
