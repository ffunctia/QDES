# More qubits than the trained model covers: each circuit has 40 qubits and is composed of five
# independent interleaved circuits with 8 qubits, placed on random qubits and executed in random order.
# Every block is compared with its own 8-qubit state-vector reference; the fidelity of the full state
# is the product of the block fidelities. usage: python tests/wide_test.py
import random
import numpy as np
from qdes.gates import make_gate
from qdes.simulator import QuantumSystem
from qdes.sv_simulator import StateVectorQuantumSystem
from qdes.utils_cside import measure_probability
from qdes.utils_pyside import generate_circuit

N_TESTS, N_BLOCKS, BLOCK = 10, 5, 8

def block_state(qs, qubits):
    # State of one block in the order of `qubits`, from the groups that make it up.
    state, order = np.array([1 + 0j]), []
    for gid in dict.fromkeys(qs.qubit_to_group[q] for q in qubits):
        state = np.kron(state, qs.groups[gid])
        order += qs.group_qubits[gid]
    assert sorted(order) == sorted(qubits)
    return state.reshape([2] * BLOCK).transpose([order.index(q) for q in qubits]).ravel()

def run_test(mode, seed):
    random.seed(seed)
    np.random.seed(seed)
    n = N_BLOCKS * BLOCK
    perm = random.sample(range(n), n)
    blocks = [perm[i:i + BLOCK] for i in range(0, n, BLOCK)]
    streams = [[(b, step) for step in generate_circuit(BLOCK, 16 * BLOCK)] for b in range(N_BLOCKS)]
    qs, refs = QuantumSystem(n, resplit_mode=mode), [StateVectorQuantumSystem(BLOCK) for _ in blocks]
    max_dp = 0.0
    while any(streams):
        b, step = random.choice([s for s in streams if s]).pop(0)
        if step[0] == "GATE":
            _, name, params, targets = step
            qs.apply(name, [blocks[b][t] for t in targets], *params)
            refs[b].apply(make_gate(name, *params), targets)
        else:
            q = blocks[b][step[1]]
            p_ref = measure_probability(refs[b].state, step[1])
            max_dp = max(max_dp, abs(qs.prob_one(q) - p_ref))
            outcome = int(np.random.random() < p_ref)
            qs.measure(q, outcome=outcome)
            refs[b].measure(step[1], outcome=outcome)
    qs.custom_groups()  # flushes the fusion queues
    fidelity = np.prod([abs(np.vdot(ref.state, block_state(qs, qubits))) ** 2
                        for ref, qubits in zip(refs, blocks)])
    return abs(1.0 - fidelity), max_dp

if __name__ == "__main__":
    for mode in ("none", "rule"):
        worst = (0.0, 0.0)
        for t in range(N_TESTS):
            result = run_test(mode, seed=t)
            worst = tuple(map(max, worst, result))
            print(f"{mode} {t + 1}/{N_TESTS} qubits={N_BLOCKS * BLOCK} |1-F|={result[0]:.2e} max|dp|={result[1]:.2e}")
        print(f"SUMMARY {mode}: max|1-F|={worst[0]:.3e} max|dp|={worst[1]:.3e}")
