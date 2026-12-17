import sys
import time
import pickle
import resource
import numpy as np
from qdes.simulator import QuantumSystem

#+
def main():
    # usage: run_qdes.py <pkl> <n_qubits> [ml|rule|none] [seed]
    pickle_file = sys.argv[1]
    n_qubits = int(sys.argv[2])
    mode = sys.argv[3] if len(sys.argv) > 3 else "ml"
    if len(sys.argv) > 4:
        np.random.seed(int(sys.argv[4]))  # same seed for every variant -> matched measurement branches

    with open(pickle_file, 'rb') as f:
        execution_plan = pickle.load(f)

    start_time = time.perf_counter()
    qs = QuantumSystem(n_qubits, resplit_mode=mode)

    for step in execution_plan:
        if step[0] == "GATE": qs.apply(step[1], step[3], *step[2])
        elif step[0] == "MEASURE": _ = qs.measure(step[1])

    _ = qs.sample(count = 16384)

    speed = time.perf_counter() - start_time
    peak_mem_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    st, bsi = qs.stats, qs.stats["bsi"]
    print(f"{speed:.6f},{peak_mem_mb:.2f},{sum(bsi) / max(1, len(bsi)):.6f},{max(bsi, default=0.0):.6f},"
          f"{st['inference_calls']},{st['inference_time_s']:.6f},{st['verify_calls']},{st['verify_time_s']:.6f},"
          f"{st['splits_accepted']},{st['split_error_sum']:.3e},{qs.split_error_bound():.3e},"
          f"{st['model_size_mb']:.3f},{st['model_load_rss_mb']:.2f}")

if __name__ == "__main__":
    main()
