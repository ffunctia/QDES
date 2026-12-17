# ML-QDES

**ML-QDES** means **Machine Learning-based Quantum Dynamic
Entanglement-aware Simulator**. It is a Python quantum-circuit simulator with
a C++/OpenMP numerical backend, and optional ONNX-assisted entanglement partitioning.

ML-QDES evolves pure quantum states and offers a grouped simulator that can
split separable subsystems into smaller state vectors. This can reduce the
amount of state-vector work for circuits whose qubits remain weakly entangled.
The project also includes state-vector fidelity checks, benchmark runners, and
optional model-training utilities.

## Contents

- [Requirements and installation](#requirements-and-installation)
- [Testing and validation](#testing-and-validation)
- [Benchmarks](#benchmarks)
- [Repository map](#repository-map)

## Requirements and installation

### Requirements

- Python **3.9 or newer**
- NumPy **1.23 or newer**
- A C++14 compiler and the Python/NumPy/pybind11 build headers
- OpenMP support for the default non-Windows extension build

The base package builds its `qdes.utils_cside` extension during installation.
Use a virtual environment so the build and runtime dependencies are isolated:

```bash
git clone https://github.com/ffunctia/QDES.git
cd QDES
VENV_DIR="my-ml-qdes-env"
python3 -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"
python -m pip install --upgrade pip
python -m pip install -e .
```

Choose any environment directory name you prefer in `VENV_DIR`; the example
uses `my-ml-qdes-env`. For editable development installs, `-e .` keeps Python
imports pointed at the checkout. For a regular install, use
`python -m pip install .`.

### Optional development and validation dependencies

Install the model extra (ONNX Runtime) to use the Transformer, and the test
extras to run the fidelity checks. Without ONNX Runtime, `ml` mode prints a
warning and runs without the learned stage:

```bash
python -m pip install -e ".[model,test]"
```

`requirements-tests.txt` lists the same test dependencies (pytest, Qiskit, Qiskit Aer):

```bash
python -m pip install -r requirements-tests.txt
```

`torch` and `onnx` are only needed to train or regenerate the optional model.
They are not required for ordinary simulation.

### Alternative setup script

`configure.sh` automates installation inside whichever virtual environment is
already activated and prompts about model/data workflows. Read its prompts
carefully: some choices remove and regenerate `model_files/` and can start a
long training run. Manual installation above is the non-interactive core setup.

### CMake build

The extension can also be built with CMake when Python development headers,
NumPy, pybind11, a C++14 compiler, and (optionally) OpenMP are available:

```bash
cmake -S . -B build
cmake --build build --parallel
```

The resulting module is placed under `build/qdes/`. For the usual Python
installation workflow, `python -m pip install .` builds and installs the
extension into the active environment.

## Testing and validation

Run commands from the repository root. Setting `PYTHONPATH` explicitly makes
the tests import this checkout rather than a different installed `qdes`
package:

```bash
PYTHONPATH="$PWD/src" python -m pytest -q tests/test_sampling.py
PYTHONPATH="$PWD/src" python tests/uni_test.py interleaved --n-tests 100 --qubits 8 --mode ml
PYTHONPATH="$PWD/src" python tests/uni_test.py aer --n-tests 1000 --qubits 8
PYTHONPATH="$PWD/src" python tests/uni_test.py splittol --eps 1e-3
PYTHONPATH="$PWD/src" python tests/wide_test.py
```

- `interleaved`: grouped simulator vs. state-vector reference on circuits with
  mid-circuit measurements. Before every measurement both p(1) values are
  compared; the branch is drawn from the reference probability and applied to
  both. Groups are compared as qubit sets (exact / coarse-safe / wrong split);
  with `--mode ml` the Transformer P matrix is scored against the true blocks.
  `--mode` is `ml`, `rule` (interaction-graph baseline) or `none`;
  `--split-tol` sets the separability tolerance (default 1e-8).
- `aer`: final-state fidelity of QDES, SV and SV-GF against Qiskit Aer on
  measurement-free circuits.
- `splittol`: H(q0) followed by k small-angle CRY gates; reports infidelity
  versus k for several `split_tol` values together with the recorded split
  error (`qs.stats`).
- `wide_test.py`: ten 40-qubit circuits, each composed of five independent
  8-qubit circuits with mid-circuit measurements, without the learned stage.

## Benchmarks

The benchmark is an ablation/cost run: ML-QDES (`ml`), ML-guided resplit
disabled (`none`), the deterministic interaction-graph rule (`rule`) and the
gate-fusion state-vector reference (SV-GF) on the same circuits and the same
measurement seed. BSI, inference/verification call counts and times, accepted
splits and split error are collected from the timed run (`qs.stats`).

```bash
# Generate one circuit for each configured qubit size (16, 20, 24, 28)
bash run_benchmarks.sh 1

# Use the default: 25 circuits per configured qubit size
bash run_benchmarks.sh
```

The script uses the active `python3` by default. Override it with
`PYTHON_BIN=/path/to/python bash run_benchmarks.sh 1` if needed. Set
`RUN_SV_GF=0` to skip the SV-GF runs, which take several hours in total; the
SV-GF columns of an existing `final_performance_results.csv` are then kept. In
the published file, the SV-GF columns come from an earlier run on the same
circuits with different random measurement outcomes. Hardware and software versions are
written to `benchmark_environment.txt`.

Generated circuit files are placed temporarily in `temp/circuits/`, temporary
benchmark data in `temp/benchmarks/`, and the combined output is written to
`final_performance_results.csv` in the repository root. The temporary circuit
and benchmark files are removed at the end. Larger qubit configurations can
take substantial time and memory; begin with a small test count.

`run_qasmbench.sh` runs the same simulators on circuits of the
[QASMBench](https://github.com/pnnl/QASMBench) suite. It first compares the final
states with Qiskit Aer and then measures run time and memory. The selection rule is
given in `tests/qasmbench.py`, and the results are written to `logs/qasmbench_*`:

```bash
bash run_qasmbench.sh /path/to/QASMBench
```

## Repository map

```text
ML-QDES/
├── csrc/                 C++/OpenMP numerical extension
├── model_files/          Optional trained model assets
├── src/qdes/             Python package and simulator APIs
├── tests/                Fidelity, sampling, and benchmark runners
├── training/             Dataset generation and model training
├── configure.sh          Interactive environment/model setup
├── run_benchmarks.sh     Circuit generation and performance runner
└── run_qasmbench.sh      Fidelity and performance on QASMBench circuits
```