# A3: Clipping or Rounding?

A3 measures clipping and rounding errors when quantizing the weights of Qwen3-1.7B-Base on WikiText-2. The [main result](results/a3/block_threshold_curves.png) sweeps clipping percentiles on aligned weight blocks from 196 tensors and marks the lowest measured normalized MSE on each held-out grid.

| Member | Method and responsibilities |
| --- | --- |
| Phi Hung (TV1) | MinMax, FP32/FP16/BF16 references, and result checks |
| Quang Nhat (TV2) | ACIQ-Laplace, controlled clipping experiments, and Modal |
| Phuoc Hung (TV3) | Group128Asym, paired confidence intervals, and benchmarking |
| Phuc Tai (TV4) | Symmetric Group128, aligned weight fixtures, and packaging |

## Reproduce the CPU results

From the repository root, run:

~~~text
pip install -r requirements.txt
pytest -q
python scripts/run_all.py --config config.yaml
~~~

Use Python 3.12 or 3.13. On Windows PowerShell, create a local environment and invoke it directly:

~~~powershell
py -3.12 -m venv .venv
$Python = '.\.venv\Scripts\python.exe'
& $Python -m pip install -r requirements.txt
& $Python -m pytest -q
& $Python scripts/run_all.py --config config.yaml
~~~

The CPU replay uses local fixtures and saved GPU snapshots, with no checkpoint download. The [verification log](results/kiem_chung.md) records measured run times. Reproduction writes the [seven-column results table](results/ket_qua.csv), [report tables](results/bang_bao_cao.md), threshold sweeps, paired intervals, and restore benchmarks. Exclude runtime and measured memory when comparing two runs. Floating-point reductions close to zero can vary in the last digits across platforms.

The CPU algorithms use NumPy 2.5.4. The Linux GPU image is pinned in [requirements-gpu.lock.txt](requirements-gpu.lock.txt) and includes PyTorch 2.15.0, Transformers 4.57.6, Safetensors 0.8.0, and Triton 3.9.0. [Data sources and licenses](data/SOURCE_AND_LICENSE.md) · [Aligned fixture provenance](data/blocks/parent.json)

## Run on Modal

Install Modal and prepare the shared volume once for your workspace.

~~~powershell
$Python = '.\.venv\Scripts\python.exe'
& $Python -m pip install modal
& $Python -m modal setup
& $Python -m modal run 'scripts/run_modal.py::main' --run-id a3-assets --stage prepare
~~~

### Clipping and rounding ablation

Run the CPU replay first to generate the calibration percentile, then run the pilot.

~~~powershell
$Python = '.\.venv\Scripts\python.exe'
$AblationId = 'a3-ablation-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
& $Python -m modal run 'scripts/run_modal.py::ablation' --run-id $AblationId --stage pilot
if ($LASTEXITCODE -ne 0) { throw 'Ablation pilot failed' }
~~~

After reviewing the pilot, run the full cohort with the same ID in the same PowerShell session.

~~~powershell
& $Python -m modal run 'scripts/run_modal.py::ablation' --run-id $AblationId --stage full
if ($LASTEXITCODE -ne 0) { throw 'Ablation full run failed' }
~~~

### Native inference benchmark

The pilot checks that packed INT4/INT8 linear layers match a dense control at the same activation dtype before recording timing. The fused path decodes packed weights inside the matrix multiplication tile and uses floating-point tensor-core arithmetic.

~~~powershell
$Python = '.\.venv\Scripts\python.exe'
$NativeId = 'a3-native-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
& $Python -m modal run 'scripts/run_modal.py::native' --run-id $NativeId --stage pilot
if ($LASTEXITCODE -ne 0) { throw 'Native benchmark pilot failed' }
~~~

Run the full timing workload with the same ID after the pilot passes.

~~~powershell
& $Python -m modal run 'scripts/run_modal.py::native' --run-id $NativeId --stage full
if ($LASTEXITCODE -ne 0) { throw 'Native benchmark full run failed' }
~~~

Both entrypoints check the pilot manifest and configuration before accepting a full run. Re-run the CPU entrypoint to produce `results/ablation/<run-id>/full/` and `results/native/<run-id>/full/`. To regenerate the standard 11-mode matrix, use `scripts/run_modal.py::matrix` with the same pilot/full pattern.

## Known limitations

The [saved standard matrix](results/matrix/a3-final-20261206-232708/full/format_comparison.csv) compares formats restored to FP32 before forward. Its timings describe that pipeline. The new GPU studies require separate pilot and full snapshots. The block sweeps measure sampled weights. Their bootstrap intervals describe the tested percentile grid and the selected layers, with one model checkpoint and one evaluation corpus.

## Report and package

[PDF report](report/bao_cao.pdf) · [Markdown source](report/bao_cao.md) · [Predictions](report/du_doan.md) · [GPU study protocol](report/protocol_gpu.md) · [Team responsibilities](report/phan_cong.md) · [Defense questions](report/bao_ve.md) · [Technical handoff](PROJECT_HANDOFF.md)

After replay, create `01_A3.zip` next to the repository. The command checks snapshot SHA-256 values, runs the tests, and verifies archive contents before replacing any existing ZIP.

~~~powershell
& '.\.venv\Scripts\python.exe' scripts/package_submission.py
~~~

The archive root is `doan-A3-01/`. To regenerate the PDF, install Markdown and pass the path to an installed Chromium-based browser to `scripts/render_report.py --browser`.
