# A3: Clipping or Rounding?

Team 01 studies clipping and rounding errors when quantizing the weights of Qwen3-1.7B-Base. The four methods are MinMax, ACIQ-Laplace, Group128Asym, and symmetric Group128. The [main result](results/a3/threshold_curves.png) shows how both error components change as the clipping threshold moves, and marks the minimum total MSE on each tested grid.

## Reproduce the results in Windows PowerShell

Run these commands from the repository root. The pinned dependencies support Python 3.12 and 3.13.

~~~powershell
py -3.12 -m venv .venv
$Python = '.\.venv\Scripts\python.exe'
& $Python -m pip install -r requirements.txt
& $Python -m pytest -q
& $Python scripts/run_all.py --config config.yaml
~~~

Once the dependencies are installed, the tests and reproduction command use local data. The full benchmark took about four minutes during verification on Windows. It starts a separate process for each input size, and the largest case uses about 1 GiB of RAM for Python and NumPy arrays. If you reduce `analysis.complexity_sizes` to fit available RAM, record the change when comparing results.

The reproduction command regenerates the [seven-column results table](results/ket_qua.csv), [report tables](results/bang_bao_cao.md), threshold sweeps, counterexamples, confidence intervals, and log-log slopes. When comparing two runs, exclude the runtime and peak RSS columns. Floating-point values close to zero may differ in their last digits across platforms because of summation order.

## Run a new evaluation matrix on Modal

Set up Modal and prepare the shared volume once for your workspace.

~~~powershell
$Python = '.\.venv\Scripts\python.exe'
& $Python -m pip install modal
& $Python -m modal setup
& $Python -m modal run 'scripts/run_modal.py::main' --run-id a3-assets --stage prepare
~~~

Run the pilot and inspect its results.

~~~powershell
$Python = '.\.venv\Scripts\python.exe'
$RunId = 'a3-final-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
& $Python -m modal run 'scripts/run_modal.py::matrix' --run-id $RunId --stage pilot
& $Python scripts/run_all.py --config config.yaml
Import-Csv "results/matrix/$RunId/pilot/format_comparison.csv" | Format-Table
~~~

Run the full evaluation in the same PowerShell session to reuse `$RunId`. Pilot and full results are stored in separate directories.

~~~powershell
& $Python -m modal run 'scripts/run_modal.py::matrix' --run-id $RunId --stage full
& $Python scripts/run_all.py --config config.yaml
Import-Csv "results/matrix/$RunId/full/format_comparison.csv" | Format-Table
~~~

The matrix uses the same source checkpoint, documents, and evaluation windows for the FP32 reference, FP16 and BF16 storage, and all four integer quantization methods at INT4 and INT8. Each run records the GPU model, dependency versions, file sizes, and weight restoration time. Forward timings measure inference after the weights have been restored to FP32.

## Report and submission

- [PDF report](report/bao_cao.pdf), [Markdown source](report/bao_cao.md), [experiment predictions](report/du_doan.md), [team responsibilities](report/phan_cong.md), and [technical handoff](PROJECT_HANDOFF.md).
- Files under `data/saved_runs/` retain their original bytes for SHA-256 verification. See [data sources and licenses](data/SOURCE_AND_LICENSE.md).
- The packaging command creates `doan-A3-01.zip` next to the repository, with `doan-A3-01/` as the archive root.

```powershell
& '.\.venv\Scripts\python.exe' scripts/package_submission.py
```

To regenerate the PDF after updating the results, install Markdown and run the renderer with an existing Chrome installation. PDF rendering is separate from CPU reproduction.

```powershell
$Python = '.\.venv\Scripts\python.exe'
& $Python -m pip install Markdown
& $Python scripts/render_report.py --browser 'C:\Program Files\Google\Chrome\Application\chrome.exe'
```
