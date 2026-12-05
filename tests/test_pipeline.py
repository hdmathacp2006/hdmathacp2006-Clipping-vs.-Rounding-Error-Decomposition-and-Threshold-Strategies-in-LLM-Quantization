"""End-to-end tests for independent TV1 CPU studies."""

import csv
from pathlib import Path
from shutil import copytree

import yaml

from scripts.run_all import main
from src.reporting import build_minmax_result_rows


def test_mini_end_to_end_pipeline_and_determinism(tmp_path: Path) -> None:
    """Verify reproducible MinMax output, percentile minima and table ownership."""
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    fixture = Path(config["paths"]["fixture"])
    copytree(root / fixture, tmp_path / fixture)
    config["paths"]["results"] = "results"
    config["analysis"]["synthetic_size"] = 64
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    args = ["--config", str(config_path)]
    outputs = tmp_path / "results" / "experiments"

    main([*args, "--strategy", "minmax"])
    first = (outputs / "minmax.csv").read_bytes()
    main([*args, "--strategy", "minmax"])
    assert (outputs / "minmax.csv").read_bytes() == first
    minmax = list(csv.DictReader(first.decode("utf-8").splitlines()))
    assert {row["bits"] for row in minmax} == {"4", "8"}
    assert len(minmax) == 8
    assert all(float(row["mse_clip"]) == 0 for row in minmax)
    assert all("owner=ThanhVien1" in row["ghi_chu"] for row in build_minmax_result_rows(minmax))

    main([*args, "--experiment", "percentile-sweep"])
    with (outputs / "percentile_sweep.csv").open(encoding="utf-8", newline="") as stream:
        sweep = list(csv.DictReader(stream))
    for bits in ("4", "8"):
        candidates = [row for row in sweep if row["bits"] == bits]
        selected = [row for row in candidates if row["is_minimum"] == "true"]
        assert selected == [min(candidates, key=lambda row: float(row["mse_total"]))]
