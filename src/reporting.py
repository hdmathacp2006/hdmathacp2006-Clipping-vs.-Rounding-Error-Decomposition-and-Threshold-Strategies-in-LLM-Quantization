import numpy as np

from src.io import read_json, verify_inventory


def archived_formats(config):
    directory = config.path("snapshots") / config["analysis"]["archived_run"] / "snapshot"
    manifest = read_json(directory / "manifest.json")
    verify_inventory(directory, manifest["files"])
    for method, result in read_json(directory / "eval_summary.json").items():
        owner = config.owner_for(method) if method.startswith(tuple(config["owners"])) else "ThanhVien1"
        yield dict(phuong_an=method, bai_toan="WikiText-2 / archived qwen1p7b-b2",
                   kich_co=result["total_tokens"], sai_so=result["logits_l2"],
                   thoi_gian_s=result["elapsed_s"], bo_nho_byte=result.get("variant_bytes", ""),
                   ghi_chu=f'{owner} (current owner); PPL={result["ppl"]}; elapsed evaluation seconds; saved variant bytes')


def write_figures(folder):
    import csv
    from matplotlib import pyplot as plt

    with (folder / "complexity_loglog.csv").open() as stream:
        raw = list(csv.DictReader(stream))
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    for index, phase in enumerate(("select", "quantize")):
        for method in sorted({row["method"] for row in raw}):
            rows = [r for r in raw if r["phase"] == phase and r["method"] == method]
            sizes = sorted({int(r["size"]) for r in rows})
            for axis, metric in zip(axes[index], ("seconds", "peak_rss_bytes")):
                medians = [np.median([float(r[metric]) for r in rows if int(r["size"]) == n])
                           for n in sizes]
                axis.loglog(sizes, medians, ".-", label=method)
                axis.set(xlabel="Weights", ylabel=metric, title=phase)
                axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(folder / "complexity.png")
    plt.close(fig)
    with (folder / "coverage.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    fig, ax = plt.subplots()
    for r in rows:
        rate = float(r["coverage"])
        ax.errorbar(int(r["documents"]), rate, yerr=[[rate-float(r["wilson_low"])],
                    [float(r["wilson_high"])-rate]], fmt="o")
    ax.axhline(float(rows[0]["confidence"]), linestyle=":")
    ax.set(xlabel="Independent documents", ylabel="Empirical coverage (Wilson interval)")
    fig.savefig(folder / "coverage.png")
    plt.close(fig)


def matrix_results(config):
    from src.tv3_studies import save_table

    for manifest_path in sorted(config.path("snapshots").glob("matrix/*/*/manifest.json")):
        folder = manifest_path.parent
        files = read_json(manifest_path)["files"]
        if set(files) != {"matrix.json"}:
            raise ValueError(f"Invalid matrix manifest: {manifest_path}")
        verify_inventory(folder, files)
        run = read_json(folder / "matrix.json")
        stage = "pilot" if run["pilot"] else "full"
        if folder.name != stage or folder.parent.name != run["run_id"]:
            raise ValueError(f"Matrix path disagrees with metadata: {folder}")
        evaluations = run["evaluation"]
        checks = {f"{method}_int{bits}" for method in config["owners"]
                  for bits in run["config"]["quantization"]["bits"]}
        expected = checks | {"float16_storage", "fp32_reference"}
        if set(evaluations) != expected:
            raise ValueError(f"Missing or unexpected matrix modes: {set(evaluations) ^ expected}")
        reference = evaluations["fp32_reference"]
        doc_tokens = [(d["doc_index"], d["tokens"]) for d in reference["doc_stats"]]
        rows = []
        for name, evaluation in evaluations.items():
            if [(d["doc_index"], d["tokens"]) for d in evaluation["doc_stats"]] != doc_tokens:
                raise ValueError(f"Unmatched document tokens for {name}")
            errors = run["sweep"].get(name, {})
            row = dict(method=name, run_id=run["run_id"], stage=stage,
                       tokens=evaluation["total_tokens"], ppl=evaluation["ppl"],
                       nll_per_token=evaluation["total_nll"]/evaluation["total_tokens"],
                       logits_l2=evaluation["logits_l2"],
                       inference_seconds=np.median(evaluation["inference_timing"]["seconds"]),
                       model_weight_bytes=evaluation["model_weight_bytes"],
                       mse_clip=errors.get("mse_clip", ""), mse_round=errors.get("mse_round", ""),
                       mse_total=errors.get("mse_total", ""))
            rows.append(row)
            yield dict(phuong_an=name, bai_toan=f'WikiText-2/matrix/{row["run_id"]}/{stage}',
                       kich_co=row["tokens"], sai_so=row["logits_l2"],
                       thoi_gian_s=row["inference_seconds"], bo_nho_byte=row["model_weight_bytes"],
                       ghi_chu=f'{config.owner_for(name)}; PPL={row["ppl"]}; sampled logits L2')
        save_table(config.path("results") / "matrix" / run["run_id"] / stage / "format_comparison.csv", rows)
