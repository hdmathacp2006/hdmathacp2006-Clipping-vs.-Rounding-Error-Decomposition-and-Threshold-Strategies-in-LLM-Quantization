import numpy as np

from src.io import read_json, verify_inventory


def build_minmax_result_rows(rows):
    """Map MinMax decomposition to the shared seven-column results table."""
    return [
        dict(
            phuong_an=f'{row["method"]}_int{row["bits"]}',
            bai_toan=row["regime"],
            kich_co=row["n"],
            sai_so=row["mse_total"],
            thoi_gian_s="",
            bo_nho_byte="",
            ghi_chu=(
                f'owner={row["owner"]}; weight MSE; c={row["threshold"]}; '
                f'mse_clip={row["mse_clip"]}; mse_round={row["mse_round"]}'
            ),
        )
        for row in rows
    ]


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
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for phase in ("select", "quantize"):
        rows = [r for r in raw if r["phase"] == phase]
        sizes = sorted({int(r["size"]) for r in rows})
        for ax, metric in zip(axes, ("seconds", "peak_rss_bytes")):
            medians = [np.median([float(r[metric]) for r in rows if int(r["size"]) == n]) for n in sizes]
            ax.loglog(sizes, medians, ".-", label=phase)
            ax.set(xlabel="Weights", ylabel=metric)
            ax.legend()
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
