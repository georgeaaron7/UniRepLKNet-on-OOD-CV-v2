"""Generate paper tables/plots from observed Kaggle records and compile IEEEtran."""
import csv
import hashlib
import json
import math
import shutil
import statistics
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
GENERATED = PAPER / "generated"
RESULTS = ROOT / "results" / "activation_study"
OUTPUT = ROOT / "output" / "pdf"

def main():
    GENERATED.mkdir(exist_ok=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    observed = RESULTS / "observed_test_metrics.csv"
    provenance = json.loads((RESULTS / "provenance.json").read_text())
    assert hashlib.sha256(observed.read_bytes()).hexdigest() == provenance["observed_test_metrics_sha256"]
    rows = list(csv.DictReader(observed.open()))
    summary = {r["variant"]: r for r in csv.DictReader((RESULTS / "summary.csv").open())}
    base = {int(r["seed"]): float(r["macro_f1"]) for r in rows if r["variant"] == "original"}
    variants = ["original", "se_silu", "gate_hardsigmoid", "se_silu_gate_hardsigmoid", "ffn_silu"]
    identifiers = ["O", "S", "H", "SH", "F"]
    seeds = set(provenance["seeds"])
    assert len(rows) == len(variants) * len(seeds) == 15
    assert {r["variant"] for r in rows} == set(variants)
    for v in variants:
        part = [r for r in rows if r["variant"] == v]
        assert len(part) == 3 and {int(r["seed"]) for r in part} == seeds
        assert all(1 <= int(r["best_epoch"]) <= provenance["epochs_per_run"] for r in part)
        for field in ["accuracy", "macro_f1", "validation_macro_f1"]:
            assert all(0 <= float(r[field]) <= 1 for r in part)
        acc = [float(r["accuracy"]) * 100 for r in part]
        f1 = [float(r["macro_f1"]) * 100 for r in part]
        gains = [(float(r["macro_f1"]) - base[int(r["seed"])]) * 100 for r in part]
        computed = {
            "validation_macro_f1_mean_pct": statistics.mean(float(r["validation_macro_f1"]) * 100 for r in part),
            "test_accuracy_mean_pct": statistics.mean(acc), "test_accuracy_sd_pp": statistics.stdev(acc),
            "test_macro_f1_mean_pct": statistics.mean(f1), "test_macro_f1_sd_pp": statistics.stdev(f1),
            "paired_macro_f1_gain_mean_pp": statistics.mean(gains), "paired_macro_f1_gain_sd_pp": statistics.stdev(gains),
        }
        for key, value in computed.items():
            assert abs(value - float(summary[v][key])) < 1e-10, (v, key)
    selected = max(variants, key=lambda v: float(summary[v]["validation_macro_f1_mean_pct"]))
    assert selected == provenance["validation_selected_variant"] == "original"
    macros = {
        "BaseFone": float(summary["original"]["test_macro_f1_mean_pct"]),
        "HardFone": float(summary["gate_hardsigmoid"]["test_macro_f1_mean_pct"]),
        "HardGain": float(summary["gate_hardsigmoid"]["paired_macro_f1_gain_mean_pp"]),
        "FFNLoss": -float(summary["ffn_silu"]["paired_macro_f1_gain_mean_pp"]),
        "BaseVal": float(summary["original"]["validation_macro_f1_mean_pct"]),
        "HardVal": float(summary["gate_hardsigmoid"]["validation_macro_f1_mean_pct"]),
    }
    (GENERATED / "numbers.tex").write_text("% Generated from observed Kaggle records.\n" + "\n".join(
        f"\\newcommand{{\\{k}}}{{{v:.2f}}}" for k, v in macros.items()) + "\n")
    lines = []
    for identifier, variant in zip(identifiers, variants):
        r = summary[variant]
        a, a_sd = float(r["test_accuracy_mean_pct"]), float(r["test_accuracy_sd_pp"])
        f, f_sd = float(r["test_macro_f1_mean_pct"]), float(r["test_macro_f1_sd_pp"])
        val, gain = float(r["validation_macro_f1_mean_pct"]), float(r["paired_macro_f1_gain_mean_pp"])
        val_text = f"{val:.2f}"
        accuracy_text = f"{a:.2f}\\pm{a_sd:.2f}"
        f1_text = f"{f:.2f}\\pm{f_sd:.2f}"
        gain_text = f"{gain:+.2f}"
        if variant == "original":
            val_text = f"\\textbf{{{val_text}}}"
        if variant == "gate_hardsigmoid":
            accuracy_text = f"\\mathbf{{{accuracy_text}}}"
            f1_text = f"\\mathbf{{{f1_text}}}"
            gain_text = f"\\mathbf{{{gain_text}}}"
        lines.append(f"{identifier} & {val_text} & ${accuracy_text}$ & ${f1_text}$ & ${gain_text}$ \\\\")
    (GENERATED / "results_rows.tex").write_text("\n".join(lines) + "\n")
    with (GENERATED / "numbers.tex").open("a") as stream:
        stream.write("\\newcommand{\\ResultTableRows}{%\n" + "\n".join(lines) + "\n}\n")
    delta = {}
    for v in variants[1:]:
        delta[v] = {int(r["seed"]): (float(r["macro_f1"]) - base[int(r["seed"])]) * 100
                    for r in rows if r["variant"] == v}
    for filename, subset in [("paired_se.dat", [("se_silu", 3), ("gate_hardsigmoid", 2), ("se_silu_gate_hardsigmoid", 1)]),
                             ("paired_ffn.dat", [("ffn_silu", 1)])]:
        data = ["y s42 s123 s2026 mean"]
        for v, y in subset:
            values = [delta[v][s] for s in [42, 123, 2026]]
            data.append(" ".join(map(str, [y, *values, statistics.mean(values)])))
        (GENERATED / filename).write_text("\n".join(data) + "\n")
    # Independently check the scalar perturbation bound used in the manuscript.
    a = math.log(2 + math.sqrt(3))
    epsilon = 1 / (2 * math.sqrt(3)) - a / 6
    for i in range(200001):
        x = -10 + i / 10000
        error = abs(min(1, max(0, x / 6 + .5)) - 1 / (1 + math.exp(-x)))
        assert error <= epsilon + 1e-12
    print(f"Checked tables, paired deltas, and gate bound epsilon={epsilon:.12f}.")
    compiler = shutil.which("tectonic")
    if not compiler:
        raise SystemExit("Install Tectonic, then rerun this build script.")
    subprocess.run([compiler, "--keep-logs", "--keep-intermediates", "--outdir", str(OUTPUT),
                    "activation_letter.tex"], cwd=PAPER, check=True)

if __name__ == "__main__":
    main()
