"""Phase 4.11 reproducible parameter selection; final ExDark evaluation not included."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config_selection import run_sweep, summarize, benchmark_pipeline, save_outputs


def plot_tradeoffs(summary, output):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for r in summary:
        method = r["method"]
        color = "tab:blue" if method == "vector" else "tab:orange"
        marker = "o" if r["factor"] == 2 else "s"
        ax.scatter(r["mean_false_support"], r["mean_small_edge_retention"],
                   s=45 + 350*r["mean_candidate_ap"], alpha=.8,
                   c=color, marker=marker)
        ax.annotate(f'{method[0].upper()} {r["factor"]}× σ{r["sigma"]}',
                    (r["mean_false_support"], r["mean_small_edge_retention"]),
                    fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("Mean false-support density ↓")
    ax.set_ylabel("Mean genuine small-edge retention ↑")
    ax.set_title("IGSR Phase 4.11 — synthetic noise/retention trade-off\nMarker size = candidate ranking AP (larger is better)")
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results_step411"))
    parser.add_argument("--sigmas", nargs="+", type=float, default=[.7, 1.0, 1.5])
    parser.add_argument("--factors", nargs="+", type=int, default=[2, 4])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--benchmark-repeats", type=int, default=12)
    args = parser.parse_args()
    sigmas = tuple(sorted(set(args.sigmas)))
    factors = tuple(sorted(set(args.factors)))
    rows, thresholds = run_sweep(
        sigmas=sigmas, factors=factors, repeats=args.repeats, seed=args.seed
    )
    summary = summarize(rows)
    benchmarks = benchmark_pipeline(
        sigmas=sigmas, factors=factors, image_size=args.image_size,
        repeats=args.benchmark_repeats, seed=args.seed
    )
    shortlisted = save_outputs(args.output_dir, rows, thresholds, summary, benchmarks,
                               seed=args.seed, repeats=args.repeats,
                               sigmas=sigmas, factors=factors)
    plot_tradeoffs(shortlisted, args.output_dir/"config_tradeoffs.png")
    print(f"Saved {len(rows)} paired-method measurements to {args.output_dir}")
    for r in shortlisted:
        print(f'{r["method"]:11} factor={r["factor"]} sigma={r["sigma"]:.1f}: '
              f'edge={r["mean_edge_retention"]:.3f} tiny={r["mean_small_edge_retention"]:.3f} '
              f'false={r["mean_false_support"]:.4f} AP={r["mean_candidate_ap"]:.3f} '
              f'pareto={r["pareto_optimal"]}')


if __name__ == "__main__":
    main()
