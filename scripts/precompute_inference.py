"""Precompute the expensive feature-level inference artifact.

Run from the repository root:

    python scripts/precompute_inference.py

The script uses the same inference functions as the live calculator, fixes
every random seed, and writes artifacts/inference_results.json. It performs
10,000 permutations and 10,000 BCa bootstrap resamples for each of the 30
features. Nothing is sent to an LLM and nothing is fabricated.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy
import sklearn
import statsmodels

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import inference as inf
import models


def feature_family(feature: str) -> str:
    """Map the UCI naming convention to the three feature families."""
    if feature.startswith("mean "):
        return "Mean"
    if feature.startswith("worst "):
        return "Worst"
    return "Standard error"


def display_name(feature: str) -> str:
    """Turn the sklearn feature label into a sentence-case label."""
    return feature[:1].upper() + feature[1:]


def significant_count(values: list[float], alpha: float) -> int:
    """Count p-values below the stated threshold."""
    return int(sum(1 for value in values if value < alpha))


def build_artifact(
    permutations: int,
    bootstrap: int,
    seed: int,
    alpha: float,
) -> dict[str, object]:
    """Build the complete JSON object from the fixed dataset."""
    bundle = models.load_data()
    malignant = bundle.y == "malignant"
    benign = bundle.y == "benign"
    features = list(bundle.x.columns)
    records: list[dict[str, object]] = []
    started = time.perf_counter()

    for index, feature in enumerate(features):
        group_a = bundle.x.loc[malignant, feature].to_numpy()
        group_b = bundle.x.loc[benign, feature].to_numpy()
        result = inf.analyze_groups(
            group_a,
            group_b,
            alpha=alpha,
            n_permutations=permutations,
            n_bootstrap=bootstrap,
            seed=seed + index * 2,
            qq_size=60,
        )
        record = {
            "feature": str(feature),
            "display_name": display_name(str(feature)),
            "family": feature_family(str(feature)),
            "labels": {"a": "malignant", "b": "benign"},
            "group_a": result["group_a"],
            "group_b": result["group_b"],
            "difference": result["difference"],
            "tests": result["tests"],
            "effect_sizes": result["effect_sizes"],
            "assumptions": result["assumptions"],
        }
        records.append(record)
        elapsed = time.perf_counter() - started
        print(
            f"[{index + 1:02d}/{len(features)}] {feature} "
            f"welch_p={record['tests']['welch']['p']:.3g} "
            f"perm_p={record['tests']['permutation']['p']:.3g} "
            f"elapsed={elapsed:.1f}s",
            flush=True,
        )

    welch_p = [float(record["tests"]["welch"]["p"]) for record in records]
    mann_p = [float(record["tests"]["mann_whitney"]["p"]) for record in records]
    kruskal_p = [float(record["tests"]["kruskal_wallis"]["p"]) for record in records]
    permutation_p = [float(record["tests"]["permutation"]["p"]) for record in records]
    welch_adjusted = inf.adjust_pvalues(welch_p)
    mann_adjusted = inf.adjust_pvalues(mann_p)
    kruskal_adjusted = inf.adjust_pvalues(kruskal_p)
    permutation_adjusted = inf.adjust_pvalues(permutation_p)
    for index, record in enumerate(records):
        record["adjusted"] = {
            "welch": {
                "holm": welch_adjusted["holm"][index],
                "bh": welch_adjusted["bh"][index],
            },
            "mann_whitney": {
                "holm": mann_adjusted["holm"][index],
                "bh": mann_adjusted["bh"][index],
            },
            "kruskal_wallis": {
                "holm": kruskal_adjusted["holm"][index],
                "bh": kruskal_adjusted["bh"][index],
            },
            "permutation": {
                "holm": permutation_adjusted["holm"][index],
                "bh": permutation_adjusted["bh"][index],
            },
        }

    normal_count = sum(
        1 for record in records if record["assumptions"]["normality_flag"]
    )
    variance_count = sum(
        1 for record in records if record["assumptions"]["variance_flag"]
    )
    selected_counts = {
        "Welch t-test": sum(
            1
            for record in records
            if record["assumptions"]["selected_test"] == "Welch t-test"
        ),
        "Mann–Whitney U": sum(
            1
            for record in records
            if record["assumptions"]["selected_test"] == "Mann–Whitney U"
        ),
    }
    return {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "software": {
            "python": "3.12",
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "statsmodels": statsmodels.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "dataset": {
            "name": "UCI Breast Cancer Wisconsin (Diagnostic)",
            "source": "scikit-learn bundled copy of the UCI repository data",
            "n_samples": int(bundle.n_samples),
            "n_features": int(bundle.n_features),
            "positive_label": models.POSITIVE_LABEL,
            "features": [str(feature) for feature in features],
        },
        "split": {
            "test_size": models.TEST_SIZE,
            "random_state": models.RANDOM_STATE,
            "stratified": True,
            "train_rows": int(len(bundle.y_train)),
            "test_rows": int(len(bundle.y_test)),
        },
        "groups": {
            "a": "malignant",
            "b": "benign",
            "counts": {
                "malignant": int(malignant.sum()),
                "benign": int(benign.sum()),
            },
        },
        "protocol": {
            "alpha": float(alpha),
            "permutations": int(permutations),
            "bootstrap": int(bootstrap),
            "bootstrap_interval": "BCa 95%",
            "permutation_interval": "Monte Carlo two-sided",
            "seed": int(seed),
            "corrections": ["Holm", "Benjamini-Hochberg"],
            "tests": [
                "Welch t",
                "Mann-Whitney U",
                "Kruskal-Wallis H",
                "Permutation",
                "One-way ANOVA",
            ],
            "effect_sizes": [
                "Cohen d",
                "Hedges g",
                "Cliff delta",
                "Rank-biserial r",
                "Eta squared",
            ],
        },
        "assumption_summary": {
            "normality_flag_count": int(normal_count),
            "variance_flag_count": int(variance_count),
            "selected_test_counts": selected_counts,
        },
        "multiple_testing": {
            "family_size": len(records),
            "alpha": float(alpha),
            "significant_counts": {
                "welch_raw": significant_count(welch_p, alpha),
                "welch_holm": significant_count(welch_adjusted["holm"], alpha),
                "welch_bh": significant_count(welch_adjusted["bh"], alpha),
                "mann_whitney_raw": significant_count(mann_p, alpha),
                "mann_whitney_holm": significant_count(mann_adjusted["holm"], alpha),
                "mann_whitney_bh": significant_count(mann_adjusted["bh"], alpha),
                "kruskal_wallis_raw": significant_count(kruskal_p, alpha),
                "kruskal_wallis_holm": significant_count(kruskal_adjusted["holm"], alpha),
                "kruskal_wallis_bh": significant_count(kruskal_adjusted["bh"], alpha),
                "permutation_raw": significant_count(permutation_p, alpha),
                "permutation_holm": significant_count(permutation_adjusted["holm"], alpha),
                "permutation_bh": significant_count(permutation_adjusted["bh"], alpha),
            },
        },
        "features": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--permutations", type=int, default=inf.DEFAULT_PERMUTATIONS)
    parser.add_argument("--bootstrap", type=int, default=inf.DEFAULT_BOOTSTRAP)
    parser.add_argument("--seed", type=int, default=inf.DEFAULT_SEED)
    parser.add_argument("--alpha", type=float, default=inf.DEFAULT_ALPHA)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "artifacts" / "inference_results.json",
    )
    args = parser.parse_args()
    if args.permutations < 100:
        parser.error("--permutations must be at least 100")
    if args.bootstrap < 100:
        parser.error("--bootstrap must be at least 100")
    if not 0.0 < args.alpha < 1.0:
        parser.error("--alpha must be between 0 and 1")
    artifact = build_artifact(
        permutations=args.permutations,
        bootstrap=args.bootstrap,
        seed=args.seed,
        alpha=args.alpha,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(artifact, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    size_kb = args.out.stat().st_size / 1024
    print(f"wrote {args.out} ({size_kb:.1f} KB)")
    print(
        f"features={len(artifact['features'])} "
        f"permutations={args.permutations} bootstrap={args.bootstrap}"
    )


if __name__ == "__main__":
    main()
