"""Reproduce and audit R02 diagnostic observations and R05 pair coverage."""

import argparse
import json
import os
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from matched_difference_loss import (
    audit_batch_pair_coverage,
    build_bh_matched_pair_index,
    compute_matched_pair_metrics,
)
from role_assignment import detect_ood_additive_overlap, extract_bh_additive_smiles
from run_role_aware import (
    _atomic_json_dump,
    _load_outer_pool_and_test,
    make_grouped_additive_folds,
)


def _train_additive_stats(pool, train_indices: List[int]) -> Dict[str, Any]:
    adds = [extract_bh_additive_smiles(pool.rsmi[i]) for i in train_indices]
    ys = [float(pool.y[i]) for i in train_indices]
    df = pd.DataFrame({"additive": adds, "y": ys})
    grp = df.groupby("additive", sort=True)["y"].agg(["count", "mean"])
    return {
        "n_train_rows": len(train_indices),
        "n_train_additives": int(len(grp)),
        "min_additive_mean_yield": float(grp["mean"].min()),
        "max_additive_mean_yield": float(grp["mean"].max()),
        "per_additive": {
            str(k): {"n": int(r["count"]), "mean_yield": float(r["mean"])}
            for k, r in grp.iterrows()
        },
    }


def _r02_summary_checks(r02_dir: str) -> Dict[str, Any]:
    ens_df = pd.read_csv(os.path.join(r02_dir, "analysis", "ensemble_comparison.csv"))
    mc_mean = ens_df[
        (ens_df["pred_mode"] == "mc_clipped") & (ens_df["row_type"] == "seed_summary_mean")
    ].iloc[0]
    mc_std = ens_df[
        (ens_df["pred_mode"] == "mc_clipped") & (ens_df["row_type"] == "seed_summary_std")
    ].iloc[0]
    mc_ens = ens_df[
        (ens_df["pred_mode"] == "mc_clipped") & (ens_df["row_type"] == "ensemble_equal_weight")
    ].iloc[0]

    add_df = pd.read_csv(os.path.join(r02_dir, "analysis", "metrics_per_additive.csv"))
    mc_add = add_df[add_df["pred_mode"] == "mc_clipped"]
    grp = mc_add.groupby("additive_smiles", sort=True).agg(
        mean_true=("mean_true_yield", "mean"),
        mean_pred=("mean_pred_yield", "mean"),
        mean_sse_share=("sse_share", "mean"),
    )
    bottom3 = grp.sort_values("mean_true", ascending=True).head(3)

    pred_df = pd.read_csv(os.path.join(r02_dir, "analysis", "predictions_per_reaction.csv"))
    ens_pred = (
        pred_df.groupby("reaction_id", as_index=False)
        .agg(
            reaction_smiles=("reaction_smiles", "first"),
            true_yield=("true_yield", "first"),
            predicted_yield=("predicted_yield", "mean"),
        )
        .sort_values("reaction_id")
    )
    val_pair_metrics = compute_matched_pair_metrics(
        ens_pred["reaction_id"].tolist(),
        ens_pred["reaction_smiles"].tolist(),
        ens_pred["true_yield"].tolist(),
        ens_pred["predicted_yield"].tolist(),
    )
    return {
        "r2_mean": float(mc_mean["r2"]),
        "r2_std": float(mc_std["r2"]),
        "mae_mean": float(mc_mean["mae"]),
        "rmse_mean": float(mc_mean["rmse"]),
        "bias_fraction_mean": float(mc_mean["bias_fraction"]),
        "ensemble_r2": float(mc_ens["r2"]),
        "ensemble_delta_r2": float(mc_ens["delta_r2_vs_mean_seed"]),
        "val_additive_true_mean_min": float(grp["mean_true"].min()),
        "val_additive_true_mean_max": float(grp["mean_true"].max()),
        "val_additive_pred_mean_min": float(grp["mean_pred"].min()),
        "val_additive_pred_mean_max": float(grp["mean_pred"].max()),
        "bottom3_low_yield_additives": list(bottom3.index),
        "bottom3_sse_share_sum": float(bottom3["mean_sse_share"].sum()),
        "val_ensemble_matched_pair_metrics": val_pair_metrics,
    }


def verify_r02_and_pair_coverage(
    input_dir: str,
    r02_dir: str,
    out_json: str,
    batch_size: int = 128,
    seeds: List[int] = [42, 43, 44],
) -> Dict[str, Any]:
    pool, test_ds = _load_outer_pool_and_test(input_dir)
    overlap = detect_ood_additive_overlap(pool.rsmi, test_ds.rsmi)
    excluded = set(overlap["excluded_train_indices"])
    clean_indices = [i for i in range(len(pool)) if i not in excluded]
    clean_rsmis = [pool.rsmi[i] for i in clean_indices]
    folds, fold_adds = make_grouped_additive_folds(clean_rsmis, n_folds=3)
    val_pos = set(folds[0])
    train_indices = [clean_indices[p] for p in range(len(clean_indices)) if p not in val_pos]
    val_indices = [clean_indices[p] for p in folds[0]]

    train_idx_obj = build_bh_matched_pair_index(
        [pool.rsmi[i] for i in train_indices], train_indices, min_reaction_id_capacity=len(pool) - 1
    )
    val_idx_obj = build_bh_matched_pair_index(
        [pool.rsmi[i] for i in val_indices], val_indices, min_reaction_id_capacity=len(pool) - 1
    )

    coverage_by_seed = {
        str(s): audit_batch_pair_coverage(
            train_idx_obj, seed=int(s), batch_size=int(batch_size), n_epochs=500
        )
        for s in seeds
    }

    excluded_details = [
        {
            "pool_index": int(idx),
            "additive_smiles": extract_bh_additive_smiles(pool.rsmi[idx]),
            "reaction_smiles": pool.rsmi[idx],
        }
        for idx in overlap["excluded_train_indices"]
    ]
    report = {
        "input_dir": os.path.abspath(input_dir),
        "r02_dir": os.path.abspath(r02_dir) if r02_dir else None,
        "ood_overlap_audit": overlap,
        "excluded_row_details": excluded_details,
        "n_train_rows": len(train_indices),
        "n_val_rows": len(val_indices),
        "train_matched_pairs_possible": train_idx_obj.total_possible_pairs,
        "train_n_contexts": train_idx_obj.n_contexts,
        "train_n_additives": train_idx_obj.n_additives,
        "val_matched_pairs_possible": val_idx_obj.total_possible_pairs,
        "val_n_contexts": val_idx_obj.n_contexts,
        "val_n_additives": val_idx_obj.n_additives,
        "fold_additives": {str(k): v for k, v in fold_adds.items()},
        "train_additive_stats": _train_additive_stats(pool, train_indices),
        "batch_pair_coverage_by_seed": coverage_by_seed,
        "r02_reproduced_metrics": (
            _r02_summary_checks(r02_dir) if r02_dir and os.path.isdir(r02_dir) else None
        ),
    }
    _atomic_json_dump(out_json, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify R02 observations and R05 pair coverage.")
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--r02-dir", type=str, default="")
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()
    rep = verify_r02_and_pair_coverage(
        args.input, args.r02_dir, args.out, batch_size=args.batch_size, seeds=args.seeds
    )
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
