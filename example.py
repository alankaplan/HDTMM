#!/usr/bin/env python3
"""
example.py

Example script for HDTMM:

1. Define a ground‐truth mixture model.
2. Sample synthetic data.
3. Fit a fresh HDTMM via EM.
4. Compare mixing weights and component parameters.
5. Compute KL‐based variable importance.
6. Demonstrate conditional prediction.
"""

import argparse
import logging
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from hdtmm.distributions import (
    CategoricalDist,
    ZeroInflatedGammaDist,
    OrderedDist,
    RealDist,
)
from hdtmm.model import HDTMM

# -----------------------------------------------------------------------------
# 1) Model schema and ground‐truth construction
# -----------------------------------------------------------------------------
def get_model_def() -> Dict[str, tuple]:
    """
    Define the model schema: variable → (DistributionClass, min, max, direction).
    """
    return {
        "var1": (CategoricalDist,       None, None, None),
        "var2": (ZeroInflatedGammaDist, None, None, None),
        "var3": (OrderedDist,           1,    8,    None),
        "var4": (RealDist,              None, None, None),
    }


def build_ground_truth(
    model_def: Dict[str, tuple],
) -> HDTMM:
    """
    Manually assemble an HDTMM with known π and component parameters.
    """
    # True mixing weights
    pi_true = np.array([0.7, 0.2, 0.1])

    # Components for each variable
    var1_comps = [
        CategoricalDist(missp=0.1, probs={"A": 0.1, "B": 0.9}),
        CategoricalDist(missp=0.2, probs={"A": 0.9, "B": 0.1}),
        CategoricalDist(missp=0.1, probs={"A": 0.5, "B": 0.5}),
    ]
    var2_comps = [
        ZeroInflatedGammaDist(missp=0.1, p_zero=0.2, shape=2, scale=2),
        ZeroInflatedGammaDist(missp=0.2, p_zero=0.1, shape=5, scale=1),
        ZeroInflatedGammaDist(missp=0.1, p_zero=0.2, shape=1, scale=2),
    ]
    var3_comps = [
        OrderedDist(missp=0.1, minv=1, maxv=8, mu=3, var=1),
        OrderedDist(missp=0.2, minv=1, maxv=8, mu=6, var=1),
        OrderedDist(missp=0.1, minv=1, maxv=8, mu=4, var=9),
    ]
    var4_comps = [
        RealDist(missp=0.1, mu=10, var=9),
        RealDist(missp=0.2, mu=20, var=9),
        RealDist(missp=0.1, mu=30, var=100),
    ]

    model = HDTMM(model_def, M=3)
    model.initial_pi = pi_true
    model.components = {
        "var1": var1_comps,
        "var2": var2_comps,
        "var3": var3_comps,
        "var4": var4_comps,
    }

    return model


# -----------------------------------------------------------------------------
# 2) Sampling & persistence
# -----------------------------------------------------------------------------
def sample_and_save(
    model: HDTMM, n_samples: int, seed: int, output_csv: Path
) -> pd.DataFrame:
    """
    Draw samples from `model`, save to CSV, and return the DataFrame.
    """
    logging.info("Sampling %d data points (seed=%d)…", n_samples, seed)
    df = model.sample(n_samples, seed=seed)
    df.to_csv(output_csv, index=False)
    logging.info("Saved synthetic data to %s", output_csv)
    return df


# -----------------------------------------------------------------------------
# 3) Fit HDTMM via EM
# -----------------------------------------------------------------------------
def fit_model(
    model_def: Dict[str, tuple],
    data: pd.DataFrame,
    n_components: int,
    tol: float,
    max_iter: int,
    seed: int,
    verbose: bool,
) -> HDTMM:
    """
    Initialize and fit an HDTMM on `data`.
    """
    logging.info("Initializing and fitting HDTMM (M=%d)…", n_components)
    model_est = HDTMM(model_def, M=n_components)
    model_est.fit(
        data,
        tol=tol,
        max_iter=max_iter,
        verbose=verbose,
        seed=seed,
    )
    return model_est


# -----------------------------------------------------------------------------
# 4) Comparison & evaluation utilities
# -----------------------------------------------------------------------------
def align_components(pi_true: np.ndarray, pi_est: np.ndarray) -> List[int]:
    """
    For each true component index i, find the estimated component
    whose mixing weight is closest to pi_true[i].
    """
    mapping = [
        int(np.argmin(np.abs(pi_est - pi_true[i])))
        for i in range(len(pi_true))
    ]
    return mapping


def compare_parameters(
    true_model: HDTMM,
    est_model: HDTMM,
    mapping: List[int],
) -> None:
    """
    Print a table‐like comparison of π and each variable’s parameters.
    """
    pi_true = true_model.initial_pi
    pi_est  = est_model.initial_pi

    print("\nMixing weights (π):")
    print(f"{'Comp':<6}{'True π':>10}{'Est. π':>12}")
    for i, j in enumerate(mapping):
        print(f"{i+1:<6}{pi_true[i]:>10.3f}{pi_est[j]:>12.3f}")

    print("\nComponent‐wise parameter comparison:")
    for i_true, i_est in enumerate(mapping):
        header = f"--- Component {i_true+1} ---"
        print(f"\n{header}")
        print(f" missp  true {true_model.components['var1'][i_true].missp:.3f}"
              f" | est {est_model.components['var1'][i_est].missp:.3f}")
        for var in ["var1", "var2", "var3", "var4"]:
            gt = true_model.components[var][i_true]
            es = est_model.components[var][i_est]
            print(f"\n {var}: missp true {gt.missp:.3f} | est {es.missp:.3f}")

            if var == "var1":
                for cat in sorted(gt.probs):
                    pt, pe = gt.probs[cat], es.probs.get(cat, 0.0)
                    print(f"   Pr({cat})   true {pt:.3f} | est {pe:.3f}")
            elif var == "var2":
                print(f"   p_zero true {gt.p_zero:.3f} | est {es.p_zero:.3f}")
                print(f"   shape  true {gt.shape:.3f} | est {es.shape:.3f}")
                print(f"   scale  true {gt.scale:.3f} | est {es.scale:.3f}")
            elif var == "var3":
                print(f"   μ      true {gt.mu:.3f} | est {es.mu:.3f}")
                print(f"   var    true {gt.var:.3f} | est {es.var:.3f}")
            elif var == "var4":
                print(f"   μ      true {gt.mu:.3f} | est {es.mu:.3f}")
                print(f"   var    true {gt.var:.3f} | est {es.var:.3f}")


def compute_kl_report(model_est: HDTMM, data: pd.DataFrame) -> None:
    """
    Compute and print the full‐data entropy, initial entropy, and
    per‐variable KL divergences.
    """
    kl_full, kl_each = model_est.kl_posterior_split(data)
    uniform_ent = np.log2(model_est.M)
    pi = model_est.initial_pi
    ent_init = -np.log2(np.e) * np.sum(pi * np.log(pi))

    print("\nKL / Entropy report:")
    print(f" Uniform entropy: {uniform_ent:.4f}")
    print(f" Initial π entropy: {ent_init:.4f}")
    print(f" Full‐data avg. KL: {kl_full:.4f}")
    print(" Per‐variable KL:")
    for var, val in kl_each.items():
        print(f"  {var:<5} {val:.4f}")


def conditional_prediction_demo(
    true_model: HDTMM,
    est_model: HDTMM,
    n_samples: int,
    seed: int,
) -> None:
    """
    Sample new data from the true model, then demonstrate:
      - predicting var4 from var1,var2,var3
      - predicting var1–var3 from var4
    """
    print("\nConditional prediction demo:")
    df_new = true_model.sample(n_samples, seed=seed)

    # 1) E[var4 | var1,var2,var3]
    pred1 = est_model.conditional_predict(df_new, given=["var1", "var2", "var3"])
    err  = np.abs(df_new["var4"] - pred1["var4"]).mean()
    baseline = np.abs(df_new["var4"] - df_new["var4"].mean()).mean()
    print(f"  Predict var4 from var1–3: model MAE={err:.3f}, baseline MAE={baseline:.3f}")

    # 2) E[var1–3 | var4]
    pred2 = est_model.conditional_predict(df_new, given=["var4"])
    print("  Predict var1–3 from var4 (first 5 rows):")
    print(pred2.head())


# -----------------------------------------------------------------------------
# Entry‐point
# -----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Example HDTMM workflow")
    parser.add_argument("--n_samples", type=int, default=10_000,
                        help="Number of data points to sample")
    parser.add_argument("--seed",      type=int, default=1,
                        help="Random seed for reproducibility")
    parser.add_argument("--tol",       type=float, default=1e-6,
                        help="EM convergence tolerance on π")
    parser.add_argument("--max_iter",  type=int, default=500,
                        help="Max EM iterations")
    parser.add_argument("--csv",       type=Path, default=Path("ex_data.csv"),
                        help="Path to write sampled data CSV")
    parser.add_argument("--verbose",   action="store_true",
                        help="Show EM log‐likelihood per iteration")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    # steps
    model_def   = get_model_def()
    true_model  = build_ground_truth(model_def)
    logging.info("Total free parameters in true model: %d", true_model.num_params)

    data        = sample_and_save(true_model, args.n_samples, args.seed, args.csv)
    est_model   = fit_model(model_def, data, true_model.M,
                            tol=args.tol, max_iter=args.max_iter,
                            seed=args.seed, verbose=args.verbose)

    mapping     = align_components(true_model.initial_pi, est_model.initial_pi)
    compare_parameters(true_model, est_model, mapping)
    compute_kl_report(est_model, data)
    conditional_prediction_demo(true_model, est_model, n_samples=5_000, seed=args.seed)


if __name__ == "__main__":
    main()
