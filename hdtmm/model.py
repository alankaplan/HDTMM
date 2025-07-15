# hdtmm/model.py
import pickle
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from .utils import logsumexp, normalize_log_probs, rand_simplex
from .distributions import Distribution

class HDTMM:
    """
    Hidden Dirichlet Transition Mixture Model.

    model_def:
      var_name -> (DistributionSubclass, min, max, direction_flag)
    """

    def __init__(self, model_def: Dict[str, Tuple], M: int):
        self.model_def = model_def
        self.M = M
        self.initial_pi: np.ndarray = None
        self.components: Dict[str, list] = {}

        # placeholders for final fit metrics
        self.ll_: float = None  # final log-likelihood
        self.bic_: float = None # final BIC

    def init_params(self, data: pd.DataFrame, seed: int = None) -> None:
        rng = np.random.RandomState(seed)
        # random mixture weights
        self.initial_pi = rand_simplex(self.M, rng)
        # initialize each variable's M components
        for var, (DistClass, *_rest) in self.model_def.items():
            self.components[var] = DistClass.initialize_components(data[var], self.M, rng)

    def count_params(self):
        """
        Computes total free parameters:
          (M−1) for the mixing weights π, plus
          for each component and each variable, that dist's num_params.
        """
        # M−1 free weights (last one determined by summation-to-1)
        total = self.M - 1  

        # self.components is a dict: var_name -> list of length M of dist‐objects
        for varname, comp_list in self.components.items():
            for dist in comp_list:
                total += dist.num_params

        return total

    @property
    def num_params(self):
        return self.count_params()

    def e_step(self, data: pd.DataFrame) -> np.ndarray:
        """
        E-step: compute responsibilities R of shape (N, M).
        """
        N = len(data)
        # accumulate per-variable loglike
        loglikes = []
        for var, comps in self.components.items():
            # each comp.loglike -> (N,)
            mat = np.vstack([comp.loglike(data[var]) for comp in comps]).T  # (N, M)
            loglikes.append(mat)
        joint = sum(loglikes) + np.log(self.initial_pi)[None, :]
        # normalize in log domain -> responsibilities
        return normalize_log_probs(joint, axis=1)

    def m_step(self, data: pd.DataFrame, R: np.ndarray) -> None:
        """
        M-step: update mixture weights and each distribution.
        """
        # mixture weights
        self.initial_pi = R.mean(axis=0)
        # per-variable update
        for j, var in enumerate(self.components):
            for m, comp in enumerate(self.components[var]):
                comp.m_step(data[var], R[:, m])

    def log_likelihood(self, data: pd.DataFrame) -> float:
        """
        Compute total log-likelihood under current parameters.
        """
        N = len(data)
        # same assembly as E-step
        loglikes = []
        for var, comps in self.components.items():
            mat = np.vstack([comp.loglike(data[var]) for comp in comps]).T
            loglikes.append(mat)
        joint = sum(loglikes) + np.log(self.initial_pi)[None, :]
        # sum logsumexp over components for each obs
        per_obs = logsumexp(joint, axis=1)
        return float(per_obs.sum())

    def fit(
        self,
        data: pd.DataFrame,
        tol: float = 1e-4,
        max_iter: int = 500,
        verbose: bool = False,
        seed: int = None,
    ) -> None:
        """
        EM until mixture π converges.
        """
        self.init_params(data, seed=seed)
        prev_pi = self.initial_pi.copy()
        for it in range(max_iter):
            R = self.e_step(data)
            self.m_step(data, R)
            delta = np.max(np.abs(self.initial_pi - prev_pi))
            if verbose:
                ll = self.log_likelihood(data)
                print(f"iter {it:3d}, Δπ={delta:.5f},  LL={ll:.3f}")
            if delta < tol:
                break
            prev_pi = self.initial_pi.copy()
        if verbose:
            print(f"converged after {it+1} iterations")

        # - after convergence compute & store final LL and BIC -
        self.ll_ = self.log_likelihood(data)
        N = len(data)
        # BIC = k*ln(N) - 2*LL  (k = self.num_params)
        self.bic_ = self.num_params * np.log(N) - 2 * self.ll_
        if verbose:
            print(f"Final LL={self.ll_:.3f}, BIC={self.bic_:.3f}")

    def sample(self, N: int, seed: int = None) -> pd.DataFrame:
        """
        Draw N samples from the current mixture.
        """
        rng = np.random.RandomState(seed)
        out = {var: [] for var in self.components}
        for _ in range(N):
            m = rng.choice(self.M, p=self.initial_pi)
            for var, comps in self.components.items():
                val = comps[m].sample(rng, size=1)[0]
                out[var].append(val)
        return pd.DataFrame(out)

    def save(self, path: str) -> None:
        """Pickle the model state to disk."""
        with open(path, "wb") as f:
            pickle.dump({
                "model_def": self.model_def,
                "M": self.M,
                "initial_pi": self.initial_pi,
                "components": self.components,
            }, f)

    def load(self, path: str) -> None:
        """Load model state from disk."""
        with open(path, "rb") as f:
            state = pickle.load(f)
        self.model_def   = state["model_def"]
        self.M           = state["M"]
        self.initial_pi  = state["initial_pi"]
        self.components  = state["components"]
