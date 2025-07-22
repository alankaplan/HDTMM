# hdtmm/model.py
import pickle
from typing import Dict, Tuple, List

import numpy as np
import pandas as pd

from .utils import logsumexp, normalize_log_probs, rand_simplex
from .distributions import Distribution

from .distributions import (
    CategoricalDist,
    OrderedDist,
    RealDist,
    ZeroInflatedGammaDist,
    InflatedLogisticDist,
)
TYPE_MAP = {
    "C": CategoricalDist,
    "O": OrderedDist,
    "R": RealDist,
    "PR": ZeroInflatedGammaDist,
    "IL": InflatedLogisticDist,
}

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


    @classmethod
    def from_file(cls, path: str, M: int):
        """
        Initialize HDTMM from a semicolon-separated variable definition file.
        """
        model_def = {}
        with open(path, "r") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue  # Skip empty lines or comments
                parts = [x.strip() for x in line.split(";")]
                if len(parts) != 4:
                    raise ValueError(f"Invalid line: {line}")
                var, minv, maxv, code = parts

                # Convert min/max to int or None
                minv = int(minv) if minv not in ("None", "", None) else None
                maxv = int(maxv) if maxv not in ("None", "", None) else None

                # Map code to class
                if code not in TYPE_MAP:
                    raise ValueError(f"Unknown type code: {code}")
                dist_class = TYPE_MAP[code]

                # Compose model_def entry
                model_def[var] = (dist_class, minv, maxv, None)  # direction_flag is None for now

        return cls(model_def, M)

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

    def e_step(self, data: pd.DataFrame, miss_inform: bool = True) -> np.ndarray:
        """
        E-step: compute responsibilities R of shape (N, M).
        """
        N = len(data)
        # accumulate per-variable loglike
        loglikes = []
        for var, comps in self.components.items():
            # each comp.loglike -> (N,)
            mat = np.vstack([comp.loglike(data[var], miss_inform=miss_inform) for comp in comps]).T  # (N, M)
            loglikes.append(mat)
        joint = sum(loglikes) + np.log(self.initial_pi)[None, :]
        # normalize in log domain -> responsibilities
        return normalize_log_probs(joint, axis=1)

    def m_step(self, data: pd.DataFrame, R: np.ndarray) -> None:
        """
        M-step: update mixture weights and each distribution.
        """
        # mixture weights
        R0 = R + 0.001
        R0 = R0/R.sum(axis=1)[:, None]
        self.initial_pi = R0.mean(axis=0)
        # per-variable update
        for j, var in enumerate(self.components):
            for m, comp in enumerate(self.components[var]):
                comp.m_step(data[var], R[:, m])

    def log_likelihood(self, data: pd.DataFrame, miss_inform: bool = True) -> float:
        """
        Compute total log-likelihood under current parameters.
        """
        N = len(data)
        # same assembly as E-step
        loglikes = []
        for var, comps in self.components.items():
            mat = np.vstack([comp.loglike(data[var], miss_inform=miss_inform) for comp in comps]).T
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
        miss_inform: bool = True,
    ) -> None:
        """
        EM until mixture π converges.
        """
        self.init_params(data, seed=seed)
        prev_pi = self.initial_pi.copy()
        for it in range(max_iter):
            R = self.e_step(data, miss_inform=miss_inform)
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
        if miss_inform:
            self.bic_ = self.num_params * np.log(N) - 2 * self.ll_
        else:
            self.bic_ = (self.num_params - len(self.model_def)) * np.log(N) - 2 * self.ll_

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

    def conditional_posterior(
        self,
        data: pd.DataFrame,
        given:  list
    ) -> np.ndarray:
        """
        Compute posterior responsibilities R of shape (N, M)
        using only the subset of 'given' variables.
        
        R[i, m] = p(z=m | x_i[given]).
        """
        # stack up log-likelihoods for the 'given' vars
        loglikes = []
        for var in given:
            comps = self.components[var]
            # each comp.loglike → (N,)
            mat = np.vstack([c.loglike(data[var]) for c in comps]).T  # (N, M)
            loglikes.append(mat)

        joint = sum(loglikes) + np.log(self.initial_pi)[None, :]  # (N, M)
        R = normalize_log_probs(joint, axis=1)
        return R


    def conditional_predict(
        self,
        data:      pd.DataFrame,
        given:     list
    ) -> pd.DataFrame:
        """
        Return the conditional expectation E[x_rem | x_given]
        for each remaining variable.
        """
        R = self.conditional_posterior(data, given)  # (N, M)
        rem_vars = [v for v in self.components if v not in given]

        preds = {}
        for var in rem_vars:
            comps = self.components[var]
            if isinstance(comps[0], CategoricalDist):
                # for each sample, pick the component with highest posterior
                z_hat = np.argmax(R, axis=1)           # (N,)
                # .mean() on CategoricalDist gives you the modal category
                preds[var] = [comps[z].mean() for z in z_hat]
            else:
                mu = np.array([c.mean() for c in comps], dtype=float)  # (M,)
                preds[var] = R.dot(mu)                                 # (N,)

        return pd.DataFrame(preds, index=data.index)


    def conditional_sample(
        self,
        data:  pd.DataFrame,
        given: list,
        seed:  int = None
    ) -> pd.DataFrame:
        """
        Draw one sample from the conditional mixture distribution
        of the remaining variables, for each row in `data`.
        """
        rng = np.random.RandomState(seed)
        R = self.conditional_posterior(data, given)  # (N, M)
        rem_vars = [v for v in self.components if v not in given]

        out = {var: [] for var in rem_vars}
        for i in range(len(data)):
            # sample latent state z ~ R[i]
            z = rng.choice(self.M, p=R[i])
            for var in rem_vars:
                val = self.components[var][z].sample(rng, size=1)[0]
                out[var].append(val)

        return pd.DataFrame(out, index=data.index)


    def kl_posterior_split(
        self,
        data: pd.DataFrame,
        eps: float = 1e-12
    ) -> Dict[str, float]:
        """
        For each variable, compute the average KL divergence between
          P_i(z)   = p(z | all variables for sample i)
        and
          Q_i^var(z) = p(z | only that variable for sample i)

        Returns
        -------
        kl_per_var : dict
            variable name -> avg_i [ KL( P_i || Q_i^var ) ]
        """
        # 1) Compute the full-data responsibilities (N, M)
        R_full = self.e_step(data)  
        N, M = R_full.shape

        kl_per_var: Dict[str, float] = {}

        # clip to avoid log(0)
        P = np.clip(R_full, eps, 1.0)

        for var in self.components:
            # 2) Compute single-variable responsibilities (N, M)
            R_var = self.conditional_posterior(data, given=[var])
            Q = np.clip(R_var, eps, 1.0)

            # 3) per-sample KL: sum_m P[i,m] * (log P[i,m] - log Q[i,m])
            #kl_i = np.sum(P * (np.log(P) - np.log(Q)), axis=1)
            kl_i = np.sum(Q * np.log(Q), axis=1)

            # 4) average across samples
            #kl_per_var[var] = np.log2(np.exp(1))*float(np.mean(kl_i))
            kl_per_var[var] = -1*np.log2(np.exp(1))*float(np.mean(kl_i))

        kl_full = -1*np.log2(np.exp(1))*float(np.mean(np.sum(P * np.log(P), axis=1)))

        return kl_full, kl_per_var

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
