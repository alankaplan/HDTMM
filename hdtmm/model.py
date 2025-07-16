# hdtmm/model.py
import pickle
from typing import Dict, Tuple, List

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

        # build a DataFrame of predictions
        preds = {}
        for var in rem_vars:
            # assume each Distribution c has a .mean() method
            mu = np.array([c.mean() for c in self.components[var]])  # (M,)
            preds[var] = R.dot(mu)  # (N,)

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

    def varSub(
        self,
        data: pd.DataFrame,
        P: np.ndarray = None,
        num: int = None
    ) -> Tuple[List[str], List[float]]:
        """
        Selects `num` variables in order of how much they reduce
        cluster‐assignment uncertainty (via KL‐divergence).

        Returns
        -------
        var_list : list of selected variable‐names (length = num)
        KL_list  : list of KL reductions (in bits) in that same order
        """
        var_names = list(self.model_def.keys())
        N = len(data)
        M = self.M
        V = len(var_names)

        # 1) Build the N × M × V tensor of per‐var/component log‐likes
        if P is None:
            mats = []
            for var in var_names:
                comps = self.components[var]
                # each comp.loglike → (N,)
                mat = np.vstack([comp.loglike(data[var]) for comp in comps]).T  # (N, M)
                mats.append(mat[..., None])  # (N, M, 1)
            P = np.concatenate(mats, axis=2)    # (N, M, V)

        # 2) sanitize num
        if num is None or num > V:
            num = V

        # 3) Move to shape (N, V, M) for easier indexing
        P = np.moveaxis(P, 1, -1)  # now (N, V, M)
        P_orig = P.copy()

        # 4) Full‐data posterior p(z|x_all) = softmax_over_M( sum_over_V P + log π )
        logπ = np.log(self.initial_pi)  # (1,1,M)
        joint = np.sum(P, axis=1)
        joint = joint + logπ[None, :]     # (N, M)
        joint = joint.squeeze()                         # (N, M)
        post = np.exp(joint - logsumexp(joint, axis=1)[:, None])
        # post = p(z|x_all), shape = (N, M)

        # 5) Baseline KL between post and π
        KL_base = np.sum(post * (np.log(post) - logπ.squeeze()[None, :]), axis=1)
        KL_base = KL_base.mean()

        selected = []
        KL_list = []
        used_idx = set()
        # We'll accumulate contributions of already‐picked vars in P_accum
        P_accum = np.zeros_like(P)  # (N,V,M)

        for _ in range(num):
            # add already‐selected vars back into P_accum
            for vidx in used_idx:
                P_accum[:, vidx, :] = P_orig[:, vidx, :]

            # 6) Compute conditional log‐probs for each (var,component)
            #    shape = (N, V, M)
            cond = P_accum + logπ
            cond = cond - logsumexp(cond, axis=2)[..., None]

            # 7) compute KL_z = E_post[ log post − cond ]  → shape (N, V)
            #    post[:,None,:] broadcast to (N,V,M)
            KL_n_v = np.sum(
                post[:, None, :] * (np.log(post)[:, None, :] - cond),
                axis=2
            )  # (N, V)
            KL_v = np.mean(KL_n_v, axis=0)  # (V,)

            # pick the var with largest KL not in used_idx
            for vidx in np.argsort(-KL_v):
                if vidx not in used_idx:
                    used_idx.add(vidx)
                    selected.append(var_names[vidx])
                    # convert from nats → bits
                    KL_list.append(KL_v[vidx] / np.log(2))
                    break

        return selected, KL_list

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
