# hdtmm/distributions.py
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit

from .utils import rand_simplex, normalize_log_probs, sigmoid


class Distribution(ABC):
    """
    Abstract base class for one variable's M-component distribution.
    """

    @classmethod
    @abstractmethod
    def initialize_components(
        cls, data: pd.Series, M: int, rng: np.random.RandomState
    ) -> List["Distribution"]:
        """
        Create M independent initial components for this variable.
        """

    @abstractmethod
    def loglike(self, data: pd.Series) -> np.ndarray:
        """
        Compute per-observation log-likelihood under this component.
        Returns an (N,) array.
        """

    @abstractmethod
    def sample(self, rng: np.random.RandomState, size: int = 1) -> List[Any]:
        """
        Draw samples from this component.
        """

    @abstractmethod
    def m_step(self, data: pd.Series, resp: np.ndarray) -> None:
        """
        Update self's parameters given responsibilities resp (N,).
        """


class CategoricalDist(Distribution):
    def __init__(self, missp: float, probs: Dict[Any, float]):
        self.missp = missp
        self.probs = probs  # category -> P(category | observed)

    @property
    def num_params(self):
        # 1 for missp, plus (|categories| - 1) free probs
        return 1 + (len(self.probs) - 1)

    @classmethod
    def initialize_components(
        cls, data: pd.Series, M: int, rng: np.random.RandomState
    ) -> List["CategoricalDist"]:
        cats = data.dropna().unique().tolist()
        comps: List[CategoricalDist] = []
        for _ in range(M):
            missp = rng.rand() * 0.5
            base = rand_simplex(len(cats), rng)
            base = base - 0.1*np.min(base)
            probs = {cats[i]: float(base[i]) for i in range(len(cats))}
            comps.append(CategoricalDist(missp, probs))
        return comps

    def loglike(self, data: pd.Series, miss_inform: bool = True) -> np.ndarray:
        N = len(data)
        if miss_inform:
            ll = np.full(N, fill_value=np.log(self.missp))
        else:
            ll = np.full(N, fill_value=0.0)
        mask = ~data.isna()
        if mask.any():
            k = 1 - sum(list(self.probs.values()))
            #p_obs = data[mask].map(lambda v: self.probs.get(v, 1e-12)).values
            p_obs = data[mask].map(lambda v: self.probs.get(v, k)).values
            if miss_inform:
                ll[mask] = np.log(1 - self.missp) + np.log(p_obs)
            else:
                ll[mask] = np.log(p_obs)
        return ll

    def sample(self, rng: np.random.RandomState, size: int = 1) -> List[Any]:
        cats, ps = zip(*self.probs.items())
        p = np.array(ps)
        p = p / p.sum()
        out = []
        for _ in range(size):
            if rng.rand() < self.missp:
                out.append(None)
            else:
                out.append(rng.choice(cats, p=p))
        return out

    def m_step(self, data: pd.Series, resp: np.ndarray) -> None:
        mask_nan = data.isna()
        w_nan = resp[mask_nan].sum()
        w_all = resp.sum()
        # update missing probability
        self.missp = (w_nan + 1) / (w_all + 1.01)
        # update observed-category probs
        mask_obs = ~mask_nan
        if mask_obs.any():
            weights = resp[mask_obs]
            cats = data[mask_obs]
            counts: Dict[Any, float] = {}
            #tot = weights.sum() + 1e-12
            p_unob = 1./(2. + weights.sum())
            k = len(cats.unique())
            f_unob = p_unob/k
            for cat in cats.unique():
                counts[cat] = float((weights[cats == cat].sum() + 1 / k)/(weights.sum() + 1) - f_unob)
            self.probs = counts
        else:
            # no observed data: keep previous probs
            pass

    def mean(self) -> Any:
        """
        Modal category—i.e. the category with highest P(cat).
        """
        return max(self.probs.items(), key=lambda kv: kv[1])[0]


class OrderedDist(Distribution):
    """
    Discretized normal over integers minv..maxv, with missing probability.
    """

    def __init__(self, missp: float, minv: int, maxv: int, mu: float, var: float):
        self.missp = missp
        self.minv = minv
        self.maxv = maxv
        self.mu = mu
        self.var = var
    
    @property
    def num_params(self):
        # missp, mu, var
        return 3

    @classmethod
    def initialize_components(
        cls, data: pd.Series, M: int, rng: np.random.RandomState
    ) -> List["OrderedDist"]:
        mn, mx = int(data.dropna().min()), int(data.dropna().max())
        comps: List[OrderedDist] = []
        for _ in range(M):
            missp = rng.rand() * 0.5
            mu = rng.uniform(mn, mx)
            var = ((mx - mn) / (2 * M)) ** 2 + 1e-6
            comps.append(OrderedDist(missp, mn, mx, mu, var))
        return comps

    def _pmf(self) -> np.ndarray:
        xs = np.arange(self.minv, self.maxv + 1)
        pdf = stats.norm(loc=self.mu, scale=np.sqrt(self.var)).pdf(xs)
        pdf_sum = pdf.sum() if pdf.sum() > 0 else np.ones_like(pdf)
        return pdf / pdf_sum

    def loglike(self, data: pd.Series, miss_inform: bool = True) -> np.ndarray:
        N = len(data)
        if miss_inform:
            ll = np.full(N, np.log(self.missp))
        else:
            ll = np.full(N, 0.0)
        mask = ~data.isna()
        if mask.any():
            pmf = self._pmf()
            idx = (data[mask] - self.minv).astype(int).clip(0, len(pmf)-1)
            N_nm = len(mask)
            pv = pmf[idx]*N_nm + 1
            pv = pv/np.sum(pv)
            if miss_inform:
                ll[mask] = np.log(1 - self.missp) + np.log(pv)
            else:
                ll[mask] = np.log(pv)
        return ll

    def sample(self, rng: np.random.RandomState, size: int = 1) -> List[Optional[int]]:
        pmf = self._pmf()
        xs = np.arange(self.minv, self.maxv + 1)
        out: List[Optional[int]] = []
        for _ in range(size):
            if rng.rand() < self.missp:
                out.append(None)
            else:
                out.append(int(rng.choice(xs, p=pmf)))
        return out

    def m_step(self, data: pd.Series, resp: np.ndarray) -> None:
        mask_nan = data.isna()
        w_nan = resp[mask_nan].sum()
        w_all = resp.sum()
        self.missp = (w_nan + 1) / (w_all + 1.01)
        mask = ~mask_nan
        if mask.any():
            vals = data[mask].astype(float)
            w = resp[mask]
            mu = float((w * vals).sum() / (w.sum()))
            sm = (np.std(data)/100)**2
            var = sm + ((w * (vals - mu) ** 2).sum() / (w.sum()))
            self.mu = mu
            self.var = var

    def mean(self) -> float:
        """
        Returns E[X] under the discretized‐normal pmf,
        i.e. sum_x x * P(X=x), ignoring the missing‐mass.
        """
        # integer support
        xs = np.arange(self.minv, self.maxv + 1)
        pmf = self._pmf()  # this sums to 1 over xs
        # compute expectation
        return float(np.dot(xs, pmf))


class RealDist(Distribution):
    """
    Gaussian on ℝ with a missing mass.
    """

    def __init__(self, missp: float, mu: float, var: float):
        self.missp = missp
        self.mu = mu
        self.var = var
    
    @property
    def num_params(self):
        # missp, mu, var
        return 3

    @classmethod
    def initialize_components(
        cls, data: pd.Series, M: int, rng: np.random.RandomState
    ) -> List["RealDist"]:
        vals = data.dropna().astype(float)
        dmin, dmax = vals.min(), vals.max()
        comps: List[RealDist] = []
        for _ in range(M):
            missp = rng.rand() * 0.5
            mu = rng.uniform(dmin, dmax)
            var = ((dmax - dmin) / (2*M))**2 + 1e-6
            comps.append(RealDist(missp, mu, var))
        return comps

    def loglike(self, data: pd.Series, miss_inform: bool = True) -> np.ndarray:
        arr = data.values.astype(float)
        if miss_inform:
            ll = np.full_like(arr, fill_value=np.log(self.missp), dtype=float)
        else:
            ll = np.full_like(arr, fill_value=0, dtype=float)
        mask = ~np.isnan(arr)
        if mask.any():
            if miss_inform:
                ll[mask] = (
                    np.log(1 - self.missp)
                    + stats.norm(self.mu, np.sqrt(self.var)).logpdf(arr[mask])
                )
            else:
                ll[mask] = (
                    stats.norm(self.mu, np.sqrt(self.var)).logpdf(arr[mask])
                )
        return ll

    def sample(self, rng: np.random.RandomState, size: int = 1) -> List[Optional[float]]:
        out: List[Optional[float]] = []
        for _ in range(size):
            if rng.rand() < self.missp:
                out.append(None)
            else:
                out.append(float(rng.normal(self.mu, np.sqrt(self.var))))
        return out

    def m_step(self, data: pd.Series, resp: np.ndarray) -> None:
        arr = data.values.astype(float)
        mask_nan = np.isnan(arr)
        w_nan = resp[mask_nan].sum()
        w_all = resp.sum()
        self.missp = (w_nan + 1) / (w_all + 1.01)
        mask = ~mask_nan
        if mask.any():
            w = resp[mask]
            x = arr[mask]
            mu = float((w * x).sum() / (w.sum()))
            sm = (np.std(data)/100)**2
            var = sm + ((w * (x - mu) ** 2).sum() / (w.sum()))
            self.mu = mu
            self.var = var
            
    def mean(self) -> float:
        """
        Returns the conditional mean of the real‐valued part:
          E[X | observed] = mu

        If you need the unconditional mean (i.e. counting the missing
        mass as zero), use (1 - self.missp) * self.mu.
        """
        return float(self.mu)

class ZeroInflatedGammaDist(Distribution):
    """
    Data support: {0} U (0, ∞).  With missing mass.
    """

    def __init__(self, missp: float, p_zero: float, shape: float, scale: float):
        self.missp = missp
        self.p_zero = p_zero
        self.shape = shape   # k
        self.scale = scale   # θ
    
    @property
    def num_params(self):
        # missp, p_zero, shape, scale
        return 4

    @classmethod
    def initialize_components(
        cls, data: pd.Series, M: int, rng: np.random.RandomState
    ) -> List["ZeroInflatedGammaDist"]:
        comps: List[ZeroInflatedGammaDist] = []
        vals = data.dropna().astype(float)
        for _ in range(M):
            missp = rng.rand() * 0.5
            pz = rng.rand() * 0.5
            # rough method-of-moments on positive part
            pos = vals[vals > 0]
            mean = float(pos.mean()) if len(pos) else 1.0
            var = float(pos.var()) + 1e-6
            k = mean**2 / var
            θ = var / mean
            comps.append(ZeroInflatedGammaDist(missp, pz, k, θ))
        return comps

    def loglike(self, data: pd.Series, miss_inform: bool = True) -> np.ndarray:
        arr = data.values.astype(float)
        N = len(arr)
        if miss_inform:
            ll = np.full(N, np.log(self.missp))
        else:
            ll = np.full(N, 0.0)
        mask_obs = ~np.isnan(arr)
        if mask_obs.any():
            obs = arr[mask_obs]
            if miss_inform:
                ll[mask_obs] = np.log(1 - self.missp)
            else:
                ll[mask_obs] = 0
            # zero case
            zero_mask = obs == 0
            ll[mask_obs][zero_mask] += np.log(self.p_zero)
            # positive case
            pos_mask = obs > 0
            ll[mask_obs][pos_mask] += (
                np.log(1 - self.p_zero)
                + stats.gamma(self.shape, scale=self.scale).logpdf(obs[pos_mask])
            )
        return ll

    def sample(self, rng: np.random.RandomState, size: int = 1) -> List[Optional[float]]:
        out: List[Optional[float]] = []
        for _ in range(size):
            if rng.rand() < self.missp:
                out.append(None)
            else:
                if rng.rand() < self.p_zero:
                    out.append(0.0)
                else:
                    out.append(float(rng.gamma(self.shape, self.scale)))
        return out

    def m_step(self, data: pd.Series, resp: np.ndarray) -> None:
        arr = data.values.astype(float)
        mask_nan = np.isnan(arr)
        w_nan = resp[mask_nan].sum()
        w_all = resp.sum()
        self.missp = (w_nan + 1) / (w_all + 1.01)

        # zeros vs positives
        mask_obs = ~mask_nan
        obs = arr[mask_obs]
        w_obs = resp[mask_obs]
        if len(obs):
            zero_mask = obs == 0
            w_zero = w_obs[zero_mask].sum()
            w_pos = w_obs.sum() - w_zero
            self.p_zero = (w_zero + 1) / (w_obs.sum() + 1.01)

            # update gamma via method-of-moments on positives
            if w_pos > 0:
                x_pos = obs[~zero_mask]
                wpos = w_obs[~zero_mask]
                mean = float((wpos * x_pos).sum() / wpos.sum())
        
                s = np.log(mean) - (wpos * np.log(x_pos)).sum()/wpos.sum()
                if s == 0:
                    sm = (np.std(data)/100)**2
                    k = mean**2 / sm
                    θ = sm / mean
                else:
                    k = (3 - s + np.sqrt((s - 3)**2 + 14*s))/(12*s)
                    θ = mean/k

                #var  = float((wpos * (x_pos - mean)**2).sum() / wpos.sum()) + 1e-6
                #k = mean**2 / var
                #θ = var / mean
                #self.shape = max(k, 1e-3)
                #self.scale = max(θ, 1e-6)
                self.shape = k
                self.scale = θ

    def mean(self) -> float:
        """
        Conditional mean of X given observed (i.e. not missing):
          E[X | observed]
            = P(X=0 | observed)*0
              + P(X>0 | observed)*E[Gamma(shape,scale)]
            = (1 - p_zero) * (shape * scale)

        To get the unconditional mean (including missing‐mass treated as zero),
        use (1 - self.missp) * self.mean().
        """
        # gamma‐part mean = shape * scale
        return float((1 - self.p_zero) * (self.shape * self.scale))


class InflatedLogisticDist(Distribution):
    """
    Support: {1} U (0,1).  Mixture of a point mass at 1 and logistic( Normal(μ,σ²) ).
    Plus missing mass.
    """

    def __init__(self, missp: float, p_one: float, mu: float, var: float):
        self.missp = missp
        self.p_one = p_one
        self.mu = mu
        self.var = var

    @property
    def num_params(self):
        # missp, p_zero, mu, var
        return 4

    @classmethod
    def initialize_components(
        cls, data: pd.Series, M: int, rng: np.random.RandomState
    ) -> List["InflatedLogisticDist"]:
        comps: List[InflatedLogisticDist] = []
        vals = data.dropna().astype(float)
        for _ in range(M):
            missp = rng.rand() * 0.5
            po = rng.rand() * 0.5
            # logistic latent has mean 0 var=1 as init
            mu = 0.0
            var = 1.0
            comps.append(InflatedLogisticDist(missp, po, mu, var))
        return comps

    def loglike(self, data: pd.Series, miss_inform: bool = True) -> np.ndarray:
        arr = data.values.astype(float)
        N = len(arr)
        if miss_inform:
            ll = np.full(N, np.log(self.missp))
        else:
            ll = np.full(N, 0.0)
        mask = ~np.isnan(arr)
        if mask.any():
            obs = arr[mask]
            if miss_inform:
                ll[mask] = np.log(1 - self.missp)
            else:
                ll[mask] = 0
            # ones
            one_mask = obs == 1
            ll[mask][one_mask] += np.log(self.p_one)
            # fractional part
            frac_mask = (obs < 1) & (obs >= 0)
            if frac_mask.any():
                y = obs[frac_mask]
                # invert logistic
                z = np.log(y/(1-y))
                ll[mask][frac_mask] += (
                    np.log(1 - self.p_one)
                    + stats.norm(self.mu, np.sqrt(self.var)).logpdf(z)
                    - (np.log(y) + np.log(1-y))  # jacobian of logit
                )
        return ll

    def sample(self, rng: np.random.RandomState, size: int = 1) -> List[Optional[float]]:
        out: List[Optional[float]] = []
        for _ in range(size):
            if rng.rand() < self.missp:
                out.append(None)
            else:
                if rng.rand() < self.p_one:
                    out.append(1.0)
                else:
                    z = rng.normal(self.mu, np.sqrt(self.var))
                    out.append(float(sigmoid(z)))
        return out

    def m_step(self, data: pd.Series, resp: np.ndarray) -> None:
        arr = data.values.astype(float)
        mask_nan = np.isnan(arr)
        w_nan = resp[mask_nan].sum()
        w_all = resp.sum()
        self.missp = (w_nan + 1) / (w_all + 1.01)

        mask = ~mask_nan
        if not mask.any():
            return

        obs = arr[mask]
        w_obs = resp[mask]
        # ones vs fractional
        mask_one = obs == 1
        w_one = w_obs[mask_one].sum()
        w_frac = w_obs.sum() - w_one
        self.p_one = (w_one + 1) / (w_obs.sum() + 1.01)    # ensure not 0 or 1

        if w_frac > 0:
            y = obs[~mask_one]
            wfr = w_obs[~mask_one]
            # logit transform
            z = np.log(y/(1-y))
            mu = float((wfr * z).sum() / wfr.sum())
            var = float((wfr * (z - mu)**2).sum() / wfr.sum()) + 0.001
            self.mu = mu
            self.var = var

    def mean(self) -> float:
        E_frac = expit(self.mu / np.sqrt(1 + (np.pi**2/3)*self.var))

        E_cond = self.p_one + (1 - self.p_one) * E_frac
        return float(E_cond)
