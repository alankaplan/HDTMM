# hdtmm/utils.py
from typing import Optional

import numpy as np
from scipy.special import logsumexp as _lse


def logsumexp(a: np.ndarray, axis: int = -1, keepdims: bool = False) -> np.ndarray:
    """
    Stable log-sum-exp along the specified axis.
    """
    return _lse(a, axis=axis, keepdims=keepdims)


def normalize_log_probs(logp: np.ndarray, axis: int = -1) -> np.ndarray:
    """
    Given an array of log-unnormalized probabilities, return normalized probabilities
    (in the linear domain) along the given axis.
    """
    lse = logsumexp(logp, axis=axis, keepdims=True)
    return np.exp(logp - lse)


def rand_simplex(n: int, rng: np.random.RandomState) -> np.ndarray:
    """
    Draw a random probability vector of length n (uniform on the simplex).
    """
    x = rng.rand(n)
    return x / x.sum()


def sigmoid(x: np.ndarray) -> np.ndarray:
    """
    Numerically stable logistic sigmoid.
    """
    return 1.0 / (1.0 + np.exp(-x))


def ensure_array(x, dtype=None, ndmin=1):
    """
    Utility to wrap a scalar/list into an ndarray.
    """
    return np.array(x, dtype=dtype, ndmin=ndmin)
