"""Fused Bernoulli likelihood arithmetic for the fixed-design validation.

The Newton proposal, expanded M-step and importance integrals are unchanged.
Only the dense likelihood/score reduction is fused here.
"""
import math

import numpy as np
from numba import njit


@njit(cache=True)
def binary_mass(eta, y, mask):
    n, m, T = eta.shape
    out = np.empty((n,m))
    for i in range(n):
        for j in range(m):
            val = 0.
            for t in range(T):
                if mask[i,t]:
                    x = (1.-2*y[i,t])*eta[i,j,t]
                    val -= max(x,0.)+math.log1p(math.exp(-abs(x)))
            out[i,j] = val
    return out


@njit(cache=True)
def binary_weighted(eta, y, mask, weights):
    n, m, T = eta.shape
    val = 0.
    for i in range(n):
        for j in range(m):
            mass = 0.
            for t in range(T):
                if mask[i,t]:
                    x = (1.-2*y[i,t])*eta[i,j,t]
                    a = math.exp(-abs(x))
                    mass -= max(x,0.)+math.log1p(a)
                    # Derivative of -softplus(x) with respect to eta.
                    prob = 1./(1.+a) if x>=0 else a/(1.+a)
                    eta[i,j,t] = weights[i,j]*(2*y[i,t]-1.)*prob
                else:
                    eta[i,j,t] = 0.
            val += weights[i,j]*mass
    return val
