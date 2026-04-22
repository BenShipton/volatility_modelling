import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq

def bs_call(S, K, T, r, sigma):
    """Black-Scholes European call price."""
    if sigma <= 0 or T <= 0:
        return max(S - K, 0.0)
    d1 = (np.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    return S*norm.cdf(d1) - K*np.exp(-r*T)*norm.cdf(d2)

def bs_call_from_iv(S0, K, T, r, iv_interp_func):
    """BS call price at (K,T) using interpolated IV surface."""
    sigma = iv_interp_func(K, T)
    if sigma <= 0:
        return max(S0 - K*np.exp(-r*T), 0.0)
    return bs_call(S0, K, T, r, sigma)