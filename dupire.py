import numpy as np
from scipy.interpolate import RectBivariateSpline
from black_scholes import bs_call_from_iv

def build_iv_spline(strikes, maturities, iv_surface):
    """
    Fit a bicubic spline to the IV surface.
    Returns an interpolation function iv_interp(K, T).
    """
    iv_clean = np.where(np.isnan(iv_surface), 0, iv_surface)
    spline   = RectBivariateSpline(strikes, maturities, iv_clean, kx=3, ky=3)

    def iv_interp(K, T):
        K = np.clip(K, strikes[0],    strikes[-1])
        T = np.clip(T, maturities[0], maturities[-1])
        return float(spline(K, T)[0, 0])

    return iv_interp


def dupire_local_vol(K, T, S0, r, iv_interp, dK=2.0, dT=1/52):
    """
    Compute Dupire local volatility at (K,T) via finite differences
    on the smoothed BS call price surface.

    Dupire formula:
        sigma_loc^2 = (dC/dT) / (0.5 * K^2 * d2C/dK2)

    Parameters
    ----------
    K        : strike
    T        : maturity
    S0       : initial asset price
    r        : risk-free rate
    iv_interp: interpolation function from build_iv_spline
    dK       : finite difference step in strike direction
    dT       : finite difference step in maturity direction

    Returns
    -------
    local vol : float (or np.nan if numerically unstable)
    """
    def C(k, t):
        return bs_call_from_iv(S0, k, t, r, iv_interp)

    # Prices for finite differences
    C_mid  = C(K,      T     )
    C_up_T = C(K,      T + dT)
    C_dn_T = C(K,      T - dT)
    C_up_K = C(K + dK, T     )
    C_dn_K = C(K - dK, T     )

    # Central difference approximations
    dC_dT   = (C_up_T - C_dn_T) / (2 * dT)
    d2C_dK2 = (C_up_K - 2*C_mid + C_dn_K) / (dK**2)

    numerator   = dC_dT
    denominator = 0.5 * K**2 * d2C_dK2

    # Both must be positive for a valid local vol
    if denominator <= 1e-10 or numerator <= 1e-10:
        return np.nan

    lv = np.sqrt(numerator / denominator)

    # Clip to reasonable vol range
    if lv < 0.01 or lv > 1.0:
        return np.nan

    return lv


def price_option_dupire(K_target, T_target, S0, r, iv_interp,
                        strikes, maturities,
                        N_paths=50_000, N_steps=252):
    """
    Price a European call under the Dupire local vol model via MC.

    At each timestep the asset evolves as:
        dS = r*S*dt + sigma_loc(S_mean, t)*S*dW

    Parameters
    ----------
    K_target  : option strike
    T_target  : option maturity
    S0        : initial asset price
    r         : risk-free rate
    iv_interp : interpolation function from build_iv_spline
    strikes   : strike grid (for clipping)
    maturities: maturity grid (for clipping)
    N_paths   : number of MC paths
    N_steps   : number of time steps

    Returns
    -------
    price : float
    se    : float — standard error
    """
    dt      = T_target / N_steps
    sqrt_dt = np.sqrt(dt)
    t_grid  = np.linspace(0, T_target, N_steps + 1)

    rng = np.random.default_rng(seed=42)
    Z   = rng.standard_normal((N_paths, N_steps))

    S = np.full(N_paths, float(S0))

    for i in range(N_steps):
        T_remaining = T_target - t_grid[i]

        if T_remaining < 1/365:
            break

        # Clamp to grid bounds
        K_proxy   = np.clip(np.mean(S), strikes[0],    strikes[-1])
        T_proxy   = np.clip(T_remaining, maturities[0], maturities[-1])

        # Look up local vol — fallback to IV if Dupire fails
        sigma_loc = dupire_local_vol(K_proxy, T_proxy, S0, r, iv_interp)
        if np.isnan(sigma_loc) or sigma_loc <= 0:
            sigma_loc = iv_interp(K_proxy, T_proxy)

        # Euler-Maruyama step
        S = S * (1 + r * dt + sigma_loc * sqrt_dt * Z[:, i])
        S = np.maximum(S, 0.0)

    payoffs  = np.maximum(S - K_target, 0.0)
    discount = np.exp(-r * T_target)
    price    = discount * np.mean(payoffs)
    se       = discount * np.std(payoffs) / np.sqrt(N_paths)
    return price, se