import numpy as np
from scipy.integrate import quad
from concurrent.futures import ThreadPoolExecutor

def heston_char_func(phi, S0, v0, kappa, theta, xi, rho, r, T, j):
    """
    Heston characteristic function.
    j=1 : asset measure
    j=2 : risk-neutral measure
    """
    if j == 1:
        u = 0.5
        b = kappa - rho * xi
    else:
        u = -0.5
        b = kappa

    a     = kappa * theta
    x     = np.log(S0)
    d     = np.sqrt((rho * xi * 1j * phi - b)**2 - xi**2 * (2 * u * 1j * phi - phi**2))
    g     = (b - rho * xi * 1j * phi + d) / (b - rho * xi * 1j * phi - d)
    C     = (r * 1j * phi * T
             + (a / xi**2) * ((b - rho * xi * 1j * phi + d) * T
             - 2 * np.log((1 - g * np.exp(d * T)) / (1 - g))))
    D     = ((b - rho * xi * 1j * phi + d) / xi**2
             * (1 - np.exp(d * T)) / (1 - g * np.exp(d * T)))

    return np.exp(C + D * v0 + 1j * phi * x)


def heston_price(S0, K, T, r, v0, kappa, theta, xi, rho, N=100):
    """
    Semi-analytical European call price under the Heston model.
    Uses Gil-Pelaez Fourier inversion of the characteristic function.

    Parameters
    ----------
    S0    : initial asset price
    K     : strike
    T     : maturity in years
    r     : risk-free rate
    v0    : initial variance
    kappa : mean reversion speed
    theta : long-run variance
    xi    : vol-of-vol
    rho   : correlation

    Returns
    -------
    call price : float
    """
    # Gauss-Laguerre nodes and weights
    phi_nodes, weights = np.polynomial.laguerre.laggauss(N)

    def P_j(j):
        total = 0.0
        for phi, w in zip(phi_nodes, weights):
            phi = phi + 1e-6    # avoid phi=0
            cf  = heston_char_func(phi, S0, v0, kappa, theta, xi, rho, r, T, j)
            val = np.exp(-1j * phi * np.log(K)) * cf / (1j * phi)
            # Gauss-Laguerre includes e^(-phi) weight, so multiply back
            total += w * np.exp(phi) * np.real(val)
        return 0.5 + total / np.pi

    P1 = P_j(1)
    P2 = P_j(2)

    intrinsic = max(S0 - K * np.exp(-r * T), 0.0)
    price     = S0 * P1 - K * np.exp(-r * T) * P2
    return max(price, intrinsic)


def simulate_heston_path(
    S0=200.0, v0=0.04, kappa=1.5, theta=0.04,
    xi=0.3, rho=-0.7, r=0.05,
    T=1.0, N_steps=252, seed=None
):
    """
    Simulate a single realisation of the Heston model via Euler-Maruyama.

    Parameters
    ----------
    S0     : initial asset price
    v0     : initial variance
    kappa  : mean-reversion speed
    theta  : long-run variance
    xi     : vol-of-vol
    rho    : correlation between asset and variance Brownian motions
    r      : risk-free rate (used as drift)
    T      : time horizon in years
    N_steps: number of time steps
    seed   : random seed for reproducibility

    Returns
    -------
    t : np.ndarray of shape (N_steps+1,) — time grid
    S : np.ndarray of shape (N_steps+1,) — asset price path
    v : np.ndarray of shape (N_steps+1,) — variance path
    """
    dt      = T / N_steps
    sqrt_dt = np.sqrt(dt)

    rng = np.random.default_rng(seed)
    Z1  = rng.standard_normal(N_steps)
    Z2  = rng.standard_normal(N_steps)

    dW_S = Z1
    dW_v = rho * Z1 + np.sqrt(1 - rho**2) * Z2

    S = np.empty(N_steps + 1)
    v = np.empty(N_steps + 1)
    S[0], v[0] = S0, v0

    for i in range(N_steps):
        v_pos  = max(v[i], 0.0)
        sqrt_v = np.sqrt(v_pos)
        v[i+1] = v[i] + kappa * (theta - v[i]) * dt + xi * sqrt_v * sqrt_dt * dW_v[i]
        S[i+1] = S[i] + r * S[i] * dt               + sqrt_v * S[i] * sqrt_dt * dW_S[i]

    t = np.linspace(0, T, N_steps + 1)
    return t, S, v


def heston_price_grid(strikes_cal, maturities_cal, S0, r, v0, kappa, theta, xi, rho):
    """
    Price a grid of options under the Heston model efficiently.
    Used during calibration to avoid repeated function call overhead.

    Parameters
    ----------
    strikes_cal   : 1D array of strikes
    maturities_cal: 1D array of maturities
    S0            : initial asset price
    r             : risk-free rate
    v0, kappa, theta, xi, rho : Heston parameters

    Returns
    -------
    prices : 2D array of shape (len(strikes_cal), len(maturities_cal))
    """
    prices = np.zeros((len(strikes_cal), len(maturities_cal)))
    for j, T in enumerate(maturities_cal):
        for i, K in enumerate(strikes_cal):
            prices[i, j] = heston_price(
                S0=S0, K=K, T=T, r=r,
                v0=v0, kappa=kappa, theta=theta, xi=xi, rho=rho
            )
    return prices


def heston_price_grid_parallel(strikes_cal, maturities_cal, S0, r,
                                v0, kappa, theta, xi, rho):
    """
    Price a grid of options in parallel using ThreadPoolExecutor.
    Significantly faster than sequential pricing for calibration.
    """
    # Build list of all (K, T) combinations
    tasks = [(K, T) for T in maturities_cal for K in strikes_cal]

    def price_one(args):
        K, T = args
        return heston_price(S0=S0, K=K, T=T, r=r,
                            v0=v0, kappa=kappa, theta=theta,
                            xi=xi, rho=rho)

    with ThreadPoolExecutor() as executor:
        results = list(executor.map(price_one, tasks))

    # Reshape back to (n_strikes, n_maturities)
    prices = np.array(results).reshape(len(maturities_cal), len(strikes_cal)).T
    return prices