"""
blocks.py – DAG-ordered block functions for the HANC Housing Model.

Each block reads inputs (from unknowns, shocks, or outputs of earlier blocks)
and writes outputs in-place.  All path arrays have shape (T, 1).

DAG order:
  1. production_firm   :  Gamma, K_tilde, L_tilde  →  rK, w, Y
  2. housing_investment :  H_u, H_r                 →  IH_u, IH_r
  3. construction_firm  :  rK, w, IH_u, IH_r        →  q_u, q_r, K_u, L_u, K_r, L_r
  4. mutual_fund        :  K_tilde, K_u, K_r, rK    →  K, A, r
  5. hh                 :  r, w, q_u, q_r            →  A_hh, C_hh, H_u_hh, H_r_hh
  6. market_clearing    :  ...                       →  clearing_A, clearing_L,
                                                        clearing_H_u, clearing_H_r, ...
"""

import numpy as np
import numba as nb

from GEModelTools import lag, lead


# ==========================================================================
# 1. Production firm (final-goods sector)
# ==========================================================================

@nb.njit
def production_firm(par, ini, ss, Gamma, K_tilde, L_tilde, rK, w, Y):
    """Cobb-Douglas final goods: Y = Gamma * K_tilde^alpha * L_tilde^(1-alpha)."""

    rK[:] = par.alpha * Gamma * (K_tilde / L_tilde) ** (par.alpha - 1.0)
    w[:]  = (1.0 - par.alpha) * Gamma * (K_tilde / L_tilde) ** par.alpha
    Y[:]  = Gamma * K_tilde ** par.alpha * L_tilde ** (1.0 - par.alpha)


# ==========================================================================
# 2. Housing investment (law of motion for housing stocks)
# ==========================================================================

@nb.njit
def housing_investment(par, ini, ss, H_u, H_r, IH_u, IH_r):
    """IH_j = H_j - (1 - delta_H) * H_j(-1).  In steady state: IH = delta_H * H."""

    IH_u[:] = H_u - (1.0 - par.delta_H) * lag(ini.H_u, H_u)
    IH_r[:] = H_r - (1.0 - par.delta_H) * lag(ini.H_r, H_r)


# ==========================================================================
# 3. Construction firm (housing-construction sector)
#    Given IH_j, rK, w  →  q_j, K_j, L_j
#    Matches the steady-state formula in steady_state.py (line ~620).
# ==========================================================================

@nb.njit
def construction_firm(par, ini, ss, rK, w, IH_u, IH_r,
                      q_u, q_r, K_u, L_u, K_r, L_r):
    """Zero-profit construction with Cobb-Douglas in (K, L, X).

    Production:  IH_j = K_j^mu1 * L_j^mu2 * X_j^(1-mu1-mu2)
    FOCs:        K_j  = q_j * mu1 * IH_j / rK
                 L_j  = q_j * mu2 * IH_j / w
    Combining gives q_j as a function of IH_j, rK, w, X_j.
    """

    mu_1 = par.mu_1
    mu_2 = par.mu_2
    c    = 1.0 - mu_1 - mu_2          # land share

    # Floor IH at a tiny positive value to avoid NaN from negative^(fractional)
    IH_u_safe = np.maximum(IH_u, 1e-12)
    IH_r_safe = np.maximum(IH_r, 1e-12)

    # a. Housing prices from zero-profit + FOC (same formula as ss.q_u_model)
    q_u[:] = ((IH_u_safe * (rK / mu_1) ** (mu_1 / c)
                          * (w  / mu_2) ** (mu_2 / c)
                          * par.X_u)) ** (c / (mu_1 + mu_2))

    q_r[:] = ((IH_r_safe * (rK / mu_1) ** (mu_1 / c)
                          * (w  / mu_2) ** (mu_2 / c)
                          * par.X_r)) ** (c / (mu_1 + mu_2))

    # b. Factor demands from FOCs
    K_u[:] = q_u * mu_1 * IH_u_safe / rK
    K_r[:] = q_r * mu_1 * IH_r_safe / rK
    L_u[:] = q_u * mu_2 * IH_u_safe / w
    L_r[:] = q_r * mu_2 * IH_r_safe / w


# ==========================================================================
# 4. Mutual fund (asset market / capital aggregation)
# ==========================================================================

@nb.njit
def mutual_fund(par, ini, ss, K_tilde, K_u, K_r, rK, K, A, r):
    """K = K_tilde + K_u + K_r ;  A = K ;  r = rK - delta."""

    K[:] = K_tilde + K_u + K_r
    A[:] = K
    r[:] = rK - par.delta


# ==========================================================================
# 5. Market clearing
# ==========================================================================

@nb.njit
def market_clearing(par, ini, ss,
                    A, A_hh, K, Y, C_hh,
                    K_tilde, K_u, K_r, L_tilde, L_u, L_r,
                    H_u, H_r, H_u_hh, H_r_hh,
                    I, clearing_A, clearing_L, clearing_Y,
                    clearing_H_u, clearing_H_r):
    """Compute market-clearing residuals."""

    clearing_A[:]   = A - A_hh
    clearing_L[:]   = 1.0 - L_tilde - L_u - L_r
    clearing_H_u[:] = H_u - H_u_hh
    clearing_H_r[:] = H_r - H_r_hh
    I[:]            = K - (1.0 - par.delta) * lag(ini.K, K)
    clearing_Y[:]   = Y - C_hh - I