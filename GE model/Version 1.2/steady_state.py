"""
steady_state.py

Manual steady state computation for HANCHousingModel.
Adapted from 0_Stationary-Equilibrium-Manually.ipynb approach.

Structure follows the notebook:
1. solve_hh_ss() - Solve household policies (wraps DC-EGM solver)
2. simulate_hh_ss() - Compute stationary distribution (histogram method)
3. compute_aggregates() - Integrate to get A_hh, C_hh, etc.
4. supply_side() - Compute production and prices directly from equations
5. find_ss() - Root finding on asset market clearing (like brentq in notebook)

"""

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm
from scipy.sparse import coo_matrix, csr_matrix
import household_problem

try:
    from numba import njit
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    print("Warning: Numba not available. Install with 'pip install numba' for 5-10x speedup.")
    # Fallback decorator that does nothing
    def njit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]):
            return args[0]
        return lambda f: f


# ==========================================
# NUMBA-OPTIMIZED HELPERS
# ==========================================

@njit
def cash_on_hand_numba(a_today, z_shock, idc_current, idc_next, r, w, q_u, q_r,
                       inc0, inc1, inc2, zeta, h_u, h_r, age):
    """Numba-optimized cash-on-hand computation."""
    base = (1.0 + r) * a_today
    income = np.exp(inc0 + inc1 * age - inc2 * age**2 + z_shock)
    
    adj_cost = 0.0
    if idc_current != idc_next:
        adj_cost = zeta * (h_u * q_u + h_r * q_r)
    
    return base + income - adj_cost


@njit
def build_transition_coo(
    a_policy, pr_urban, z_trans, m_grid, quad_weights, quad_z,
    r, w, q_u, q_r, cfloor, inc0, inc1, inc2, zeta, h_u, h_r, age,
    max_transitions
):
    """
    Build COO sparse matrix components for transition operator.
    
    Returns: (rows, cols, data, nnz)
    """
    Nz, Nh, Nm = a_policy.shape
    
    # Pre-allocate arrays (estimate max size)
    rows = np.zeros(max_transitions, dtype=np.int32)
    cols = np.zeros(max_transitions, dtype=np.int32)
    data = np.zeros(max_transitions, dtype=np.float64)
    
    nnz = 0  # Number of non-zeros
    
    for i_z in range(Nz):
        for i_h in range(Nh):
            for i_m in range(Nm):
                
                col = i_z * Nh * Nm + i_h * Nm + i_m
                a_next = a_policy[i_z, i_h, i_m]
                
                pr_u = pr_urban[i_z, i_h, i_m]
                pr_r = 1.0 - pr_u
                
                for i_z_next in range(Nz):
                    
                    p_z = z_trans[i_z, i_z_next]
                    if p_z == 0.0:
                        continue
                    
                    # Rural choice (idc_next=0)
                    if pr_r > 0.0:
                        for i_shock in range(len(quad_z)):
                            w_shock = quad_weights[i_shock]
                            z_shock = quad_z[i_shock]
                            
                            m_next = cash_on_hand_numba(
                                a_next, z_shock, i_h, 0, r, w, q_u, q_r,
                                inc0, inc1, inc2, zeta, h_u, h_r, age
                            )
                            m_next = max(cfloor, m_next)
                            
                            # Lottery interpolation
                            idx_lo = np.searchsorted(m_grid, m_next) - 1
                            idx_lo = max(0, min(idx_lo, Nm - 2))
                            idx_hi = idx_lo + 1
                            
                            denom = m_grid[idx_hi] - m_grid[idx_lo]
                            if denom > 0.0:
                                w_lo = (m_grid[idx_hi] - m_next) / denom
                            else:
                                w_lo = 1.0
                            
                            w_lo = max(0.0, min(w_lo, 1.0))
                            w_hi = 1.0 - w_lo
                            
                            mass = p_z * pr_r * w_shock
                            
                            row_lo = i_z_next * Nh * Nm + 0 * Nm + idx_lo
                            row_hi = i_z_next * Nh * Nm + 0 * Nm + idx_hi
                            
                            if nnz >= max_transitions - 1:
                                break  # Safety check
                            
                            rows[nnz] = row_lo
                            cols[nnz] = col
                            data[nnz] = mass * w_lo
                            nnz += 1
                            
                            rows[nnz] = row_hi
                            cols[nnz] = col
                            data[nnz] = mass * w_hi
                            nnz += 1
                    
                    # Urban choice (idc_next=1)
                    if pr_u > 0.0:
                        for i_shock in range(len(quad_z)):
                            w_shock = quad_weights[i_shock]
                            z_shock = quad_z[i_shock]
                            
                            m_next = cash_on_hand_numba(
                                a_next, z_shock, i_h, 1, r, w, q_u, q_r,
                                inc0, inc1, inc2, zeta, h_u, h_r, age
                            )
                            m_next = max(cfloor, m_next)
                            
                            # Lottery interpolation
                            idx_lo = np.searchsorted(m_grid, m_next) - 1
                            idx_lo = max(0, min(idx_lo, Nm - 2))
                            idx_hi = idx_lo + 1
                            
                            denom = m_grid[idx_hi] - m_grid[idx_lo]
                            if denom > 0.0:
                                w_lo = (m_grid[idx_hi] - m_next) / denom
                            else:
                                w_lo = 1.0
                            
                            w_lo = max(0.0, min(w_lo, 1.0))
                            w_hi = 1.0 - w_lo
                            
                            mass = p_z * pr_u * w_shock
                            
                            row_lo = i_z_next * Nh * Nm + 1 * Nm + idx_lo
                            row_hi = i_z_next * Nh * Nm + 1 * Nm + idx_hi
                            
                            if nnz >= max_transitions - 1:
                                break  # Safety check
                            
                            rows[nnz] = row_lo
                            cols[nnz] = col
                            data[nnz] = mass * w_lo
                            nnz += 1
                            
                            rows[nnz] = row_hi
                            cols[nnz] = col
                            data[nnz] = mass * w_hi
                            nnz += 1
    
    return rows[:nnz], cols[:nnz], data[:nnz], nnz


# ==========================================
# 1. HOUSEHOLD BLOCK - STEADY STATE
# ==========================================

def solve_hh_ss(model, do_print=False, tol=1e-6, max_iter=100):
    """
    Solve household problem in steady state by iterating DC-EGM until convergence.
    
    Parameters:
    - model: HANCHousingModel instance
    - do_print: print progress
    - tol: convergence tolerance for policy changes
    - max_iter: maximum iterations
    """
    
    par = model.par
    ss = model.ss
    sol = model.sol
    
    if do_print:
        print(f'Solving household problem with r={ss.r:.4f}, w={ss.w:.4f}')
        print(f'Housing prices: q_u={ss.q_u:.4f}, q_r={ss.q_r:.4f}')
    
    # Get policy dimensions
    Na = par.a_grid.size if hasattr(par, 'a_grid') else par.Na
    
    # Initialize policies if needed
    if not hasattr(sol, 'a') or sol.a is None or sol.a.size == 0:
        # Initialize with reasonable guess
        sol.a = np.zeros((par.Nfix, par.Nz, 2, Na))
        sol.c = np.zeros((par.Nfix, par.Nz, 2, Na))
        sol.pr_urban = np.zeros((par.Nfix, par.Nz, 2, Na))
    
    old_a = sol.a.copy()
    
    # Iterate backward solution until convergence
    it = 0
    while it < max_iter:
        
        # Solve DC-EGM once
        household_problem.solve_hh_backwards(model)
        
        # Check convergence
        max_diff = np.max(np.abs(sol.a - old_a))
        
        if do_print and it % 10 == 0:
            print(f'  Iteration {it}: max policy change = {max_diff:.2e}')
        
        if max_diff < tol:
            if do_print:
                print(f'Household policies converged in {it} iterations')
            break
        
        old_a = sol.a.copy()
        it += 1
    
    if it >= max_iter:
        print(f'WARNING: solve_hh_ss did not converge after {max_iter} iterations')


import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.stats import norm

def simulate_hh_ss(model, do_print=False, tol=1e-10, max_iter=10000):

    par = model.par
    ss = model.ss
    sol = model.sol

    Nz = par.Nz
    Nm = par.m_grid.size
    Nh = 2

    m_grid = par.m_grid
    z_trans = par.z_trans[0] if par.z_trans.ndim == 3 else par.z_trans

    # Policies (steady state)
    a_policy = sol.a[0]          # (Nz, Nh, Nm)
    pr_urban = sol.pr_urban[0]   # (Nz, Nh, Nm)

    # Quadrature
    quad_points = np.linspace(0.5/par.expn, 1-0.5/par.expn, par.expn)
    quad_weights = np.ones(par.expn)/par.expn
    quad_z = norm.ppf(quad_points) * par.sigma_psi

    hh = household_problem.HousingModel(model)

    # -------------------------------------------------
    # 1️⃣ Build sparse transition matrix P
    # -------------------------------------------------

    Nstate = Nz * Nh * Nm

    rows = []
    cols = []
    data = []

    def index(i_z, i_h, i_m):
        return i_z * Nh * Nm + i_h * Nm + i_m

    for i_z in range(Nz):
        for i_h in range(Nh):
            for i_m in range(Nm):

                col = index(i_z, i_h, i_m)
                a_next = a_policy[i_z, i_h, i_m]

                pr_u = pr_urban[i_z, i_h, i_m]
                pr_r = 1.0 - pr_u

                for i_z_next in range(Nz):

                    p_z = z_trans[i_z, i_z_next]
                    if p_z == 0:
                        continue

                    for idc_next, pr_h in ((0, pr_r), (1, pr_u)):
                        if pr_h == 0:
                            continue

                        for w_shock, z_shock in zip(quad_weights, quad_z):

                            m_next = hh._cash_on_hand(
                                0, a_next, z_shock,
                                i_h, idc_next,
                                ss.r, ss.w, ss.q_u, ss.q_r
                            )
                            m_next = max(par.cfloor, m_next)

                            # lottery
                            idx_lo = np.searchsorted(m_grid, m_next, side='right') - 1
                            idx_lo = np.clip(idx_lo, 0, Nm-2)
                            idx_hi = idx_lo + 1

                            denom = m_grid[idx_hi] - m_grid[idx_lo]
                            if denom > 0:
                                w_lo = (m_grid[idx_hi] - m_next) / denom
                            else:
                                w_lo = 1.0

                            w_lo = np.clip(w_lo, 0.0, 1.0)
                            w_hi = 1.0 - w_lo

                            mass = p_z * pr_h * w_shock

                            row_lo = index(i_z_next, idc_next, idx_lo)
                            row_hi = index(i_z_next, idc_next, idx_hi)

                            rows.append(row_lo)
                            cols.append(col)
                            data.append(mass * w_lo)

                            rows.append(row_hi)
                            cols.append(col)
                            data.append(mass * w_hi)

    P = coo_matrix((data, (rows, cols)), shape=(Nstate, Nstate))
    P = csr_matrix(P)

    if do_print:
        print("Transition matrix built.")

    # -------------------------------------------------
    # 2️⃣ Iterate distribution
    # -------------------------------------------------

    D = np.zeros(Nstate)

    # initial guess: uniform over m, ergodic over z
    for i_z in range(Nz):
        for i_h in range(Nh):
            for i_m in range(Nm):
                idx = index(i_z, i_h, i_m)
                D[idx] = par.z_ergodic[0, i_z] / (Nh * Nm)

    for it in range(max_iter):

        D_new = P @ D
        err = np.max(np.abs(D_new - D))

        if do_print and it % 100 == 0:
            print(f"Iter {it}, error = {err:.2e}")

        if err < tol:
            if do_print:
                print(f"Distribution converged in {it} iterations.")
            break

        D = D_new

    # reshape back
    ss.D = D.reshape((Nz, Nh, Nm))

    # Compute aggregates
    a_policy = sol.a[0]  # (Nz, Nh, Nm)
    c_policy = sol.c[0]

    ss.A_hh = np.sum(ss.D * a_policy)
    ss.C_hh = np.sum(ss.D * c_policy)

    # Housing aggregates
    ss.H_u_hh = np.sum(ss.D[:, 1, :]) * par.h_u
    ss.H_r_hh = np.sum(ss.D[:, 0, :]) * par.h_r

    if do_print:
        print(f'Aggregates: A_hh={ss.A_hh:.4f}, C_hh={ss.C_hh:.4f}')




def prepare_hh_ss(model):
    """
    Prepare household block for steady state computation.
    """
    pass


# ==========================================
# 2. GENERAL EQUILIBRIUM
# ==========================================

def household_ss(model, do_print=False, catch_errors=False):
    """
    Solve household block in steady state.
    
    This solves the household problem (iterating policies to convergence),
    then simulates the stationary distribution, and aggregates results.
    
    Parameters:
    - model: HANCHousingModel instance
    - do_print: print progress
    - catch_errors: if False, re-raise exceptions
    
    Returns:
    - A_hh, C_hh, H_u_hh, H_r_hh: aggregate household variables
    """
    
    ss = model.ss
    
    try:
        # 1. Solve household problem in steady state (iterate until policies converge)
        solve_hh_ss(model, do_print=do_print)
        
        # 2. Simulate distribution (iterate until distribution converges)
        simulate_hh_ss(model, do_print=do_print)
        
        # Extract aggregates
        A_hh = ss.A_hh
        C_hh = ss.C_hh
        H_u_hh = ss.H_u_hh
        H_r_hh = ss.H_r_hh
        
        return A_hh, C_hh, H_u_hh, H_r_hh
        
    except Exception as e:
        print(f"\nERROR in household_ss:")
        print(f"  Error: {e}")
        import traceback
        traceback.print_exc()
        
        if not catch_errors:
            raise
        else:
            return np.nan, np.nan, np.nan, np.nan


def supply_side(K, model, do_print=False):
    """
    Compute supply side given total capital K.
    
    Based on paper equations (1.14-1.17):
    - Production firm: Y_tilde = Gamma * K_tilde^alpha * L_tilde^(1-alpha)
    - FOCs: rK = alpha * Gamma * (K/L)^(alpha-1), w = (1-alpha) * Gamma * (K/L)^alpha
    - Interest rate: r = rK - delta
    
    Note: Instead of calling numba-decorated blocks.py functions (which don't accept 
    SimpleNamespace), we compute the equations directly. Blocks are for GEModelTools
    transition dynamics, not steady state.
    
    Parameters:
    - K: total capital in economy
    - model: HANCHousingModel instance
    - do_print: print progress
    
    Returns:
    - r, w, q_u, q_r: prices
    """
    
    par = model.par
    ss = model.ss
    
    ################################################################################
    # Check K is valid
    if not np.isfinite(K) or K <= 0:
        raise ValueError(f"Invalid capital K={K}")
    ################################################################################
    
    # Total labor (normalized)
    ss.L = 1.0
    
    # Set total factor productivity (from par or default)
    ss.Gamma = par.Gamma if hasattr(par, 'Gamma') else 1.0
    
    # Get parameters
    alpha = par.alpha if hasattr(par, 'alpha') else 1.0/3.0
    delta = par.delta if hasattr(par, 'delta') else 0.025
    
    # --- SIMPLIFIED VERSION: All capital in consumption production ---
    # For initial implementation, allocate all K to consumption production
    # TODO: Split K = K_tilde + K_u + K_r with construction sectors
    
    ss.K_tilde = K
    ss.L_tilde = ss.L
    
    # Production of consumption goods (equation 1.14)
    ss.Y_tilde = ss.Gamma * ss.K_tilde**alpha * ss.L_tilde**(1-alpha)
    
    # Factor prices from FOCs (equation 1.17)
    ss.rK = alpha * ss.Gamma * (ss.K_tilde / ss.L_tilde)**(alpha - 1.0)
    ss.w = (1.0 - alpha) * ss.Gamma * (ss.K_tilde / ss.L_tilde)**alpha
    
    # Interest rate (from capital accumulation equation 1.15)
    ss.r = ss.rK - delta
    
    # Housing prices (exogenous for now)
    # TODO: Endogenize with construction firms (equations 1.10-1.13)
    ss.q_u = par.q_u if hasattr(par, 'q_u') else 5.0
    ss.q_r = par.q_r if hasattr(par, 'q_r') else 1.0
    
    ################################################################################
    # Check computed prices are valid
    if not np.isfinite(ss.r) or not np.isfinite(ss.w):
        raise ValueError(f"Supply side produced invalid prices: r={ss.r}, w={ss.w}")
    ################################################################################
    
    if do_print:
        print(f'  Supply side: K={K:.4f} => r={ss.r:.4f}, w={ss.w:.4f}')
        print(f'  Production: Y_tilde={ss.Y_tilde:.4f}')
    
    return ss.r, ss.w, ss.q_u, ss.q_r


def obj_ss(x, model, method='direct', do_print=False):
    """
    Objective function for steady state root finding.
    
    Can search over K (method='direct') or beta (method='beta').
    
    Parameters:
    - x: search variable (K if direct, beta if beta method)
    - model: HANCHousingModel instance
    - method: 'direct' or 'beta'
    - do_print: print progress
    
    Returns:
    - ss.clearing_A: asset market clearing error (A_hh - K)
    """
    
    par = model.par
    ss = model.ss
    
    if method == 'direct':
        K = x
        ss.K = K
        ss.A = K
    elif method == 'beta':
        par.beta = x
        # K, r, w are already set from targets
    else:
        ################################################################################
        raise ValueError(f"Unknown method: {method}")
        ################################################################################
    
    # Compute supply side and household behavior
    if method == 'direct':
        # Get prices from capital
        r, w, q_u, q_r = supply_side(K, model, do_print=False)
        ss.r = r
        ss.w = w
        ss.q_u = q_u
        ss.q_r = q_r
    
    # Solve and simulate household
    A_hh, C_hh, H_u_hh, H_r_hh = household_ss(model, do_print=False, catch_errors=False)
    
    # Market clearing
    ss.clearing_A = A_hh - ss.K
    
    if do_print:
        if method == 'direct':
            print(f'  K={ss.K:.4f} => r={ss.r:.4f}, w={ss.w:.4f}')
        else:
            print(f'  beta={par.beta:.4f} => A_hh={A_hh:.4f}')
        print(f'  Clearing error: {ss.clearing_A:.6f}')
    
    return ss.clearing_A


def find_ss_direct(model, do_print=False, K_min=None, K_max=None):
    """
    Find steady state using direct K-guess method (root-find on K).

    Steps:
    1. Guess K
    2. Compute prices from production
    3. Solve household problem and stationary distribution
    4. Return K - A_hh and root-find for zero

    Parameters:
    - model: HANCHousingModel instance
    - do_print: print progress
    - K_min, K_max: bounds for K search
    """

    par = model.par
    ss = model.ss

    if K_min is None or K_max is None:
        if hasattr(par, 'K_ss_target') and par.K_ss_target is not None:
            K_min = 0.5 * par.K_ss_target
            K_max = 1.5 * par.K_ss_target
        else:
            K_min = 1e-2
            K_max = 50.0

    if do_print:
        print('\n' + '='*60)
        print('FINDING STEADY STATE (DIRECT K GUESS)')
        print('='*60)
        print(f'Searching for K in [{K_min:.4f}, {K_max:.4f}]')
        print('='*60 + '\n')

    def objective(K, catch_errors=False):
        try:
            # Set aggregate capital guess
            ss.K = K
            ss.A = K

            # Prices from production
            r, w, q_u, q_r = supply_side(K, model, do_print=False)
            ss.r = r
            ss.w = w
            ss.q_u = q_u
            ss.q_r = q_r

            # Solve and simulate household
            A_hh, C_hh, H_u_hh, H_r_hh = household_ss(model, do_print=do_print, catch_errors=False)

            # Store aggregates
            ss.A_hh = A_hh
            ss.C_hh = C_hh
            ss.H_u_hh = H_u_hh if np.isfinite(H_u_hh) else 0.0
            ss.H_r_hh = H_r_hh if np.isfinite(H_r_hh) else 0.0

            # Goods and investment
            ss.I = par.delta * ss.K
            ss.Y = ss.Y_tilde
            ss.clearing_Y = ss.Y - ss.C_hh - ss.I

            # Asset market clearing (target is zero)
            ss.clearing_A = ss.K - ss.A_hh

            if do_print:
                print(f'  K={ss.K:.4f} => r={ss.r:.4f}, w={ss.w:.4f}')
                print(f'  A_hh={ss.A_hh:.4f}, clearing_A={ss.clearing_A:.6f}')

            return ss.clearing_A

        except Exception as e:
            print(f"\n*** EXCEPTION at K={K:.6f} ***")
            print(f"Error: {e}")
            import traceback
            traceback.print_exc()
            if not catch_errors:
                raise
            return np.nan

    # Root finding on K
    K_ss = brentq(lambda k: objective(k, catch_errors=True), K_min, K_max)

    # Final evaluation
    if do_print:
        print('\n' + '-'*60)
        print('FINAL EVALUATION AT SOLUTION')
        print('-'*60)
    objective(K_ss, catch_errors=False)

    if do_print:
        print('\n' + '='*60)
        print('STEADY STATE FOUND (DIRECT K GUESS)!')
        print('='*60)
        print(f'K = {ss.K:.4f}')
        print(f'r = {ss.r:.4f}, w = {ss.w:.4f}')
        print(f'A_hh = {ss.A_hh:.4f}')
        print(f'C_hh = {ss.C_hh:.4f}')
        print(f'I = {ss.I:.4f}')
        print(f'Asset market (K - A_hh) = {ss.clearing_A:.8f}')
        print(f'Goods market (Y - C - I) = {ss.clearing_Y:.8f}')
        print('='*60 + '\n')

    return ss.K




def find_ss_beta(model, do_print=False, beta_min=0.90, beta_max=0.98):
    """
    Find steady state using beta method (search over discount factor).
    
    Given targets for Y, K, and r, find the beta that makes households
    want to hold exactly K in assets. Uses GEModelTools methods to properly
    iterate household policies and distributions to convergence.
    
    This is useful for calibration: you specify the capital-output ratio,
    interest rate, etc., and the model finds the implied discount factor.
    
    Parameters:
    - model: HANCHousingModel instance  
    - do_print: print progress
    - beta_min, beta_max: bounds for beta search
    
    Returns:
    - None (stores results in model.ss)
    """
    
    par = model.par
    ss = model.ss
    
    if do_print:
        print('\n' + '='*60)
        print('FINDING STEADY STATE (BETA METHOD)')
        print('='*60)
        print('Targets:')
        print(f'  Y = {par.Y_ss_target:.4f}')
        print(f'  K = {par.K_ss_target:.4f}')
        print(f'  r = {par.r_ss_target*100:.4f}%')
        print('\nSearching for discount factor beta...')
        print('='*60 + '\n')
    
    # Set targets as equilibrium values
    ss.Y = par.Y_ss_target
    ss.K = par.K_ss_target
    ss.r = par.r_ss_target
    ss.A = ss.K  # In steady state, aggregate assets equals capital
    
    # Initialize capital and labor allocation (no construction sectors initially)
    ss.K_tilde = ss.K
    ss.K_u = 0.0
    ss.K_r = 0.0
    ss.L = 1.0
    ss.L_tilde = ss.L
    ss.L_u = 0.0
    ss.L_r = 0.0
    
    # Back out production parameters from targets
    alpha = par.alpha if hasattr(par, 'alpha') else 1.0/3.0
    
    # From production function Y = Gamma * K^alpha * L^(1-alpha)
    par.Gamma_ss = ss.Y / (ss.K_tilde**alpha * ss.L_tilde**(1-alpha))
    ss.Gamma = par.Gamma_ss
    ss.Y_tilde = ss.Y  # Target output
    
    # Factor prices from FOCs (matching supply_side equations)
    ss.rK = alpha * ss.Gamma * (ss.K_tilde / ss.L_tilde)**(alpha - 1.0)
    ss.w = (1.0 - alpha) * ss.Gamma * (ss.K_tilde / ss.L_tilde)**alpha
    
    # Back out depreciation from r = rK - delta
    par.delta = ss.rK - ss.r
    
    # Housing prices (exogenous for now)
    ss.q_u = par.q_u if hasattr(par, 'q_u') else 5.0
    ss.q_r = par.q_r if hasattr(par, 'q_r') else 1.0
    
    # Initialize housing stocks
    ss.H_u = 10.0
    ss.H_r = 10.0
    ss.IH_u = par.delta * ss.H_u
    ss.IH_r = par.delta * ss.H_r
    
    if do_print:
        print(f'Implied parameters from targets:')
        print(f'  w = {ss.w:.4f}')
        print(f'  Gamma = {ss.Gamma:.4f}')
        print(f'  delta = {par.delta:.4f}')
        print(f'  K/Y = {ss.K/ss.Y:.4f}\n')
    
    # Check that parameters make sense
    if par.delta > 0.5:
        print(f"WARNING: Very high depreciation rate delta={par.delta:.4f}")
    
    # Objective function for root finding
    def objective(beta, catch_errors=False):
        if do_print:
            print(f'\n--- Trying beta = {beta:.6f} ---')
        
        try:
            # Set beta
            par.beta = beta
            
            # Solve household problem to convergence (includes solve_hh_ss and simulate_hh_ss)
            # Pass do_print to see what's happening inside
            A_hh, C_hh, H_u_hh, H_r_hh = household_ss(model, do_print=do_print, catch_errors=False)
            
            # Store household aggregates
            ss.A_hh = A_hh
            ss.C_hh = C_hh
            ss.H_u_hh = H_u_hh if np.isfinite(H_u_hh) else 0.0
            ss.H_r_hh = H_r_hh if np.isfinite(H_r_hh) else 0.0
            
            # Housing stocks equal household demand (market clearing in steady state)
            ss.H_u = ss.H_u_hh
            ss.H_r = ss.H_r_hh
            
            # Market clearing conditions
            ss.clearing_A = ss.A - A_hh
            ss.clearing_K = ss.K - ss.K_tilde - ss.K_u - ss.K_r
            ss.clearing_L = 1.0 - ss.L_tilde - ss.L_u - ss.L_r
            ss.clearing_H_u = ss.H_u - ss.H_u_hh
            ss.clearing_H_r = ss.H_r - ss.H_r_hh
            
            # Investment (in steady state: I = delta * K)
            ss.I = par.delta * ss.K
            ss.IH_u = par.delta * ss.H_u
            ss.IH_r = par.delta * ss.H_r
            
            # Goods market
            ss.clearing_Y = ss.Y - C_hh - ss.I
            
            if do_print:
                print(f'  A_hh = {A_hh:.4f}')
                print(f'  Asset market clearing: {ss.clearing_A:.6f}')
                print(f'  Capital allocation clearing: {ss.clearing_K:.6f}')
                print(f'  Labor market clearing: {ss.clearing_L:.6f}')
                print(f'  Goods market clearing: {ss.clearing_Y:.6f}')
                print(f'  Urban housing clearing: {ss.clearing_H_u:.6f}')
                print(f'  Rural housing clearing: {ss.clearing_H_r:.6f}')
            
            # Return asset market clearing error (main target)
            return ss.clearing_A
            
        except Exception as e:
            print(f"\n*** EXCEPTION at beta={beta:.6f} ***")
            print(f"Error: {e}")
            import traceback
            traceback.print_exc()
            if not catch_errors:
                raise
            return np.nan
    
    # Test at midpoint
    if do_print:
        print(f'Testing at midpoint beta={(beta_min + beta_max)/2:.4f}...')
    
    test_result = objective((beta_min + beta_max) / 2, catch_errors=False)
    
    if do_print:
        print(f'Test result: Objective = {test_result:.6f}')
        print(f'\nSearching for equilibrium beta in [{beta_min:.4f}, {beta_max:.4f}]...\n')
    
    # Root finding
    try:
        beta_ss = brentq(lambda b: objective(b, catch_errors=True), beta_min, beta_max)
        
        # Final evaluation
        if do_print:
            print('\n' + '-'*60)
            print('FINAL EVALUATION AT SOLUTION')
            print('-'*60)
        objective(beta_ss, catch_errors=False)
        
        # Store final value
        par.beta = beta_ss
        
        if do_print:
            print('\n' + '='*60)
            print('STEADY STATE FOUND (BETA METHOD)!')
            print('='*60)
            print(f'Calibrated beta = {par.beta:.6f}')
            print(f'\nEquilibrium values:')
            print(f'  K = {ss.K:.4f} (target)')
            print(f'  Y = {ss.Y:.4f} (target)')
            print(f'  r = {ss.r*100:.4f}% (target)')
            print(f'  A_hh = {ss.A_hh:.4f}')
            print(f'  C_hh = {ss.C_hh:.4f}')
            print(f'  I = {ss.I:.4f}')
            print(f'\nHousehold aggregates:')
            print(f'  H_u_hh = {ss.H_u_hh:.4f}')
            print(f'  H_r_hh = {ss.H_r_hh:.4f}')
            print(f'\nFactor allocation:')
            print(f'  K_tilde = {ss.K_tilde:.4f}')
            print(f'  K_u = {ss.K_u:.4f}')
            print(f'  K_r = {ss.K_r:.4f}')
            print(f'  L_tilde = {ss.L_tilde:.4f}')
            print(f'  L_u = {ss.L_u:.4f}')
            print(f'  L_r = {ss.L_r:.4f}')
            print(f'\nMarket clearing:')
            print(f'  Asset market (A - A_hh) = {ss.clearing_A:.8f}')
            print(f'  Capital allocation (K - K_tilde - K_u - K_r) = {ss.clearing_K:.8f}')
            print(f'  Labor market (1 - L_tilde - L_u - L_r) = {ss.clearing_L:.8f}')
            print(f'  Goods market (Y - C_hh - I) = {ss.clearing_Y:.8f}')
            print(f'  Urban housing (H_u - H_u_hh) = {ss.clearing_H_u:.8f}')
            print(f'  Rural housing (H_r - H_r_hh) = {ss.clearing_H_r:.8f}')
            print('='*60 + '\n')
        
    except ValueError as e:
        raise e
