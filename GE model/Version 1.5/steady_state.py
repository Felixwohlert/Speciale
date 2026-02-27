"""
steady_state.py

Manual steady state computation for HANCHousingModel.

Structure:
1. solve_hh_ss() - Solve household policies (wraps DC-EGM solver)
2. simulate_hh_ss() - Compute stationary distribution (histogram method)
3. compute_aggregates() - Integrate to get A_hh, C_hh, etc.
4. supply_side() - Compute production and prices directly from equations
5. find_ss() - Root finding on asset market clearing (like brentq in notebook)

"""

import numpy as np
import numba as nb
import household_problem
from numba import njit
from scipy.optimize import brentq
from scipy.stats import norm
from scipy.sparse import coo_matrix, csr_matrix

# ==========================================
# 1. NUMBA-OPTIMIZED HELPERS
# ==========================================

@njit(cache=True)
def cash_on_hand_numba(a_today, z_shock, idc_current, idc_next, r, w, q_u, q_r,
                       inc0, inc1, inc2, zeta, h_u, h_r, age):
    """Numba-optimized cash-on-hand computation."""
    base = (1.0 + r) * a_today
    income = w * np.exp(inc0 + inc1 * age - inc2 * age**2 + z_shock)
    
    adj_cost = 0.0
    if idc_current != idc_next:
        adj_cost = zeta * (h_u * q_u + h_r * q_r)
    
    return base + income - adj_cost



# Should speed up the transition matrix construction significantly.
@njit(cache=True)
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
    
    Nshock = len(quad_z)

    for i_z in range(Nz):
        for i_h in range(Nh):
            for i_m in range(Nm):
                
                col = i_z * Nh * Nm + i_h * Nm + i_m
                a_next = a_policy[i_z, i_h, i_m]
                
                pr_u = pr_urban[i_z, i_h, i_m]
                pr_r = 1.0 - pr_u

                # Precompute interpolation objects by destination housing state and shock.
                # These objects do not depend on i_z_next, only transition masses do.
                idx_lo_r = np.zeros(Nshock, dtype=np.int32)
                idx_hi_r = np.zeros(Nshock, dtype=np.int32)
                w_lo_r = np.zeros(Nshock)
                w_hi_r = np.zeros(Nshock)

                idx_lo_u = np.zeros(Nshock, dtype=np.int32)
                idx_hi_u = np.zeros(Nshock, dtype=np.int32)
                w_lo_u = np.zeros(Nshock)
                w_hi_u = np.zeros(Nshock)

                if pr_r > 0.0:
                    for i_shock in range(Nshock):
                        z_shock = quad_z[i_shock]

                        m_next = cash_on_hand_numba(
                            a_next, z_shock, i_h, 0, r, w, q_u, q_r,
                            inc0, inc1, inc2, zeta, h_u, h_r, age
                        )
                        m_next = max(cfloor, m_next)

                        idx_lo = np.searchsorted(m_grid, m_next) - 1
                        idx_lo = max(0, min(idx_lo, Nm - 2))
                        idx_hi = idx_lo + 1

                        denom = m_grid[idx_hi] - m_grid[idx_lo]
                        if denom > 0.0:
                            w_lo = (m_grid[idx_hi] - m_next) / denom
                        else:
                            w_lo = 1.0

                        w_lo = max(0.0, min(w_lo, 1.0))

                        idx_lo_r[i_shock] = idx_lo
                        idx_hi_r[i_shock] = idx_hi
                        w_lo_r[i_shock] = w_lo
                        w_hi_r[i_shock] = 1.0 - w_lo

                if pr_u > 0.0:
                    for i_shock in range(Nshock):
                        z_shock = quad_z[i_shock]

                        m_next = cash_on_hand_numba(
                            a_next, z_shock, i_h, 1, r, w, q_u, q_r,
                            inc0, inc1, inc2, zeta, h_u, h_r, age
                        )
                        m_next = max(cfloor, m_next)

                        idx_lo = np.searchsorted(m_grid, m_next) - 1
                        idx_lo = max(0, min(idx_lo, Nm - 2))
                        idx_hi = idx_lo + 1

                        denom = m_grid[idx_hi] - m_grid[idx_lo]
                        if denom > 0.0:
                            w_lo = (m_grid[idx_hi] - m_next) / denom
                        else:
                            w_lo = 1.0

                        w_lo = max(0.0, min(w_lo, 1.0))

                        idx_lo_u[i_shock] = idx_lo
                        idx_hi_u[i_shock] = idx_hi
                        w_lo_u[i_shock] = w_lo
                        w_hi_u[i_shock] = 1.0 - w_lo
                
                for i_z_next in range(Nz):
                    
                    p_z = z_trans[i_z, i_z_next]
                    if p_z == 0.0:
                        continue
                    
                    # Rural choice (idc_next=0)
                    if pr_r > 0.0:
                        for i_shock in range(Nshock):
                            w_shock = quad_weights[i_shock]

                            mass = p_z * pr_r * w_shock

                            idx_lo = idx_lo_r[i_shock]
                            idx_hi = idx_hi_r[i_shock]
                            w_lo = w_lo_r[i_shock]
                            w_hi = w_hi_r[i_shock]

                            row_lo = i_z_next * Nh * Nm + idx_lo
                            row_hi = i_z_next * Nh * Nm + idx_hi
                            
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
                        for i_shock in range(Nshock):
                            w_shock = quad_weights[i_shock]

                            mass = p_z * pr_u * w_shock

                            idx_lo = idx_lo_u[i_shock]
                            idx_hi = idx_hi_u[i_shock]
                            w_lo = w_lo_u[i_shock]
                            w_hi = w_hi_u[i_shock]

                            row_lo = i_z_next * Nh * Nm + Nm + idx_lo
                            row_hi = i_z_next * Nh * Nm + Nm + idx_hi
                            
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
# 2. HOUSEHOLD BLOCK - STEADY STATE
# ==========================================

def solve_hh_ss(model, do_print=False, tol=1e-6, max_iter=100):
    """
    Solve household problem in steady state by iterating DC-EGM until convergence.

    """
    
    par = model.par
    ss = model.ss
    sol = model.sol
    old_a = sol.a.copy()
    
    # Iterate backward solution until convergence
    it = 0
    while it < max_iter:
        
        # a. Solving DC-EGM once
        household_problem.solve_hh_backwards(model)
        
        # b. Check convergence
        max_diff = np.max(np.abs(sol.a - old_a))
        
        if do_print and it % 10 == 0:
            print(f'  Iteration {it}: max policy change = {max_diff:.2e}')
        
        if max_diff < tol:
            if do_print:
                print(f'Household policies converged in {it} iterations')
            break
        
        # c. next iteration
        old_a = sol.a.copy()
        it += 1
    
    if it >= max_iter:
        print(f'WARNING: solve_hh_ss did not converge after {max_iter} iterations')


def simulate_hh_ss(model, do_print=False, tol=1e-10, max_iter=10000, use_numba=True, use_transition_cache=True, warm_start=True):

    par = model.par
    ss = model.ss
    sol = model.sol

    Nz = par.Nz
    Nm = par.m_grid.size
    Nh = 2

    # a. Unpacking grids
    m_grid = par.m_grid
    z_trans = par.z_trans[0] if par.z_trans.ndim == 3 else par.z_trans

    # b. Unpacking policies
    a_policy = sol.a[0]        
    pr_urban = sol.pr_urban[0]   

    # c. settting up quadrature
    quad_points = np.linspace(0.5/par.expn, 1-0.5/par.expn, par.expn)
    quad_weights = np.ones(par.expn)/par.expn
    quad_z = norm.ppf(quad_points) * par.sigma_psi

    # d. building transition matrix
    Nstate = Nz * Nh * Nm

    def index(i_z, i_h, i_m):
        return i_z * Nh * Nm + i_h * Nm + i_m

    # e. Lightweight signature to detect if transition operator can be reused
    transition_signature = (
        Nz,
        Nm,
        Nh,
        float(ss.r),
        float(ss.w),
        float(ss.q_u),
        float(ss.q_r),
        float(par.cfloor),
        float(np.sum(a_policy)),
        float(np.sum(pr_urban)),
    )

    P = None
    if use_transition_cache and hasattr(ss, '_P_cache') and hasattr(ss, '_P_cache_signature'):
        if ss._P_cache_signature == transition_signature:
            P = ss._P_cache
            if do_print:
                print('Reusing cached transition matrix.')

    if P is None:
        if use_numba:
            if do_print:
                print('Building transition matrix (Numba)...')

            max_transitions = Nstate * Nz * 2 * par.expn * 2 + 1000
            age = 50.0
            rows, cols, data, _ = build_transition_coo(
                a_policy, pr_urban, z_trans, m_grid, quad_weights, quad_z,
                ss.r, ss.w, ss.q_u, ss.q_r, par.cfloor,
                par.inc0, par.inc1, par.inc2, par.zeta, par.h_u, par.h_r, age,
                max_transitions
            )
            P = coo_matrix((data, (rows, cols)), shape=(Nstate, Nstate)).tocsr()
        else:
            if do_print:
                print('Building transition matrix (Python loops)...')

            hh = household_problem.HousingModel(model)
            rows = []
            cols = []
            data = []

            for i_z in range(Nz):
                for i_h in range(Nh):
                    for i_m in range(Nm):

                        col = index(i_z, i_h, i_m)
                        a_next = a_policy[i_z, i_h, i_m]

                        pr_u = pr_urban[i_z, i_h, i_m]
                        pr_r = 1.0 - pr_u

                        # Precompute interpolation objects for each destination housing choice.
                        # They do not depend on i_z_next.
                        interp_r = []
                        interp_u = []

                        if pr_r > 0:
                            for w_shock, z_shock in zip(quad_weights, quad_z):
                                m_next = hh._cash_on_hand(
                                    0, a_next, z_shock,
                                    i_h, 0,
                                    ss.r, ss.w, ss.q_u, ss.q_r
                                )
                                m_next = max(par.cfloor, m_next)

                                idx_lo = np.searchsorted(m_grid, m_next, side='right') - 1
                                idx_lo = np.clip(idx_lo, 0, Nm - 2)
                                idx_hi = idx_lo + 1

                                denom = m_grid[idx_hi] - m_grid[idx_lo]
                                if denom > 0:
                                    w_lo = (m_grid[idx_hi] - m_next) / denom
                                else:
                                    w_lo = 1.0

                                w_lo = np.clip(w_lo, 0.0, 1.0)
                                w_hi = 1.0 - w_lo
                                interp_r.append((w_shock, idx_lo, idx_hi, w_lo, w_hi))

                        if pr_u > 0:
                            for w_shock, z_shock in zip(quad_weights, quad_z):
                                m_next = hh._cash_on_hand(
                                    0, a_next, z_shock,
                                    i_h, 1,
                                    ss.r, ss.w, ss.q_u, ss.q_r
                                )
                                m_next = max(par.cfloor, m_next)

                                idx_lo = np.searchsorted(m_grid, m_next, side='right') - 1
                                idx_lo = np.clip(idx_lo, 0, Nm - 2)
                                idx_hi = idx_lo + 1

                                denom = m_grid[idx_hi] - m_grid[idx_lo]
                                if denom > 0:
                                    w_lo = (m_grid[idx_hi] - m_next) / denom
                                else:
                                    w_lo = 1.0

                                w_lo = np.clip(w_lo, 0.0, 1.0)
                                w_hi = 1.0 - w_lo
                                interp_u.append((w_shock, idx_lo, idx_hi, w_lo, w_hi))

                        for i_z_next in range(Nz):

                            p_z = z_trans[i_z, i_z_next]
                            if p_z == 0:
                                continue

                            if pr_r > 0:
                                for w_shock, idx_lo, idx_hi, w_lo, w_hi in interp_r:
                                    mass = p_z * pr_r * w_shock

                                    row_lo = index(i_z_next, 0, idx_lo)
                                    row_hi = index(i_z_next, 0, idx_hi)

                                    rows.append(row_lo)
                                    cols.append(col)
                                    data.append(mass * w_lo)

                                    rows.append(row_hi)
                                    cols.append(col)
                                    data.append(mass * w_hi)

                            if pr_u > 0:
                                for w_shock, idx_lo, idx_hi, w_lo, w_hi in interp_u:
                                    mass = p_z * pr_u * w_shock

                                    row_lo = index(i_z_next, 1, idx_lo)
                                    row_hi = index(i_z_next, 1, idx_hi)

                                    rows.append(row_lo)
                                    cols.append(col)
                                    data.append(mass * w_lo)

                                    rows.append(row_hi)
                                    cols.append(col)
                                    data.append(mass * w_hi)

            P = coo_matrix((data, (rows, cols)), shape=(Nstate, Nstate)).tocsr()

        if use_transition_cache:
            ss._P_cache = P
            ss._P_cache_signature = transition_signature

    if do_print:
        print('Transition matrix ready.')

    # -------------------------------------------------
    # Simulate distribution by iterating on P until convergence
    # -------------------------------------------------

    # a. Reuse previous distribution as initial condition when available
    if warm_start and hasattr(ss, 'D') and isinstance(ss.D, np.ndarray) and ss.D.shape == (Nz, Nh, Nm):
        D = ss.D.reshape(-1).copy()
        s = np.sum(D)
        if s > 0.0 and np.isfinite(s):
            D /= s
        else:
            D = np.zeros(Nstate)
    else:
        D = np.zeros(Nstate)

    # b. fallback initial guess: uniform over m, ergodic over z
    if np.sum(D) == 0.0:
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

    # c. reshape back
    ss.D = D.reshape((Nz, Nh, Nm))

    # d. Compute aggregates
    a_policy = sol.a[0]  # (Nz, Nh, Nm)
    c_policy = sol.c[0]

    ss.A_hh = np.sum(ss.D * a_policy)
    ss.C_hh = np.sum(ss.D * c_policy)

    # e. Housing aggregates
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
        # a. Solve household problem in steady state (iterate until policies converge)
        solve_hh_ss(model, do_print=do_print)
        
        # b. Simulate distribution (iterate until distribution converges)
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




def find_ss_indirect_housing(model, do_print=False, free_delta_H=False, delta_H_method='weighted'):
    """
    Indirect steady-state implementation with regional housing clearing.

    """

    par = model.par
    ss = model.ss

    alpha = par.alpha
    mu_1 = par.mu_1
    mu_2 = par.mu_2

    # a. Set prices ex ante
    ss.r = float(getattr(par, 'r_ss_target', getattr(ss, 'r', getattr(par, 'r', 0.02))))
    ss.w = float(getattr(par, 'w_ss_target', getattr(ss, 'w', 1.0)))
    ss.q_u = float(getattr(par, 'q_u_ss_target', getattr(ss, 'q_u', getattr(par, 'q_u', 5.0))))
    ss.q_r = float(getattr(par, 'q_r_ss_target', getattr(ss, 'q_r', getattr(par, 'q_r', 1.0))))

    if ss.r <= -0.999:
        raise ValueError(f'Invalid target r={ss.r:.6f}. Must be greater than -1.')
    if ss.w <= 0.0 or ss.q_u <= 0.0 or ss.q_r <= 0.0:
        raise ValueError('Need strictly positive w, q_u, and q_r for indirect housing method.')

    # b. Household side
    A_hh, C_hh, H_u_hh, H_r_hh = household_ss(model, do_print=do_print, catch_errors=False)
    ss.A_hh = A_hh
    ss.C_hh = C_hh
    ss.H_u_hh = H_u_hh
    ss.H_r_hh = H_r_hh

    # b. Enforce stock identities from household demand
    ss.K = ss.A = ss.A_hh
    ss.H_u = ss.H_u_hh
    ss.H_r = ss.H_r_hh
    ss.L = 1.0

    # c. Implied investment in housing services (IH) from household demand and prices
    ss.IH_u = par.delta_H * ss.H_u
    ss.IH_r = par.delta_H * ss.H_r


    # d. Backing out labor allocations to housing sectors from household demand and prices
    ss.L_u = ss.q_u * mu_2 * ss.IH_u / ss.w
    ss.L_r = ss.q_r * mu_2 * ss.IH_r / ss.w
    ss.L_tilde = ss.L - ss.L_u - ss.L_r

    # e. Back out aggregate technology/depreciation from factor prices
    ss.K_u = (ss.IH_u*(ss.L_u**(-mu_2))*(par.X_u**(mu_1+mu_2-1.0)))**(1.0/mu_1)
    ss.K_r = (ss.IH_r*(ss.L_r**(-mu_2))*(par.X_r**(mu_1+mu_2-1.0)))**(1.0/mu_1)
    ss.K_tilde = ss.K - ss.K_u - ss.K_r

    # f. Implied technology level, capital return, and depreciation rate from production side
    ss.Gamma = ss.w / ((1.0 - alpha) * (ss.K_tilde / ss.L_tilde) ** alpha)
    par.Gamma_ss = ss.Gamma
    ss.rK = alpha*ss.Gamma*(ss.K_tilde**(alpha-1))*(ss.L_tilde**(1-alpha))
    par.delta = ss.rK - ss.r

    # g. Production and investment in consumption goods from production side
    ss.Y = ss.Gamma * (ss.K_tilde ** alpha) * (ss.L_tilde ** (1.0 - alpha))
    ss.I = par.delta * ss.K

    # h. Residual sector allocations (construction + final goods = totals)
    ss.K_tilde = ss.K - ss.K_u - ss.K_r
    ss.L_tilde = 1.0 - ss.L_u - ss.L_r

    # i. Market clearing residuals
    ss.clearing_A = ss.A - ss.A_hh
    ss.clearing_K = ss.K - ss.K_tilde - ss.K_u - ss.K_r
    ss.clearing_L = 1.0 - ss.L_tilde - ss.L_u - ss.L_r
    ss.clearing_H_u = ss.H_u - ss.H_u_hh
    ss.clearing_H_r = ss.H_r - ss.H_r_hh
    ss.clearing_Y = ss.Y - ss.I - ss.C_hh

    # j. Consistency check: house prices implied by zero-profit formula
    #    Correct formula: q = (IH^c * (rK/mu1)^mu1 * (w/mu2)^mu2 / X^c)^(1/(mu1+mu2))
    #    Rewritten:       q = (IH * (rK/mu1)^(mu1/c) * (w/mu2)^(mu2/c) / X)^(c/(mu1+mu2))
    c_ = 1.0 - mu_1 - mu_2
    ss.q_u_model = ((par.delta_H*ss.H_u * (ss.rK/mu_1)**(mu_1/c_) * (ss.w/mu_2)**(mu_2/c_) / par.X_u))**(c_/(mu_1+mu_2))
    ss.q_r_model = ((par.delta_H*ss.H_r * (ss.rK/mu_1)**(mu_1/c_) * (ss.w/mu_2)**(mu_2/c_) / par.X_r))**(c_/(mu_1+mu_2))
    ss.q_u_gap = ss.q_u_model - ss.q_u
    ss.q_r_gap = ss.q_r_model - ss.q_r

    # k. Correction factors so that the zero-profit formula reproduces the target prices.
    #    These absorb the inconsistency between the indirect SS (exogenous prices)
    #    and the construction sector's zero-profit condition (endogenous prices).
    #    Along the transition path, q = correction * zero_profit_formula(IH, rK, w, X).
    ss.q_u_correction = ss.q_u / ss.q_u_model if abs(ss.q_u_model) > 1e-15 else 1.0
    ss.q_r_correction = ss.q_r / ss.q_r_model if abs(ss.q_r_model) > 1e-15 else 1.0

    if do_print:
        print('\n' + '=' * 60)
        print('STEADY STATE FOUND (INDIRECT HOUSING METHOD)')
        print('=' * 60)
        print('Given prices:')
        print(f'  r = {ss.r:.6f}, w = {ss.w:.6f}, q_u = {ss.q_u:.6f}, q_r = {ss.q_r:.6f}')
        print('Implied aggregates:')
        print(f'  K = {ss.K:.6f}, Y = {ss.Y:.6f}, Gamma = {ss.Gamma:.6f}, delta = {par.delta:.6f}')
        print(f'  H_u = {ss.H_u:.6f}, H_r = {ss.H_r:.6f}')
        if free_delta_H:
            print('Implied housing depreciation:')
            print(f'  delta_H_u (from q_u) = {ss.delta_H_u_implied:.6f}')
            print(f'  delta_H_r (from q_r) = {ss.delta_H_r_implied:.6f}')
            print(f'  delta_H (stored in par) = {par.delta_H:.6f}')
        print('Market residuals:')
        print(f'  Asset market (A - A_hh) = {ss.clearing_A:+.8e}')
        print(f'  Goods market (Y - C_hh - I) = {ss.clearing_Y:+.8e}')
        print(f'  Capital allocation (K - K_tilde - K_u - K_r) = {ss.clearing_K:+.8e}')
        print(f'  Labor market (1 - L_tilde - L_u - L_r) = {ss.clearing_L:+.8e}')
        print(f'  Urban housing (H_u - H_u_hh) = {ss.clearing_H_u:+.8e}')
        print(f'  Rural housing (H_r - H_r_hh) = {ss.clearing_H_r:+.8e}')
        print('Price consistency (model-implied minus target):')
        print(f'  q_u gap = {ss.q_u_gap:+.8e}')
        print(f'  q_r gap = {ss.q_r_gap:+.8e}')
        print(f'  q_u correction factor = {ss.q_u_correction:.6f}')
        print(f'  q_r correction factor = {ss.q_r_correction:.6f}')
        print('=' * 60 + '\n')

    return ss.K
