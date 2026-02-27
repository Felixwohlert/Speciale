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

Note: We compute supply-side equations directly rather than calling @nb.njit decorated
blocks from blocks.py, since Numba functions can't accept SimpleNamespace objects.
The blocks are designed for GEModelTools transition dynamics, not steady state.
"""

import numpy as np
import numba as nb
from scipy.optimize import brentq
import household_problem


# ==========================================
# 1. HOUSEHOLD PROBLEM - POLICY FUNCTIONS
# ==========================================

def solve_hh_ss(model, do_print=False):
    """
    Solve household problem in steady state using DC-EGM.
    
    This wraps the DC-EGM solver from household_problem.py and stores
    the policy functions in the model's ss namespace.
    
    Parameters:
    - model: HANCHousingModel instance
    - do_print: whether to print progress
    """
    
    par = model.par
    ss = model.ss
    
    if do_print:
        print(f'Solving household problem with r={ss.r:.4f}, w={ss.w:.4f}')
        print(f'Housing prices: q_u={ss.q_u:.4f}, q_r={ss.q_r:.4f}')
    
    # Check for valid prices
    if not np.isfinite(ss.r) or not np.isfinite(ss.w):
        raise ValueError(f"Invalid prices: r={ss.r}, w={ss.w}")
    if not np.isfinite(ss.q_u) or not np.isfinite(ss.q_r):
        raise ValueError(f"Invalid housing prices: q_u={ss.q_u}, q_r={ss.q_r}")
    
    try:
        # Solve using DC-EGM
        household_problem.solve_hh_backwards(model)
        
        # Check if solution produced valid results
        if hasattr(model.sol, 'c'):
            if not np.all(np.isfinite(model.sol.c)):
                raise ValueError("DC-EGM solver produced NaN/Inf in consumption policy")
        if hasattr(model.sol, 'a'):
            if not np.all(np.isfinite(model.sol.a)):
                raise ValueError("DC-EGM solver produced NaN/Inf in asset policy")
        
        if do_print:
            print('Household policies obtained via DC-EGM')
            
    except Exception as e:
        print(f"\nERROR in solve_hh_ss:")
        print(f"  Prices: r={ss.r:.4f}, w={ss.w:.4f}, q_u={ss.q_u:.4f}, q_r={ss.q_r:.4f}")
        raise e


# ==========================================
# 2. DISTRIBUTION - HISTOGRAM METHOD
# ==========================================

def get_lottery(a, a_grid):
    """
    Discretize continuous policy function to grid using lottery method.
    
    For each optimal a'(a,z), find surrounding grid points and weights.
    
    Parameters:
    - a: policy function array (shape: Nfix, Nz, Nh, Na)
    - a_grid: asset grid
    
    Returns:
    - a_i: lower grid point indices
    - a_pi: weight on lower grid point
    """
    # Find i such that a' lies between gridpoints a_i and a_(i+1)
    a_i = np.searchsorted(a_grid, a, side='right') - 1
    a_i = np.clip(a_i, 0, len(a_grid) - 2)
    
    # Lottery probabilities: higher weight on closer grid point
    # This can produce NaN if a_grid[a_i+1] == a_grid[a_i] (shouldn't happen with proper grids)
    denominator = a_grid[a_i + 1] - a_grid[a_i]
    numerator = a_grid[a_i + 1] - a
    
    # Check for degenerate grid
    if np.any(denominator <= 0):
        print(f"\nERROR in get_lottery: Grid has non-positive spacing")
        print(f"Grid min/max: [{a_grid[0]:.4f}, {a_grid[-1]:.4f}]")
        print(f"Grid size: {len(a_grid)}")
        bad_idx = np.where(denominator <= 0)
        print(f"Problem indices: {bad_idx}")
        raise ValueError("Asset grid has degenerate spacing")
    
    a_pi = numerator / denominator
    
    # Check for NaN in lottery weights
    if np.any(~np.isfinite(a_pi)):
        nan_count = np.sum(~np.isfinite(a_pi))
        print(f"\nERROR in get_lottery: Produced {nan_count} NaN/Inf values")
        print(f"Policy (a) range: [{np.nanmin(a):.4f}, {np.nanmax(a):.4f}]")
        print(f"Grid range: [{a_grid[0]:.4f}, {a_grid[-1]:.4f}]")
        
        # Find where NaN occurs
        nan_mask = ~np.isfinite(a_pi)
        if np.any(nan_mask):
            # Get first NaN location
            nan_indices = np.where(nan_mask)
            first_nan = tuple(idx[0] for idx in nan_indices)
            print(f"First NaN at index {first_nan}")
            print(f"  a value: {a[first_nan]:.6f}")
            print(f"  Grid lower (a_i={a_i[first_nan]}): {a_grid[a_i[first_nan]]:.6f}")
            print(f"  Grid upper (a_i+1={a_i[first_nan]+1}): {a_grid[a_i[first_nan]+1]:.6f}")
            print(f"  Numerator: {numerator[first_nan]:.6f}")
            print(f"  Denominator: {denominator[first_nan]:.6f}")
        
        raise ValueError("Lottery weights contain NaN")
    
    return a_i, a_pi


@nb.njit
def forward_policy_simple(D, a_i, a_pi):
    """
    Forward iterate distribution one step using asset policy (no housing choice).
    
    Parameters:
    - D: current distribution (Nz, Na)
    - a_i: lower grid indices from lottery
    - a_pi: lottery weights
    
    Returns:
    - Dend: distribution after one forward step
    """
    Dend = np.zeros_like(D)
    
    for i_z in range(a_i.shape[0]):
        for i_a in range(a_i.shape[1]):
            # Send a_pi(z,a) mass to gridpoint a_i(z,a)
            Dend[i_z, a_i[i_z, i_a]] += a_pi[i_z, i_a] * D[i_z, i_a]
            
            # Send (1-a_pi(z,a)) mass to gridpoint a_i(z,a)+1
            Dend[i_z, a_i[i_z, i_a] + 1] += (1 - a_pi[i_z, i_a]) * D[i_z, i_a]
    
    return Dend


@nb.njit
def forward_policy_housing(D, a_i, a_pi, pr_urban):
    """
    Forward iterate distribution with housing choice.
    
    Parameters:
    - D: current distribution (Nz, Nh, Na) where Nh is housing type
    - a_i: lower grid indices (Nz, Nh, Na)
    - a_pi: lottery weights (Nz, Nh, Na)
    - pr_urban: probability of choosing urban housing (Nz, Nh, Na)
    
    Returns:
    - Dend: distribution after policies applied (Nz, Nh, Na)
    """
    Nz, Nh, Na = D.shape
    Dend = np.zeros_like(D)
    
    for i_z in range(Nz):
        for i_h in range(Nh):  # current housing state
            for i_a in range(Na):
                
                mass = D[i_z, i_h, i_a]
                if mass <= 0:
                    continue
                
                # Choice probabilities
                pr_u = pr_urban[i_z, i_h, i_a]
                pr_r = 1.0 - pr_u
                
                # Asset lottery indices and weights
                idx_lo = a_i[i_z, i_h, i_a]
                idx_hi = idx_lo + 1
                weight_lo = a_pi[i_z, i_h, i_a]
                weight_hi = 1.0 - weight_lo
                
                # Distribute mass to (h'=rural, a'=lo)
                Dend[i_z, 0, idx_lo] += mass * pr_r * weight_lo
                
                # Distribute mass to (h'=rural, a'=hi)
                Dend[i_z, 0, idx_hi] += mass * pr_r * weight_hi
                
                # Distribute mass to (h'=urban, a'=lo)
                Dend[i_z, 1, idx_lo] += mass * pr_u * weight_lo
                
                # Distribute mass to (h'=urban, a'=hi)
                Dend[i_z, 1, idx_hi] += mass * pr_u * weight_hi
    
    return Dend


def forward_iteration(D, z_trans, a_i, a_pi, pr_urban=None):
    """
    Complete forward iteration: policy + income transition.
    
    Parameters:
    - D: current distribution
    - z_trans: productivity transition matrix (Nz, Nz)
    - a_i, a_pi: lottery method arrays
    - pr_urban: if provided, includes housing choice
    
    Returns:
    - D_new: distribution after one full iteration
    """
    
    if pr_urban is not None:
        # With housing choice
        Dend = forward_policy_housing(D, a_i, a_pi, pr_urban)
    else:
        # Without housing choice (simpler model)
        Dend = forward_policy_simple(D, a_i, a_pi)
    
    # Apply income transition: z_trans.T @ Dend
    # For 3D array (Nz, Nh, Na), apply transition only to z dimension
    if Dend.ndim == 3:
        Nz, Nh, Na = Dend.shape
        D_new = np.zeros_like(Dend)
        for i_h in range(Nh):
            D_new[:, i_h, :] = z_trans.T @ Dend[:, i_h, :]
    else:
        # 2D case
        D_new = z_trans.T @ Dend
    
    return D_new


def simulate_hh_ss(model, tol=1e-10, max_iter=100_000, do_print=False):
    """
    Compute stationary distribution using histogram method.
    
    Parameters:
    - model: HANCHousingModel instance
    - tol: convergence tolerance
    - max_iter: maximum iterations
    - do_print: whether to print progress
    """
    
    par = model.par
    ss = model.ss
    sol = model.sol
    
    # Extract dimensions
    Nfix = par.Nfix if hasattr(par, 'Nfix') else 1
    Nz = par.Nz
    Na = par.a_grid.size
    Nh = 2  # housing types
    
    # Check if we have housing choice dimension
    has_housing = (sol.a.ndim == 4)
    
    if has_housing:
        # Get policy (use first fixed type for now)
        a_policy = sol.a[0, :, :, :]  # (Nz, Nh, Na)
        
        # Check policy is valid BEFORE computing lottery
        if not np.all(np.isfinite(a_policy)):
            nan_count = np.sum(~np.isfinite(a_policy))
            print(f"\nERROR: Asset policy contains {nan_count} NaN/Inf values")
            print(f"Policy shape: {a_policy.shape}")
            print(f"Policy range: [{np.nanmin(a_policy):.4f}, {np.nanmax(a_policy):.4f}]")
            raise ValueError("Asset policy from DC-EGM contains NaN - check household solver")
        
        # Initialize distribution: uniform over productivity and housing, concentrated at a=0
        ss.D = np.zeros((Nfix, Nz, Nh, Na))
        for i_fix in range(Nfix):
            for i_h in range(Nh):
                ss.D[i_fix, :, i_h, 0] = par.z_ergodic[i_fix, :] / Nh
        
        # Get lottery discretization
        a_i, a_pi = get_lottery(a_policy, par.a_grid)
        
        # The get_lottery function now handles its own error checking
        
        pr_urban = sol.pr_urban[0, :, :, :] if hasattr(sol, 'pr_urban') else None
        
        if pr_urban is not None and not np.all(np.isfinite(pr_urban)):
            print(f"\nERROR: Urban choice probabilities contain NaN/Inf")
            raise ValueError("Choice probabilities from DC-EGM contain NaN")
        
    else:
        # Simpler 2D case
        a_policy = sol.a[0, :, :]  # (Nz, Na)
        
        # Check policy
        if not np.all(np.isfinite(a_policy)):
            nan_count = np.sum(~np.isfinite(a_policy))
            print(f"\nERROR: Asset policy contains {nan_count} NaN/Inf values")
            raise ValueError("Asset policy from DC-EGM contains NaN")
        
        ss.D = np.zeros((Nz, Na))
        ss.D[:, 0] = par.z_ergodic[0, :]  # concentrated at a=0
        
        a_i, a_pi = get_lottery(a_policy, par.a_grid)
        pr_urban = None
    
    # Iterate until convergence
    D = ss.D[0] if Nfix > 0 else ss.D  # work with first fixed type
    
    for it in range(max_iter):
        D_new = forward_iteration(D, par.z_trans[0] if par.z_trans.ndim == 3 else par.z_trans, 
                                   a_i, a_pi, pr_urban)
        
        # Check for NaN in distribution
        if not np.all(np.isfinite(D_new)):
            print(f"\nERROR: Distribution became NaN at iteration {it}")
            print(f"D_new contains {np.sum(~np.isfinite(D_new))} NaN/Inf values")
            if it == 0:
                print("NaN appeared on first iteration - check initial distribution and forward_iteration")
            raise ValueError(f"Distribution contains NaN at iteration {it}")
        
        # Check convergence
        error = np.max(np.abs(D_new - D))
        
        if do_print and it % 1000 == 0:
            print(f'  Iteration {it}: error = {error:.2e}')
        
        if error < tol:
            if do_print:
                print(f'Distribution converged in {it} iterations')
            break
        
        D = D_new.copy()
    
    # Store result
    if Nfix > 0:
        ss.D[0] = D_new
    else:
        ss.D = D_new
    
    # Compute aggregate household variables
    compute_aggregates(model, do_print=do_print)


def compute_aggregates(model, do_print=False):
    """
    Compute aggregate variables from distribution and policies.
    
    Parameters:
    - model: HANCHousingModel instance
    - do_print: whether to print results
    """
    
    par = model.par
    ss = model.ss
    sol = model.sol
    
    # Get distribution and policies
    D = ss.D[0] if hasattr(ss.D, 'ndim') and ss.D.ndim == 4 else ss.D
    
    # Check distribution is valid
    if not np.all(np.isfinite(D)):
        raise ValueError("Distribution contains NaN or Inf")
    if not np.isclose(np.sum(D), 1.0, atol=1e-6):
        print(f"Warning: Distribution sums to {np.sum(D):.6f}, not 1.0")
    
    # Aggregate assets
    if sol.a.ndim == 4:
        a_policy = sol.a[0]
        c_policy = sol.c[0]
    else:
        a_policy = sol.a
        c_policy = sol.c
    
    # Check policies are valid
    if not np.all(np.isfinite(a_policy)):
        raise ValueError("Asset policy contains NaN or Inf")
    if not np.all(np.isfinite(c_policy)):
        raise ValueError("Consumption policy contains NaN or Inf")
    
    ss.A_hh = np.sum(D * a_policy)
    ss.C_hh = np.sum(D * c_policy)
    
    # Check aggregates are valid
    if not np.isfinite(ss.A_hh):
        raise ValueError(f"Aggregate assets A_hh is NaN or Inf")
    if not np.isfinite(ss.C_hh):
        raise ValueError(f"Aggregate consumption C_hh is NaN or Inf")
    
    # Housing aggregates if applicable
    if hasattr(sol, 'pr_urban') and D.ndim == 3:
        # Sum over (z, housing_type, a) weighted by distribution
        # Mass in urban: sum over urban housing state
        ss.H_u_hh = np.sum(D[:, 1, :]) * par.h_u  # mass in urban times housing size
        ss.H_r_hh = np.sum(D[:, 0, :]) * par.h_r  # mass in rural times housing size
    else:
        # If no explicit housing state, use choice probabilities
        ss.H_u_hh = 0.0
        ss.H_r_hh = 0.0
    
    if do_print:
        print(f'\nAggregate household variables:')
        print(f'  Assets (A_hh) = {ss.A_hh:.4f}')
        print(f'  Consumption (C_hh) = {ss.C_hh:.4f}')
        if hasattr(ss, 'H_u_hh'):
            print(f'  Urban housing (H_u_hh) = {ss.H_u_hh:.4f}')
            print(f'  Rural housing (H_r_hh) = {ss.H_r_hh:.4f}')


# ==========================================
# 3. PREPARE FOR STEADY STATE
# ==========================================

def prepare_hh_ss(model):
    """
    Prepare household block for steady state computation.
    
    Sets up grids and initial guesses.
    
    Parameters:
    - model: HANCHousingModel instance
    """
    
    par = model.par
    ss = model.ss
    
    # Check critical parameters
    required_params = ['alpha', 'rho', 'gamma', 'Na']
    missing = [p for p in required_params if not hasattr(par, p)]
    if missing:
        raise ValueError(f"Missing required parameters: {missing}")
    
    # Set defaults for optional parameters if missing
    if not hasattr(par, 'Gamma'):
        par.Gamma = 1.0
        print("Warning: par.Gamma not set, using default 1.0")
    
    if not hasattr(par, 'delta'):
        par.delta = 0.025
        print("Warning: par.delta not set, using default 0.025")
    
    if not hasattr(par, 'a_grid') or par.a_grid is None:
        # Create asset grid if not already done
        from consav.grids import equilogspace
        if not hasattr(par, 'a_max'):
            par.a_max = 1000.0
            print("Warning: par.a_max not set, using default 1000.0")
        par.a_grid = equilogspace(0.0, par.a_max, par.Na)
        print(f"Created asset grid with Na={par.Na}, a_max={par.a_max}")
    
    # Ensure m_grid exists
    if not hasattr(par, 'm_grid') or par.m_grid is None:
        par.m_grid = par.a_grid.copy()
    
    # Validate grid
    if len(par.a_grid) < 2:
        raise ValueError(f"Asset grid too short: {len(par.a_grid)} points")
    
    # Check for strictly increasing
    grid_diff = np.diff(par.a_grid)
    if np.any(grid_diff <= 0):
        bad_idx = np.where(grid_diff <= 0)[0]
        print(f"\nERROR: Asset grid is not strictly increasing!")
        print(f"Grid has {len(bad_idx)} non-positive spacings")
        print(f"First problem at index {bad_idx[0]}: a[{bad_idx[0]}]={par.a_grid[bad_idx[0]]:.6f}, a[{bad_idx[0]+1}]={par.a_grid[bad_idx[0]+1]:.6f}")
        print(f"Grid range: [{par.a_grid[0]:.6f}, {par.a_grid[-1]:.6f}]")
        print(f"Grid size: {len(par.a_grid)}")
        raise ValueError("Asset grid must be strictly increasing")
    
    print(f'Household grids prepared: {len(par.a_grid)} asset points, range [{par.a_grid[0]:.4f}, {par.a_grid[-1]:.4f}]')


# ==========================================
# 4. GENERAL EQUILIBRIUM
# ==========================================

def household_ss(r, w, q_u, q_r, model, do_print=False, catch_errors=False):
    """
    Complete household block: solve + simulate + aggregate.
    
    Parameters:
    - r, w, q_u, q_r: prices
    - model: HANCHousingModel instance
    - do_print: print progress
    - catch_errors: if False, re-raise exceptions (useful for debugging)
    
    Returns:
    - A_hh, C_hh, H_u_hh, H_r_hh: aggregate household variables
    """
    
    ss = model.ss
    
    # Set prices
    ss.r = r
    ss.w = w
    ss.q_u = q_u
    ss.q_r = q_r
    
    try:
        # Solve household problem
        solve_hh_ss(model, do_print=do_print)
        
        # Compute distribution
        simulate_hh_ss(model, do_print=do_print)
        
        # Return aggregates (already computed in simulate_hh_ss)
        return ss.A_hh, ss.C_hh, ss.H_u_hh, ss.H_r_hh
        
    except Exception as e:
        print(f"\nERROR in household_ss:")
        print(f"  Prices: r={r:.6f}, w={w:.6f}, q_u={q_u:.6f}, q_r={q_r:.6f}")
        print(f"  Error: {e}")
        
        if not catch_errors:
            # Re-raise for debugging
            raise
        else:
            # Return NaN to signal failure to root finder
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
    
    # Check K is valid
    if not np.isfinite(K) or K <= 0:
        raise ValueError(f"Invalid capital K={K}")
    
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
    
    # Check computed prices are valid
    if not np.isfinite(ss.r) or not np.isfinite(ss.w):
        raise ValueError(f"Supply side produced invalid prices: r={ss.r}, w={ss.w}")
    
    if do_print:
        print(f'  Supply side: K={K:.4f} => r={ss.r:.4f}, w={ss.w:.4f}')
        print(f'  Production: Y_tilde={ss.Y_tilde:.4f}')
    
    return ss.r, ss.w, ss.q_u, ss.q_r


def find_ss(model, do_print=False, K_min=1.0, K_max=100.0):
    """
    Find steady state equilibrium manually.
    
    Follows notebook structure:
    1. Guess K
    2. Compute supply side (r, w, q_u, q_r) using blocks.py
    3. Solve household problem given prices
    4. Check market clearing: A_hh = K
    5. Iterate until convergence
    
    Parameters:
    - model: HANCHousingModel instance
    - do_print: print progress
    - K_min, K_max: bounds for capital search
    
    Returns:
    - None (stores results in model.ss)
    """
    
    par = model.par
    ss = model.ss
    
    # Prepare household block
    if do_print:
        print('\n' + '='*60)
        print('PREPARING HOUSEHOLD BLOCK')
        print('='*60)
    
    prepare_hh_ss(model)
    
    if do_print:
        print('\n' + '='*60)
        print('FINDING STEADY STATE EQUILIBRIUM')
        print('='*60)
        print('Following 0_Stationary-Equilibrium-Manually.ipynb approach')
        print('='*60 + '\n')
    
    # Define objective function for root finding
    def objective(K, catch_errors=False):
        """
        Asset market clearing: A_hh(prices(K)) - K = 0
        
        This is equivalent to the notebook's find_ss function.
        """
        
        if do_print:
            print(f'\n--- Trying K = {K:.4f} ---')
        
        try:
            # Store total capital
            ss.K = K
            
            # 1. Compute supply side (like firm() function in notebook)
            r, w, q_u, q_r = supply_side(K, model, do_print=do_print)
            
            # 2. Solve household block (like household_ss() in notebook)
            A_hh, C_hh, H_u_hh, H_r_hh = household_ss(r, w, q_u, q_r, model, 
                                                       do_print=do_print, 
                                                       catch_errors=catch_errors)
            
            # 3. Market clearing error (like return A - K in notebook)
            error = A_hh - K
            
            if do_print:
                print(f'  Prices: r={ss.r:.4f}, w={ss.w:.4f}, q_u={ss.q_u:.4f}, q_r={ss.q_r:.4f}')
                print(f'  Household aggregates: A_hh={A_hh:.4f}, C_hh={C_hh:.4f}')
                print(f'  Market clearing error (A_hh - K) = {error:.6f}')
            
            return error
            
        except Exception as e:
            if not catch_errors:
                # Re-raise during testing
                raise
            print(f"\n*** EXCEPTION in objective function at K={K:.4f} ***")
            print(f"Error: {e}")
            import traceback
            traceback.print_exc()
            return np.nan
    
    # Test objective at midpoint first to catch errors before root finding
    if do_print:
        print(f'\n{"="*60}')
        print(f'TESTING OBJECTIVE FUNCTION')
        print(f'{"="*60}')
        print(f'Testing at midpoint K={(K_min + K_max)/2:.2f}...\n')
    
    # Test with catch_errors=False to see full traceback
    test_result = objective((K_min + K_max) / 2, catch_errors=False)
    
    if not np.isfinite(test_result):
        print(f"\n{'='*60}")
        print(f"ERROR: Objective function returns NaN at test point")
        print(f"{'='*60}")
        print(f"This usually indicates one of:")
        print(f"  1. DC-EGM solver failed to converge")
        print(f"  2. Distribution computation has numerical issues")
        print(f"  3. Parameters are inconsistent (e.g., beta too high)")
        print(f"\nTry:")
        print(f"  - Check that par.df (beta) < 1/(1+r)")
        print(f"  - Verify DC-EGM solver works in partial equilibrium first")
        print(f"  - Reduce par.sigma (smoothing parameter)")
        print(f"{'='*60}")
        raise ValueError("Objective function returns NaN - see diagnostics above")
    
    if do_print:
        print(f'Test successful! Objective = {test_result:.6f}')
        print(f'\nSearching for equilibrium K in [{K_min}, {K_max}]...')
    
    # Root finding (like brentq in notebook)
    # Use catch_errors=True during root finding so brentq can handle issues
    try:
        K_ss = brentq(lambda K: objective(K, catch_errors=True), K_min, K_max)
        
        # Final evaluation at solution
        if do_print:
            print('\n' + '-'*60)
            print('FINAL EVALUATION AT SOLUTION')
            print('-'*60)
        objective(K_ss, catch_errors=False)
        
        # Store final equilibrium values
        ss.K = K_ss
        ss.A = K_ss
        
        if do_print:
            print('\n' + '='*60)
            print('STEADY STATE FOUND!')
            print('='*60)
            print(f'Equilibrium K = {ss.K:.4f}')
            print(f'Equilibrium r = {ss.r*100:.4f}%')
            print(f'Equilibrium w = {ss.w:.4f}')
            print(f'Household assets (A_hh) = {ss.A_hh:.4f}')
            print(f'Household consumption (C_hh) = {ss.C_hh:.4f}')
            if hasattr(ss, 'H_u_hh'):
                print(f'Urban housing demand (H_u_hh) = {ss.H_u_hh:.4f}')
                print(f'Rural housing demand (H_r_hh) = {ss.H_r_hh:.4f}')
            print('='*60 + '\n')
        
    except ValueError as e:
        print(f'\nERROR: Could not find steady state in [{K_min}, {K_max}]')
        print(f'Try adjusting bounds or checking parameters.')
        print(f'Error message: {e}')
        raise e
