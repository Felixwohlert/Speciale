"""
Transition path computation for HANCHousingModel using direct Jacobian method
with accumulation along the DAG/block structure.

Functions:
1. evaluate_path_blocks() - Evaluate all blocks sequentially for transition path
2. compute_jacobian_direct() - Compute household Jacobian using finite differences
3. compute_jacobian_accumulated() - Accumulate Jacobians block-by-block along DAG
"""

import numpy as np
from scipy.optimize import root
import importlib
import inspect
import steady_state
import household_problem
from scipy.sparse import coo_matrix



# ==========================================
# 1. Solving and simulating household problem along transition path
# ==========================================

def solve_hh_path(model, do_print=False):
    """Solve household problem along transition path.
    
    Solves backwards from T-1 to 0 with time-varying prices from path arrays
    in a SINGLE backward pass through time.
    
    Args:
        model: HANCHousingModel with:
            - path.r[t], path.w[t], path.q_u[t], path.q_r[t]: prices at each date
            - path.sol_a[t], path.sol_c[t], etc.: policy functions at each date (output)
    """
    par = model.par
    path = model.path
    Nh = par.Nh if hasattr(par, 'Nh') else 2
    
    # Allocate path arrays for policies if needed
    if not hasattr(path, 'sol_a'):
        path.sol_a = np.zeros((par.T, par.Nfix, par.Nz, Nh, par.Na))
        path.sol_c = np.zeros((par.T, par.Nfix, par.Nz, Nh, par.Na))
        path.sol_pr_urban = np.zeros((par.T, par.Nfix, par.Nz, Nh, par.Na))
        path.sol_pr_rural = np.zeros((par.T, par.Nfix, par.Nz, Nh, par.Na))
    
    # Build time-varying price path dictionary
    prices_path = {
        'r': path.r,
        'w': path.w,
        'q_u': path.q_u,
        'q_r': path.q_r
    }
    
    # Solve ONCE with time-varying prices (single backward pass over T periods)
    hh = household_problem.HousingModel(model)
    policy_endog, value_endog = hh.solve_dcegm(prices_path=prices_path)
    
    # Interpolate policies from endogenous grids to regular grids for each period
    m_grid_regular = par.m_grid
    
    for t in range(par.T):
        for i_h in range(Nh):
            if t not in policy_endog[i_h]:
                continue
                
            pol = policy_endog[i_h][t]
            
            for i_fix in range(par.Nfix):
                for i_z in range(par.Nz):
                    for i_m in range(par.Na):
                        m_val = m_grid_regular[i_m]
                        
                        c_val = np.interp(m_val, pol["m"], pol["c"])
                        pr_rural_val = np.interp(m_val, pol["m"], pol["pr_rural"])
                        a_val = m_val - c_val
                        
                        path.sol_c[t, i_fix, i_z, i_h, i_m] = c_val
                        path.sol_a[t, i_fix, i_z, i_h, i_m] = a_val
                        path.sol_pr_rural[t, i_fix, i_z, i_h, i_m] = pr_rural_val
                        path.sol_pr_urban[t, i_fix, i_z, i_h, i_m] = 1.0 - pr_rural_val


def simulate_hh_path(model, do_print=False):
    """Simulate distribution forward and compute aggregates along transition path.
    
    Uses time-varying policy functions from path.sol_* arrays and forward
    simulates the distribution, computing aggregates at each date.
    
    Args:
        model: HANCHousingModel with:
            - path.sol_*[t]: policy functions at each date (input)
            - ss.D: initial distribution
            - path.A_hh[t], path.C_hh[t], etc.: aggregates (output)
    """
    par = model.par
    path = model.path
    ss = model.ss
    Nh = par.Nh if hasattr(par, 'Nh') else 2
    
    # Allocate distribution arrays if needed
    if not hasattr(path, 'D'):
        path.D = np.zeros((par.T, par.Nz, Nh, par.Na))
    
    # Initialize distribution
    if path.D.ndim == 5:
        path.D[0, 0] = ss.D.copy()
    else:
        path.D[0] = ss.D.copy()

    # Precompute quadrature for productivity shocks
    quad_points = np.linspace(0.5 / par.expn, 1.0 - 0.5 / par.expn, par.expn)
    quad_weights = np.ones(par.expn) / par.expn
    quad_z = steady_state.norm.ppf(quad_points) * par.sigma_psi

    # Unpack transition matrix for productivity
    z_trans = par.z_trans[0] if par.z_trans.ndim == 3 else par.z_trans

    # Simulate forward using transition operator
    Nstate = par.Nz * Nh * par.Na
    max_transitions = Nstate * par.Nz * 2 * par.expn * 2 + 1000
    age = 50.0

    for t in range(1, par.T):
        # Policies at t-1 (use first fixed type if present)
        a_policy = path.sol_a[t - 1, 0]
        pr_urban = path.sol_pr_urban[t - 1, 0]

        # Prices at t-1
        r_t = path.r[t - 1] if path.r.ndim == 1 else path.r[t - 1, 0]
        w_t = path.w[t - 1] if path.w.ndim == 1 else path.w[t - 1, 0]
        q_u_t = path.q_u[t - 1] if path.q_u.ndim == 1 else path.q_u[t - 1, 0]
        q_r_t = path.q_r[t - 1] if path.q_r.ndim == 1 else path.q_r[t - 1, 0]

        rows, cols, data, _ = steady_state.build_transition_coo(
            a_policy, pr_urban, z_trans, par.m_grid, quad_weights, quad_z,
            r_t, w_t, q_u_t, q_r_t, par.cfloor,
            par.inc0, par.inc1, par.inc2, par.zeta, par.h_u, par.h_r, age,
            max_transitions
        )
        P = coo_matrix((data, (rows, cols)), shape=(Nstate, Nstate)).tocsr()

        if path.D.ndim == 5:
            D_prev = path.D[t - 1, 0].reshape(-1)
            D_next = P @ D_prev
            D_next = D_next.reshape((par.Nz, Nh, par.Na))
            path.D[t, 0] = D_next
            if par.Nfix > 1:
                path.D[t, 1:] = D_next
        else:
            D_prev = path.D[t - 1].reshape(-1)
            D_next = P @ D_prev
            path.D[t] = D_next.reshape((par.Nz, Nh, par.Na))
    
    # Compute aggregates at each date
    if not hasattr(path, 'A_hh'):
        path.A_hh = np.zeros(par.T)
        path.C_hh = np.zeros(par.T)
        path.H_u_hh = np.zeros(par.T)
        path.H_r_hh = np.zeros(par.T)
    
    for t in range(par.T):
        # Use policy functions and distribution at date t
        if path.D.ndim == 5:
            D_t = path.D[t]
        else:
            D_t = path.D[t][None, :, :, :]

        path.A_hh[t] = np.sum(D_t * path.sol_a[t])
        path.C_hh[t] = np.sum(D_t * path.sol_c[t])
        path.H_u_hh[t] = np.sum(D_t[:, :, 1, :]) * par.h_u
        path.H_r_hh[t] = np.sum(D_t[:, :, 0, :]) * par.h_r








# ==========================================
# 2. Computing household Jacobian
# ==========================================

def compute_jacobian_household_one_step_forwards(model, dx=1e-4, do_print=False):
    """
    Compute household Jacobian using proper transition path method.
    
    For each input and shock date s:
    1. Set path.input[t] = ss.input for all t (steady state everywhere)
    2. Perturb: path.input[s] += dx (temporary shock only at date s)  
    3. Solve backwards from T-1 to 0 with time-varying prices
       - Agents at t < s anticipate the shock through value functions
       - Agents at t = s experience the shock directly
       - Agents at t > s know shock has passed
    4. Simulate forward with time-varying distribution
    5. Compute aggregates at each date t
    6. Jacobian[t,s] = (aggregate[t] - baseline[t]) / dx
    
    This gives the CORRECT upper triangular pattern:
    - Diagonal elements: Direct effect of shock
    - Upper triangle: Anticipation effects (t < s affected by future shock at s)
    - Lower triangle: Zero (can't be affected by future shocks)
    
    The household block outputs are aggregates:
    - A_hh: total household assets = ∑ D(z,h,m) * a(z,h,m)
    - C_hh: total consumption = ∑ D(z,h,m) * c(z,h,m)  
    - H_u_hh: urban housing demand = ∑ D(z,1,m) * h_u
    - H_r_hh: rural housing demand = ∑ D(z,0,m) * h_r
    
    Args:
        model: HANCHousingModel instance
        dx: Finite difference step size
        do_print: Print progress
        
    Returns:
        Dictionary of Jacobians {(output_name, input_name): matrix}
    """
    
    from copy import deepcopy
    
    par = model.par
    ss = model.ss
    path = model.path
    
    if do_print: 
        print(f'Computing household Jacobian (transition path method):')
        print(f'  Backward solve per (input, shock date) pair')
        print(f'  Total solves: {len(model.inputs_hh)} inputs × {par.T} dates = {len(model.inputs_hh) * par.T}')
    
    # a. Store original path
    path_original = deepcopy(path)
    
    # b. Initialize Jacobian storage
    jac_hh = {}
    for outputname in ['A_hh', 'C_hh', 'H_u_hh', 'H_r_hh']:
        for inputname in model.inputs_hh:
            jac_hh[(outputname, inputname)] = np.zeros((par.T, par.T))
    
    # c. Compute baseline: steady state path (no shocks)
    if do_print: print('  Computing baseline (steady state path)...', flush=True)
    
    # Set all inputs to steady state
    for inputname in model.inputs_hh:
        if path.__dict__[inputname].ndim == 1:
            path.__dict__[inputname][:] = ss.__dict__[inputname]
        else:
            path.__dict__[inputname][:, 0] = ss.__dict__[inputname]
    
    # Solve household path
    solve_hh_path(model, do_print=False)
    
    # Simulate forward from steady state distribution
    simulate_hh_path(model, do_print=False)
    
    # Store baseline aggregates
    baseline_aggregates = {
        'A_hh': path.A_hh[:].copy(),
        'C_hh': path.C_hh[:].copy(),
        'H_u_hh': path.H_u_hh[:].copy(),
        'H_r_hh': path.H_r_hh[:].copy(),
    }
    
    # d. For each input variable
    for inputname in model.inputs_hh:
        
        if do_print: print(f'  {inputname:15s}:', end='', flush=True)
        
        # For each shock date s
        for s in range(par.T):
            
            if do_print and s % 20 == 0: print(f' {s}', end='', flush=True)
            
            try:
                # i. Set up transition path with shock at date s
                for input_i in model.inputs_hh:
                    if path.__dict__[input_i].ndim == 1:
                        path.__dict__[input_i][:] = ss.__dict__[input_i]
                    else:
                        path.__dict__[input_i][:, 0] = ss.__dict__[input_i]
                
                # Perturb input at shock date s
                if path.__dict__[inputname].ndim == 1:
                    path.__dict__[inputname][s] += dx
                else:
                    path.__dict__[inputname][s, 0] += dx
                
                # ii. Solve backward from T-1 to 0 with time-varying prices
                # Agents at all dates t incorporate expectations of shock at s
                solve_hh_path(model, do_print=False)
                
                # iii. Simulate forward with time-varying policies and distribution
                simulate_hh_path(model, do_print=False)
                
                # iv. Compute Jacobian from aggregate deviations
                for outputname in ['A_hh', 'C_hh', 'H_u_hh', 'H_r_hh']:
                    for t in range(par.T):
                        perturbed_value = path.__dict__[outputname][t]
                        baseline_value = baseline_aggregates[outputname][t]
                        jac_hh[(outputname, inputname)][t, s] = (perturbed_value - baseline_value) / dx
                        
            except Exception as e:
                if do_print: print(f'\n  Warning: Failed at s={s}: {e}', flush=True)
                import traceback
                traceback.print_exc()
        
        if do_print: print('', flush=True)
    
    # e. Restore original state
    model.path = path_original
    
    if do_print: print('  Household Jacobian computed successfully\n')
    
    return jac_hh








# ==========================================
# 3. Handle block structure and compute non-hh Jacobians
# ==========================================

def evaluate_path_blocks(model, use_hh_jac=False):
    """
    Evaluate all blocks sequentially along the transition path.

    """
    
    par = model.par
    ss = model.ss
    path = model.path
    
    # Evaluate each block in DAG order
    for blockstr in model.blocks:
        
        if blockstr == 'hh':
            # Household block
            if use_hh_jac and hasattr(model, 'jac_hh'):
                # Linearized household solution using Jacobians
                # outputs_hh = ['a', 'c', 'h_u', 'h_r'] (lowercase) map to A_hh, C_hh, H_u_hh, H_r_hh
                for varname in ['A_hh', 'C_hh', 'H_u_hh', 'H_r_hh']:
                    
                    # Start from steady state
                    path.__dict__[varname][:, 0] = ss.__dict__[varname]
                    
                    # Add linearized deviations from each input
                    for inputname in model.inputs_hh: # contains 'r', 'w', 'q_u', 'q_r'
                        jac = model.jac_hh[(varname, inputname)]
                        ss_input = ss.__dict__[inputname]
                        path_input = path.__dict__[inputname][:, 0]
                        
                        # Jacobian matrix multiplication
                        path.__dict__[varname][:, 0] += jac @ (path_input - ss_input)
            
            else:
                # Non-linear household solution
                solve_hh_path(model)
                simulate_hh_path(model)
        
        else:
            # Production, mutual fund, or market clearing blocks
            module_name, func_name = blockstr.split('.')
            module = importlib.import_module(module_name)
            func = getattr(module, func_name)
            
            # Get variable names from function signature
            sig = inspect.signature(func)
            varnames = [p for p in sig.parameters.keys() 
                       if p not in ['par', 'ini', 'ss']]
            
            # Build inputs dictionary
            inputs = {name: path.__dict__[name] for name in varnames}
            
            # Call block function
            if hasattr(func, 'py_func'):
                func.py_func(par, model.ini, ss, **inputs)
            else:
                func(par, model.ini, ss, **inputs)


def get_hh_variable_name(outputname):
    """
    Convert outputs_hh name to actual variable name.
    Framework convention: outputs_hh = ['a', 'c', 'h_u', 'h_r'] (lowercase)
    Maps to actual variables: ['A_hh', 'C_hh', 'H_u_hh', 'H_r_hh'] (capitalized with _hh)
    """
    return f'{outputname.upper()}_hh'



def compute_jacobian_blocks_direct(model, dx=1e-4, do_print=False):
    """
    Compute Jacobians for all blocks using finite differences.
    WARNING - USES PERMANENT PRICE SHOCKS
    For each block, computes the local Jacobian:
    ∂(block outputs) / ∂(block inputs)
    
    Args:
        model: HANCHousingModel instance
        dx: Finite difference step size
        do_print: Print progress
        
    Returns:
        Dictionary of block Jacobians {(output, input): matrix}
    """
    
    par = model.par
    ss = model.ss
    path = model.path
    
    from copy import deepcopy
    path_original = deepcopy(path)
    
    jac_blocks = {}
    
    if do_print: print(f'\nComputing block Jacobians (direct method):')
    
    # Get list of all model variables
    all_vars = set()
    for blockstr in model.blocks:
        if blockstr == 'hh':
            continue
        
        module_name, func_name = blockstr.split('.')
        module = importlib.import_module(module_name)
        func = getattr(module, func_name)
        
        import inspect
        sig = inspect.signature(func)
        varnames = [p for p in sig.parameters.keys() 
                   if p not in ['par', 'ini', 'ss']]
        all_vars.update(varnames)
    
    # For each variable that could be an input
    for inputname in model.shocks + model.unknowns + [f'{o.upper()}_hh' for o in model.outputs_hh]:
        
        if inputname not in all_vars:
            continue
        
        if do_print: print(f'  Perturbing {inputname:15s}...', end='')
        
        # Reset to steady state
        for varname in all_vars:
            if hasattr(ss, varname):
                path.__dict__[varname][:, 0] = ss.__dict__[varname]
        
        # Baseline evaluation
        evaluate_path_blocks(model, use_hh_jac=False)
        baseline = {var: path.__dict__[var].copy() for var in all_vars}
        
        # Perturb each time period
        for s in range(par.T):
            
            # Reset
            for varname in all_vars:
                if hasattr(ss, varname):
                    path.__dict__[varname][:, 0] = ss.__dict__[varname]
            
            # Perturb at time s
            path.__dict__[inputname][s, 0] += dx
            
            # Re-evaluate blocks
            evaluate_path_blocks(model, use_hh_jac=False)
            
            # Compute Jacobian
            for outputname in all_vars:
                if outputname == inputname:
                    continue
                
                key = (outputname, inputname)
                if key not in jac_blocks:
                    jac_blocks[key] = np.zeros((par.T, par.T))
                
                for t in range(par.T):
                    jac_blocks[key][t, s] = (path.__dict__[outputname][t, 0] - 
                                            baseline[outputname][t, 0]) / dx
        
        if do_print: print(' done')
    
    # Restore
    model.path = path_original
    
    return jac_blocks






def compute_jacobians_complete(model, dx=1e-4, hh_method='direct', do_print=False):
    """
    Compute all Jacobians needed for transition path:
    1. Household Jacobian (selectable method)
    2. Block Jacobians
    3. Accumulate along DAG to get total Jacobians from unknowns to targets
    
    Args:
        model: HANCHousingModel instance
        dx: Finite difference step size
        hh_method: Household Jacobian computation method
                   - 'direct': Direct method (permanent shocks, full SS resolution)
                   - 'one_step_forwards': One-step backwards + full forwards simulation
        do_print: Print progress
    """
    
    par = model.par
    
    if do_print: print('='*60)
    if do_print: print(f'COMPUTING JACOBIANS (HH METHOD: {hh_method.upper()})')
    if do_print: print('='*60)
    
    # Step 1: Household Jacobian
    if do_print: print('\n1. Household Jacobian:')
    
    model.jac_hh = compute_jacobian_household_one_step_forwards(model, dx=dx, do_print=do_print)

    # Step 2: Full system Jacobian by finite differences
    if do_print: print('\n2. Full system Jacobian:')
    
    from copy import deepcopy
    path_original = deepcopy(model.path)
    
    # Initialize H_U (targets w.r.t. unknowns)
    model.H_U = np.zeros((len(model.targets) * par.T, len(model.unknowns) * par.T))
    
    # Set shocks to steady state
    for shockname in model.shocks:
        model.path.__dict__[shockname][:, 0] = model.ss.__dict__[shockname]
    
    # Baseline evaluation at steady state
    for unknownname in model.unknowns:
        model.path.__dict__[unknownname][:, 0] = model.ss.__dict__[unknownname]
    
    evaluate_path_blocks(model, use_hh_jac=True)
    
    baseline_targets = np.zeros((len(model.targets), par.T))
    for i, targetname in enumerate(model.targets):
        baseline_targets[i, :] = model.path.__dict__[targetname][:, 0]
    
    # Perturb each unknown at each time
    for i_unk, unknownname in enumerate(model.unknowns):
        
        if do_print: print(f'  {unknownname:15s}:', end='')
        
        for s in range(par.T):
            
            if do_print and s % 20 == 0: print(f' {s}', end='')
            
            # Reset unknowns
            for unk in model.unknowns:
                model.path.__dict__[unk][:, 0] = model.ss.__dict__[unk]
            
            # Perturb
            model.path.__dict__[unknownname][s, 0] += dx
            
            # Evaluate
            evaluate_path_blocks(model, use_hh_jac=True)
            
            # Store Jacobian
            for i_targ, targetname in enumerate(model.targets):
                perturbed = model.path.__dict__[targetname][:, 0]
                derivative = (perturbed - baseline_targets[i_targ, :]) / dx
                
                # Fill column corresponding to unknown i_unk at time s
                col_idx = i_unk * par.T + s
                model.H_U[i_targ * par.T:(i_targ + 1) * par.T, col_idx] = derivative
        
        if do_print: print('')
    
    # Restore
    model.path = path_original
    
    if do_print: print('\n' + '='*60)
    if do_print: print('JACOBIANS COMPUTED SUCCESSFULLY')
    if do_print: print('='*60 + '\n')
