"""
Diagnostic: validate household Jacobian and full system Jacobian H_U.

Tests:
1. HH Jacobian column-by-column: compare stored jac_hh against fresh
   numerical finite differences using the one-step method with correct
   sol saving/restoring.
2. Check Jacobian structure: sparsity, signs, magnitudes.
3. Validate H_U against numerical finite differences.

Usage (from notebook):
    import diagnostic
    diagnostic.validate_hh_jacobian(model_housing)
    diagnostic.check_jacobian_structure(model_housing)
    diagnostic.validate_H_U(model_housing)
"""

import numpy as np
from copy import deepcopy
import steady_state
import household_problem
from scipy.sparse import coo_matrix
from scipy.stats import norm


def _forward_simulate_from_scratch(model, sol_a, sol_c, sol_pr_urban, sol_pr_rural):
    """Forward-simulate distribution and compute aggregates (standalone)."""
    par = model.par
    ss = model.ss
    path = model.path
    Nh = par.Nh if hasattr(par, 'Nh') else 2

    D = np.zeros((par.T, par.Nz, Nh, par.Na))
    D[0] = ss.D.copy()

    quad_points = np.linspace(0.5 / par.expn, 1.0 - 0.5 / par.expn, par.expn)
    quad_weights = np.ones(par.expn) / par.expn
    quad_z = norm.ppf(quad_points) * par.sigma_psi
    z_trans = par.z_trans[0] if par.z_trans.ndim == 3 else par.z_trans

    Nstate = par.Nz * Nh * par.Na
    max_transitions = Nstate * par.Nz * 2 * par.expn * 2 + 1000
    age = 50.0

    for t in range(1, par.T):
        a_policy = sol_a[t - 1, 0]
        pr_urban_t = sol_pr_urban[t - 1, 0]

        r_t = path.r[t - 1] if path.r.ndim == 1 else path.r[t - 1, 0]
        w_t = path.w[t - 1] if path.w.ndim == 1 else path.w[t - 1, 0]
        q_u_t = path.q_u[t - 1] if path.q_u.ndim == 1 else path.q_u[t - 1, 0]
        q_r_t = path.q_r[t - 1] if path.q_r.ndim == 1 else path.q_r[t - 1, 0]

        rows, cols, data, _ = steady_state.build_transition_coo(
            a_policy, pr_urban_t, z_trans, par.m_grid, quad_weights, quad_z,
            r_t, w_t, q_u_t, q_r_t, par.cfloor,
            par.inc0, par.inc1, par.inc2, par.zeta, par.h_u, par.h_r, age,
            max_transitions
        )
        P = coo_matrix((data, (rows, cols)), shape=(Nstate, Nstate)).tocsr()
        D[t] = (P @ D[t - 1].reshape(-1)).reshape((par.Nz, Nh, par.Na))

    A_hh = np.zeros(par.T)
    C_hh = np.zeros(par.T)
    H_u_hh = np.zeros(par.T)
    H_r_hh = np.zeros(par.T)
    for t in range(par.T):
        A_hh[t] = np.sum(D[t] * sol_a[t, 0])
        C_hh[t] = np.sum(D[t] * sol_c[t, 0])
        H_u_hh[t] = np.sum(D[t][:, 1, :]) * par.h_u
        H_r_hh[t] = np.sum(D[t][:, 0, :]) * par.h_r

    return {'A_hh': A_hh, 'C_hh': C_hh, 'H_u_hh': H_u_hh, 'H_r_hh': H_r_hh}


def validate_hh_jacobian(model, test_inputs=None, test_dates=None, dx=1e-4):
    """
    Validate the household Jacobian by comparing the stored jac_hh
    against fresh numerical finite differences.
    """
    par = model.par
    ss = model.ss

    if not hasattr(model, 'jac_hh'):
        print("ERROR: model.jac_hh not found. Run compute_jacobians_complete first.")
        return

    if test_inputs is None:
        test_inputs = model.inputs_hh
    if test_dates is None:
        test_dates = [0, 1, 5, 10, 50]

    Nh = par.Nh if hasattr(par, 'Nh') else 2
    pol_shape = (par.T, par.Nfix, par.Nz, Nh, par.Na)

    # Save state
    path_original = deepcopy(model.path)
    sol_a_save = model.sol.a.copy()
    sol_c_save = model.sol.c.copy()
    sol_pr_u_save = model.sol.pr_urban.copy()
    sol_pr_r_save = model.sol.pr_rural.copy()

    # Baseline
    baseline = {
        'A_hh': np.full(par.T, ss.A_hh),
        'C_hh': np.full(par.T, ss.C_hh),
        'H_u_hh': np.full(par.T, ss.H_u_hh),
        'H_r_hh': np.full(par.T, ss.H_r_hh),
    }

    ss_policy_endog = model.hh_policy
    ss_value_endog = model.hh_value
    hh = household_problem.HousingModel(model)

    print("=" * 70)
    print("HOUSEHOLD JACOBIAN VALIDATION")
    print("Comparing stored jac_hh vs fresh numerical finite differences")
    print("=" * 70)

    for inputname in test_inputs:
        for s in test_dates:
            if s >= par.T:
                continue

            # Restore sol to SS
            model.sol.a[:] = sol_a_save
            model.sol.c[:] = sol_c_save
            model.sol.pr_urban[:] = sol_pr_u_save
            model.sol.pr_rural[:] = sol_pr_r_save

            # Set prices to SS + perturb at s
            path = model.path
            for inp in model.inputs_hh:
                if path.__dict__[inp].ndim == 1:
                    path.__dict__[inp][:] = ss.__dict__[inp]
                else:
                    path.__dict__[inp][:, 0] = ss.__dict__[inp]
            if path.__dict__[inputname].ndim == 1:
                path.__dict__[inputname][s] += dx
            else:
                path.__dict__[inputname][s, 0] += dx

            # Build perturbed policies from SAVED SS sol
            perturbed_a = np.broadcast_to(sol_a_save, pol_shape).copy()
            perturbed_c = np.broadcast_to(sol_c_save, pol_shape).copy()
            perturbed_pr_u = np.broadcast_to(sol_pr_u_save, pol_shape).copy()
            perturbed_pr_r = np.broadcast_to(sol_pr_r_save, pol_shape).copy()

            prices_path = {'r': path.r, 'w': path.w, 'q_u': path.q_u, 'q_r': path.q_r}

            policy_endog = {0: dict(ss_policy_endog[0]), 1: dict(ss_policy_endog[1])}
            value_endog = {0: dict(ss_value_endog[0]), 1: dict(ss_value_endog[1])}

            hh.solve_dcegm_one_step(s, policy_endog, value_endog, prices_path=prices_path)

            from transition import _write_policy_to_arrays
            _write_policy_to_arrays(s, policy_endog,
                                    perturbed_a, perturbed_c, perturbed_pr_u, perturbed_pr_r, par, Nh)

            if s - 1 >= 0:
                hh.solve_dcegm_one_step(s - 1, policy_endog, value_endog, prices_path=prices_path)
                _write_policy_to_arrays(s - 1, policy_endog,
                                        perturbed_a, perturbed_c, perturbed_pr_u, perturbed_pr_r, par, Nh)

            aggs = _forward_simulate_from_scratch(
                model, perturbed_a, perturbed_c, perturbed_pr_u, perturbed_pr_r)

            print(f"\n  Input={inputname}, shock_date={s}:")
            for outname in ['A_hh', 'C_hh', 'H_u_hh', 'H_r_hh']:
                fresh_col = (aggs[outname] - baseline[outname]) / dx
                stored_col = model.jac_hh[(outname, inputname)][:, s]

                max_abs_diff = np.max(np.abs(fresh_col - stored_col))
                max_abs_fresh = np.max(np.abs(fresh_col))
                max_abs_stored = np.max(np.abs(stored_col))

                status = "OK" if max_abs_diff < 1e-4 * max(1, max_abs_fresh) else "MISMATCH"
                print(f"    {outname:10s}: fresh_max={max_abs_fresh:.4e}, "
                      f"stored_max={max_abs_stored:.4e}, diff={max_abs_diff:.4e}  [{status}]")

    # Restore
    model.path = path_original
    model.sol.a[:] = sol_a_save
    model.sol.c[:] = sol_c_save
    model.sol.pr_urban[:] = sol_pr_u_save
    model.sol.pr_rural[:] = sol_pr_r_save
    print("\nDone.")


def check_jacobian_structure(model):
    """Print summary statistics of jac_hh and H_U."""

    if not hasattr(model, 'jac_hh'):
        print("model.jac_hh not found.")
        return

    print("=" * 60)
    print("JACOBIAN STRUCTURE DIAGNOSTICS")
    print("=" * 60)

    print("\n--- Household Jacobian jac_hh ---")
    for outname in ['A_hh', 'C_hh', 'H_u_hh', 'H_r_hh']:
        for inname in model.inputs_hh:
            J = model.jac_hh[(outname, inname)]
            diag = np.diag(J)
            upper = np.triu(J, k=1)
            lower = np.tril(J, k=-1)
            print(f"  ({outname:8s}, {inname:4s}): "
                  f"diag [{np.min(diag):+.2e}, {np.max(diag):+.2e}], "
                  f"upper max={np.max(np.abs(upper)):.2e}, "
                  f"lower max={np.max(np.abs(lower)):.2e}, "
                  f"frac_zero={np.mean(np.abs(J) < 1e-15):.2f}")

    if hasattr(model, 'H_U'):
        H = model.H_U
        print(f"\n--- System Jacobian H_U ---")
        print(f"  Shape: {H.shape}")
        print(f"  Max abs: {np.max(np.abs(H)):.4e}")
        print(f"  Frac zero: {np.mean(np.abs(H) < 1e-15):.4f}")
        try:
            cond = np.linalg.cond(H)
            rank = np.linalg.matrix_rank(H)
            print(f"  Condition number: {cond:.4e}")
            print(f"  Rank: {rank} / {H.shape[0]}")
        except Exception as e:
            print(f"  Cond/rank failed: {e}")

        T = model.par.T
        n_t = len(model.targets)
        n_u = len(model.unknowns)
        print(f"\n  Block structure ({n_t} targets x {n_u} unknowns, T={T}):")
        for i, tgt in enumerate(model.targets):
            for j, unk in enumerate(model.unknowns):
                block = H[i*T:(i+1)*T, j*T:(j+1)*T]
                print(f"    d({tgt})/d({unk}): max={np.max(np.abs(block)):.4e}, "
                      f"diag_max={np.max(np.abs(np.diag(block))):.4e}")


def validate_H_U(model, dx=1e-4, test_unknowns=None, test_dates=None):
    """
    Validate H_U by comparing against numerical finite differences of the
    full nonlinear system (evaluate_path_blocks with use_hh_jac=True).
    """
    from transition import evaluate_path_blocks

    par = model.par
    ss = model.ss

    if not hasattr(model, 'H_U'):
        print("ERROR: model.H_U not found.")
        return

    if test_unknowns is None:
        test_unknowns = model.unknowns
    if test_dates is None:
        test_dates = [0, 1, 10, 50]

    path_original = deepcopy(model.path)

    # Baseline
    for unk in model.unknowns:
        model.path.__dict__[unk][:, 0] = ss.__dict__[unk]
    for shk in model.shocks:
        model.path.__dict__[shk][:, 0] = ss.__dict__[shk]

    evaluate_path_blocks(model, use_hh_jac=True)
    baseline_targets = {}
    for tgt in model.targets:
        baseline_targets[tgt] = model.path.__dict__[tgt][:, 0].copy()

    print("=" * 60)
    print("H_U VALIDATION (numerical FD vs stored)")
    print("=" * 60)

    T = par.T
    for unknownname in test_unknowns:
        i_unk = model.unknowns.index(unknownname)
        for s in test_dates:
            if s >= T:
                continue

            for unk in model.unknowns:
                model.path.__dict__[unk][:, 0] = ss.__dict__[unk]
            for shk in model.shocks:
                model.path.__dict__[shk][:, 0] = ss.__dict__[shk]
            model.path.__dict__[unknownname][s, 0] += dx

            evaluate_path_blocks(model, use_hh_jac=True)

            col_idx = i_unk * T + s
            print(f"\n  Unknown={unknownname}, s={s}:")
            for i_tgt, tgtname in enumerate(model.targets):
                fresh = (model.path.__dict__[tgtname][:, 0] - baseline_targets[tgtname]) / dx
                stored = model.H_U[i_tgt * T:(i_tgt + 1) * T, col_idx]

                max_diff = np.max(np.abs(fresh - stored))
                max_fresh = np.max(np.abs(fresh))
                status = "OK" if max_diff < 1e-3 * max(1, max_fresh) else "MISMATCH"
                print(f"    {tgtname:20s}: fresh_max={max_fresh:.4e}, diff={max_diff:.4e}  [{status}]")

    model.path = path_original
    print("\nDone.")
