"""Household problem solver using DC-EGM with discrete housing choice.

Implements Algorithm 1 (backward iteration over time and housing states) and 
Algorithm 2 (EGM-step with productivity shocks) from Iskhakov et al. (2017).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm
from types import SimpleNamespace


class HousingModel:


    def __init__(self, model=None):
        """Initialize from GE model or standalone for demonstrating partial equilibrium.
        """
        if model is not None:
            self.par = model.par
            self.ss = model.ss
            self.sol = model.sol
            self.model_ge = model
        else:
            self.par = SimpleNamespace()
            self.ss = SimpleNamespace()
            self.sol = SimpleNamespace()
            self.model_ge = None

    # =========================================================================
    # MAIN SOLVER
    # =========================================================================

    def solve_dcegm(self, prices_path=None):
        """Solve household problem backwards using DC-EGM.
        
        Directly stores solutions in model.sol arrays on regular grid.
        
        Args:
            prices_path: Dictionary with time-varying prices {'r': array, 'w': array, 'q_u': array, 'q_r': array}
                        If None, uses steady state prices for all periods
        """
        par = self.par
        sol = self.sol
        
        # a. Ensure grids exist and are valid
        if (not hasattr(par, 'a_grid') or par.a_grid is None or len(par.a_grid) < 2 or
            not np.any(np.asarray(par.a_grid) > 0)):
            par.a_grid = np.linspace(0.0, par.mmax, par.Na)
        if (not hasattr(par, 'm_grid') or par.m_grid is None or len(par.m_grid) < 2 or
            not np.any(np.asarray(par.m_grid) > 0)):
            par.m_grid = par.a_grid.copy()

        # b. Extract dimensions
        Na = par.a_grid.size
        T = par.T
        Nfix = par.Nfix if hasattr(par, 'Nfix') else 1
        Nz = par.Nz
        
        # b. Allocate solution arrays if not already done
        sol.c = np.zeros((Nfix, Nz, 2, Na))
        sol.a = np.zeros((Nfix, Nz, 2, Na))
        sol.pr_rural = np.zeros((Nfix, Nz, 2, Na))
        sol.pr_urban = np.zeros((Nfix, Nz, 2, Na))
        
        # c. Setup prices - either time-varying or steady state
        if prices_path is None:
            # Steady state: same prices at all periods
            def get_prices(t):
                return self.ss.r, self.ss.w, self.ss.q_u, self.ss.q_r
        else:
            # Transition path: time-varying prices
            def get_prices(t):
                r_t = prices_path['r'][t] if prices_path['r'].ndim == 1 else prices_path['r'][t, 0]
                w_t = prices_path['w'][t] if prices_path['w'].ndim == 1 else prices_path['w'][t, 0]
                q_u_t = prices_path['q_u'][t] if prices_path['q_u'].ndim == 1 else prices_path['q_u'][t, 0]
                q_r_t = prices_path['q_r'][t] if prices_path['q_r'].ndim == 1 else prices_path['q_r'][t, 0]
                return r_t, w_t, q_u_t, q_r_t
        
        # d. Setup quadrature for productivity shocks
        savingsgrid = par.a_grid
        m_grid_regular = par.m_grid
        quad_points = np.linspace(0.5 / par.expn, 1.0 - 0.5 / par.expn, par.expn)
        quad_weights = np.ones(par.expn) / par.expn
        quad_z_trans = norm.ppf(quad_points)
        
        # e. Endogenous grid storage
        policy_endog = {0: {}, 1: {}}
        value_endog = {0: {}, 1: {}}
        

        # =====================================================================
        # ALGORITHM 1: Outer loop. Backward iteration over time.
        # =====================================================================
        
        for it in range(T - 1, -1, -1):
            
            # Get prices for current period
            r, w, q_u, q_r = get_prices(it)
            
            # a. Terminal period: consume everything 
            if it == T - 1:
                self._solve_terminal_period(
                    it, policy_endog, value_endog, m_grid_regular,
                    sol, Nfix, Nz, Na
                )
                continue
            
            # b. Non-terminal periods: solve EGM for each current housing state (0=rural, 1=urban)
            self._solve_non_terminal_period(
                it, policy_endog, value_endog, savingsgrid, m_grid_regular,
                quad_weights, quad_z_trans, r, w, q_u, q_r,
                sol, Nfix, Nz, Na
            )
        
        # Store endogenous grid solutions for reference
        self.policy_endog = policy_endog
        self.value_endog = value_endog

        # Sanity check: ensure arrays were populated
        if (not np.any(np.isfinite(sol.c)) or np.nanmax(sol.c) <= 0.0 or
            not np.any(np.isfinite(sol.a))):
            raise RuntimeError(
                "Household solver produced empty solution arrays. "
                "Check that grids are initialized and solve_hh_backwards() is called."
            )

        return policy_endog, value_endog

    def solve_dcegm_one_step(self, it, policy_endog, value_endog, prices_path=None,
                              force_non_terminal=False):
        """Solve a single backward step of DC-EGM for period it.

        Expects policy_endog/value_endog to contain period it+1 for non-terminal steps.
        Writes results into policy_endog/value_endog and sol arrays for period it.

        Args:
            force_non_terminal: If True, treat period T-1 as a normal non-terminal
                period (using continuation values at T). Required for Jacobian
                computation with converged infinite-horizon SS.
        """
        par = self.par
        sol = self.sol

        # Ensure grids exist
        if (not hasattr(par, 'a_grid') or par.a_grid is None or len(par.a_grid) < 2 or
            not np.any(np.asarray(par.a_grid) > 0)):
            par.a_grid = np.linspace(0.0, par.mmax, par.Na)
        if (not hasattr(par, 'm_grid') or par.m_grid is None or len(par.m_grid) < 2 or
            not np.any(np.asarray(par.m_grid) > 0)):
            par.m_grid = par.a_grid.copy()

        Na = par.a_grid.size
        Nfix = par.Nfix if hasattr(par, 'Nfix') else 1
        Nz = par.Nz

        if not hasattr(sol, 'a'):
            sol.c = np.zeros((Nfix, Nz, 2, Na))
            sol.a = np.zeros((Nfix, Nz, 2, Na))
            sol.pr_rural = np.zeros((Nfix, Nz, 2, Na))
            sol.pr_urban = np.zeros((Nfix, Nz, 2, Na))

        # Price getter
        if prices_path is None:
            def get_prices(t):
                return self.ss.r, self.ss.w, self.ss.q_u, self.ss.q_r
        else:
            def get_prices(t):
                r_t = prices_path['r'][t] if prices_path['r'].ndim == 1 else prices_path['r'][t, 0]
                w_t = prices_path['w'][t] if prices_path['w'].ndim == 1 else prices_path['w'][t, 0]
                q_u_t = prices_path['q_u'][t] if prices_path['q_u'].ndim == 1 else prices_path['q_u'][t, 0]
                q_r_t = prices_path['q_r'][t] if prices_path['q_r'].ndim == 1 else prices_path['q_r'][t, 0]
                return r_t, w_t, q_u_t, q_r_t

        quad_points = np.linspace(0.5 / par.expn, 1.0 - 0.5 / par.expn, par.expn)
        quad_weights = np.ones(par.expn) / par.expn
        quad_z_trans = norm.ppf(quad_points)

        r, w, q_u, q_r = get_prices(it)
        savingsgrid = par.a_grid
        m_grid_regular = par.m_grid

        if it == par.T - 1 and not force_non_terminal:
            self._solve_terminal_period(
                it, policy_endog, value_endog, m_grid_regular,
                sol, Nfix, Nz, Na
            )
        else:
            if (0 not in policy_endog) or (1 not in policy_endog):
                raise RuntimeError('policy_endog must include housing keys 0 and 1')
            if (it + 1) not in policy_endog[0] or (it + 1) not in policy_endog[1]:
                raise RuntimeError(f'policy_endog missing it+1={it+1} for one-step solve')

            self._solve_non_terminal_period(
                it, policy_endog, value_endog, savingsgrid, m_grid_regular,
                quad_weights, quad_z_trans, r, w, q_u, q_r,
                sol, Nfix, Nz, Na
            )

        return policy_endog, value_endog

    def _solve_terminal_period(self, it, policy_endog, value_endog, m_grid_regular,
                               sol, Nfix, Nz, Na):
        """Terminal-period policy: consume everything."""
        par = self.par

        for i_h in range(2):
            policy_endog[i_h][it] = {
                "m": np.array([0.0, par.mmax]),
                "c": np.array([0.0, par.mmax]),
                "pr_rural": np.array([0.5, 0.5]),
            }
            value_endog[i_h][it] = {
                "m": np.array([0.0, par.mmax]),
                "v": np.array([0.0, self._utility(par.mmax, i_h)]),
            }

            for i_fix in range(Nfix):
                for i_z in range(Nz):
                    for i_m in range(Na):
                        m_val = m_grid_regular[i_m]
                        c_val = np.interp(m_val, policy_endog[i_h][it]["m"], policy_endog[i_h][it]["c"])
                        a_val = m_val - c_val
                        pr_rural_val = np.interp(m_val, policy_endog[i_h][it]["m"], policy_endog[i_h][it]["pr_rural"])

                        sol.c[i_fix, i_z, i_h, i_m] = c_val
                        sol.a[i_fix, i_z, i_h, i_m] = a_val
                        sol.pr_rural[i_fix, i_z, i_h, i_m] = pr_rural_val
                        sol.pr_urban[i_fix, i_z, i_h, i_m] = 1.0 - pr_rural_val

    def _solve_non_terminal_period(self, it, policy_endog, value_endog, savingsgrid,
                                   m_grid_regular, quad_weights, quad_z_trans,
                                   r, w, q_u, q_r, sol, Nfix, Nz, Na):
        """Non-terminal DC-EGM step for a single period."""
        par = self.par

        for i_h_current in range(2):
            c_grid = []
            m_grid = []
            v_grid = []
            pr_rural_grid = []

            for a_today in savingsgrid:
                rhs_euler = 0.0
                ev_next = 0.0
                pr_rural_avg = 0.0

                for i_shock in range(par.expn):
                    z_shock = quad_z_trans[i_shock] * par.sigma_psi
                    weight = quad_weights[i_shock]

                    values_next = []
                    cons_next = []

                    for i_h_next in range(2):
                        m_next = self._cash_on_hand(
                            it, a_today, z_shock, i_h_current, i_h_next, r, w, q_u, q_r
                        )
                        m_next = max(par.cfloor, m_next)

                        if it + 1 not in policy_endog[i_h_next]:
                            raise RuntimeError(
                                f"policy_endog[{i_h_next}][{it+1}] missing. it={it}"
                            )

                        pol_next = policy_endog[i_h_next][it + 1]
                        val_next = value_endog[i_h_next][it + 1]

                        c_interp = np.interp(m_next, pol_next["m"], pol_next["c"])
                        v_interp = np.interp(m_next, val_next["m"], val_next["v"])

                        cons_next.append(c_interp)
                        values_next.append(v_interp)

                    v_array = np.array([[values_next[0]], [values_next[1]]])
                    pr_rural = self._choice_prob(v_array)[0]

                    mu_rural = self._marginal_utility(cons_next[0], 0)
                    mu_urban = self._marginal_utility(cons_next[1], 1)

                    exp_mu = pr_rural * mu_rural + (1.0 - pr_rural) * mu_urban
                    exp_val = self._logsum(v_array)[0]

                    rhs_euler += weight * exp_mu * (1.0 + r)
                    ev_next += weight * exp_val
                    pr_rural_avg += weight * pr_rural

                c_today = self._inverse_marginal_utility(par.beta * rhs_euler)
                m_today = a_today + c_today
                v_today = self._utility(c_today, i_h_current) + par.beta * ev_next

                c_grid.append(c_today)
                m_grid.append(m_today)
                v_grid.append(v_today)
                pr_rural_grid.append(pr_rural_avg)

            policy_endog[i_h_current][it] = {
                "m": np.concatenate(([0.0], m_grid)),
                "c": np.concatenate(([0.0], c_grid)),
                "pr_rural": np.concatenate(([0.5], pr_rural_grid)),
            }

            value_endog[i_h_current][it] = {
                "m": np.concatenate(([0.0], m_grid)),
                "v": np.concatenate(([v_grid[0] if len(v_grid) > 0 else 0.0], v_grid)),
            }

            pol = policy_endog[i_h_current][it]
            val = value_endog[i_h_current][it]

            for i_fix in range(Nfix):
                for i_z in range(Nz):
                    for i_m in range(Na):
                        m_val = m_grid_regular[i_m]

                        c_val = np.interp(m_val, pol["m"], pol["c"])
                        pr_rural_val = np.interp(m_val, pol["m"], pol["pr_rural"])
                        v_val = np.interp(m_val, val["m"], val["v"])

                        a_val = m_val - c_val

                        sol.c[i_fix, i_z, i_h_current, i_m] = c_val
                        sol.a[i_fix, i_z, i_h_current, i_m] = a_val
                        sol.pr_rural[i_fix, i_z, i_h_current, i_m] = pr_rural_val
                        sol.pr_urban[i_fix, i_z, i_h_current, i_m] = 1.0 - pr_rural_val



    # =========================================================================
    # UTILITY FUNCTIONS
    # =========================================================================

    def _utility(self, consumption, i_h):
        """Utility from consumption and housing service flow.
        """
        par = self.par
        
        # a. Housing service flow
        h = par.h_u if i_h == 1 else par.h_r
        
        # b. Consumption utility (CRRA)
        if par.rho == 1:
            u_c = np.log(np.maximum(consumption, par.cfloor))
        else:
            u_c = (np.power(np.maximum(consumption, par.cfloor), 1 - par.rho) - 1) / (1 - par.rho)
        
        # c. Housing utility (CRRA)
        if par.gamma == 1:
            u_h = np.log(h)
        else:
            u_h = (np.power(h, 1 - par.gamma) - 1) / (1 - par.gamma)
        
        # d. Total utility
        u = u_c + u_h
        
        # e. Urban preference shifter
        if i_h == 1:
            u = u + par.kappa
        
        return u

    def _marginal_utility(self, consumption, i_h):
        """Marginal utility of consumption.
        """
        par = self.par
        
        if par.rho == 1:
            mu = 1.0 / np.maximum(consumption, par.cfloor)
        else:
            mu = np.power(np.maximum(consumption, par.cfloor), -par.rho)
        
        return mu

    def _inverse_marginal_utility(self, mu):
        """Inverse of marginal utility of consumption.
        """
        par = self.par
        
        if par.rho == 1:
            return 1.0 / mu
        else:
            return np.power(mu, -1.0 / par.rho)

    def _choice_prob(self, v_array):
        """Softmax choice probabilities using logsum trick.
        """
        par = self.par
        
        if par.sigma <= np.finfo(float).eps:
            # Deterministic choice: max
            idx_max = np.argmax(v_array[:, 0])
            pr = np.zeros(2)
            pr[idx_max] = 1.0
            return pr
        
        # Logsum formula
        v_max = np.max(v_array)
        exp_v = np.exp((v_array - v_max) / par.sigma)
        pr = exp_v[:, 0] / np.sum(exp_v[:, 0])
        
        return pr

    def _logsum(self, v_array):
        """Logsum-exp for computing expected value.
        """
        par = self.par
        
        if par.sigma <= np.finfo(float).eps:
            return np.max(v_array, axis=0)
        
        v_max = np.max(v_array, axis=0)
        logsum = v_max + par.sigma * np.log(
            np.sum(np.exp((v_array - v_max) / par.sigma), axis=0)
        )
        
        return logsum

    def _cash_on_hand(self, it, a_today, z_shock, i_h_current, i_h_next, r, w, q_u, q_r):
        """Compute next period cash-on-hand depending on whether moving or not.

        MUST match cash_on_hand_numba in steady_state.py exactly for
        consistency between policy computation and simulation.
        """
        par = self.par
        
        # Fixed age for stationary (infinite-horizon) model.
        # Must match the age=50.0 used in build_transition_coo / simulate_hh_ss.
        age = 50.0
        
        base = (1.0 + r) * a_today
        age = it + 20  # Approximate age (start at 20)
        income = w * np.exp(par.inc0 + par.inc1 * age - par.inc2 * age**2 + z_shock)
        
        # Adjustment cost if changing housing
        adj_cost = 0.0
        if i_h_current != i_h_next:
            adj_cost = par.zeta * (par.h_u * q_u + par.h_r * q_r)
        
        return base + income - adj_cost


    # =========================================================================
    # Calling the solver and storing results
    # =========================================================================

def solve_hh_backwards(model):
    """Entry point for backward iteration called by steady_state.py.
    
    Solves household problem and directly stores all policies and values
    in model.sol arrays.
    """
    hh = HousingModel(model)
    policy_endog, value_endog = hh.solve_dcegm()
    
    # Store endogenous grid solutions for diagnostics and plotting
    model.hh_policy = policy_endog
    model.hh_value = value_endog




