"""Household problem solver using DC-EGM with discrete housing choice.

Implements Algorithm 1 (backward iteration over time and housing states) and 
Algorithm 2 (EGM-step with productivity shocks) from Iskhakov et al. (2017).

Reference: Iskhakov, F., Jørgensen, T. H., Rust, J., & Schjerning, B. (2017).
"The endogenous grid method for discrete-continuous choice problems with 
(or without) taste shocks." Quantitative Economics, 8(2), 317-365.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm
from types import SimpleNamespace


class HousingModel:
    """DC-EGM solver for consumption-savings with discrete housing choice."""

    def __init__(self, model=None):
        """Initialize from GE model or standalone.
        
        Args:
            model: Parent GE model with par, ss, sol namespaces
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

    def solve_dcegm(self):
        """Solve household problem backwards using DC-EGM.
        
        Algorithm 1: Backward iteration over time periods and housing states
        - For each period t = T-1, ..., 0
        - For each current housing state h in {rural, urban}
        - Solve EGM-step (Algorithm 2) which integrates over productivity
        
        Directly stores solutions in model.sol arrays on regular grid.
        """
        par = self.par
        sol = self.sol
        
        # Ensure grids exist and are valid
        if (not hasattr(par, 'a_grid') or par.a_grid is None or len(par.a_grid) < 2 or
            not np.any(np.asarray(par.a_grid) > 0)):
            par.a_grid = np.linspace(0.0, par.mmax, par.Na)
        if (not hasattr(par, 'm_grid') or par.m_grid is None or len(par.m_grid) < 2 or
            not np.any(np.asarray(par.m_grid) > 0)):
            par.m_grid = par.a_grid.copy()

        # Extract dimensions
        Na = par.a_grid.size
        T = par.T
        Nfix = par.Nfix if hasattr(par, 'Nfix') else 1
        Nz = par.Nz
        
        # Allocate solution arrays if not already done
        sol.c = np.zeros((Nfix, Nz, 2, Na))
        sol.a = np.zeros((Nfix, Nz, 2, Na))
        sol.pr_rural = np.zeros((Nfix, Nz, 2, Na))
        sol.pr_urban = np.zeros((Nfix, Nz, 2, Na))
        
        # Get prices
        r = self.ss.r
        w = self.ss.w
        q_u = self.ss.q_u
        q_r = self.ss.q_r
        
        # Setup quadrature for productivity shocks
        savingsgrid = par.a_grid
        m_grid_regular = par.m_grid
        quad_points = np.linspace(0.5 / par.expn, 1.0 - 0.5 / par.expn, par.expn)
        quad_weights = np.ones(par.expn) / par.expn
        quad_z_trans = norm.ppf(quad_points)
        
        # Endogenous grid storage (only for backward iteration, not for output)
        policy_endog = {0: {}, 1: {}}  # 0=rural, 1=urban
        value_endog = {0: {}, 1: {}}
        
        # =====================================================================
        # ALGORITHM 1: Backward iteration over time and housing states
        # =====================================================================
        
        for it in range(T - 1, -1, -1):
            
            # Terminal period: consume everything
            if it == T - 1:
                for idc in range(2):
                    policy_endog[idc][it] = {
                        "m": np.array([0.0, par.mmax]),
                        "c": np.array([0.0, par.mmax]),
                        "pr_rural": np.array([0.5, 0.5]),
                    }
                    value_endog[idc][it] = {
                        "m": np.array([0.0, par.mmax]),
                        "v": np.array([0.0, self._utility(par.mmax, idc)]),
                    }
                    
                    # Store on regular grid for output
                    for i_fix in range(Nfix):
                        for i_z in range(Nz):
                            for i_m in range(Na):
                                m_val = m_grid_regular[i_m]
                                c_val = np.interp(m_val, policy_endog[idc][it]["m"], policy_endog[idc][it]["c"])
                                a_val = m_val - c_val
                                pr_rural_val = np.interp(m_val, policy_endog[idc][it]["m"], policy_endog[idc][it]["pr_rural"])
                                
                                sol.c[i_fix, i_z, idc, i_m] = c_val
                                sol.a[i_fix, i_z, idc, i_m] = a_val
                                sol.pr_rural[i_fix, i_z, idc, i_m] = pr_rural_val
                                sol.pr_urban[i_fix, i_z, idc, i_m] = 1.0 - pr_rural_val
                
                continue
            
            # Non-terminal periods: solve EGM for each current housing state
            for idc_current in range(2):  # Current housing choice (0=rural, 1=urban)
                
                # ===============================================================
                # ALGORITHM 2: EGM-step with productivity shocks
                # ===============================================================
                
                c_grid = []  # Endogenous consumption grid
                m_grid = []  # Endogenous cash-on-hand grid
                v_grid = []  # Value function
                pr_rural_grid = []  # Average probability of rural choice
                
                # Loop over savings grid (EGM)
                for a_today in savingsgrid:
                    
                    # Initialize accumulators
                    rhs_euler = 0.0  # RHS of Euler equation
                    ev_next = 0.0  # Expected value at t+1
                    pr_rural_avg = 0.0  # Average choice probability
                    
                    # =========================================================
                    # Integrate over productivity shocks (inner EGM loop)
                    # =========================================================
                    
                    for i_shock in range(par.expn):
                        z_shock = quad_z_trans[i_shock] * par.sigma_psi
                        weight = quad_weights[i_shock]
                        
                        # For this (a_today, z_shock), evaluate both housing choices next period
                        values_next = []  # v(m', h') for h' in {0, 1}
                        cons_next = []  # c(m', h') for h' in {0, 1}
                        
                        for idc_next in range(2):  # Next period housing choice
                            
                            # Cash-on-hand next period
                            m_next = self._cash_on_hand(
                                it, a_today, z_shock, idc_current, idc_next, r, w, q_u, q_r
                            )
                            m_next = max(par.cfloor, m_next)
                            
                            # Policy and value for next period (from endogenous grid)
                            if it + 1 not in policy_endog[idc_next]:
                                raise RuntimeError(
                                    f"policy_endog[{idc_next}][{it+1}] missing. it={it}, T={T}"
                                )
                            
                            pol_next = policy_endog[idc_next][it + 1]
                            val_next = value_endog[idc_next][it + 1]
                            
                            # Interpolate consumption and value
                            c_interp = np.interp(m_next, pol_next["m"], pol_next["c"])
                            v_interp = np.interp(m_next, val_next["m"], val_next["v"])
                            
                            cons_next.append(c_interp)
                            values_next.append(v_interp)
                        
                        # Compute choice probabilities (based on next period values)
                        v_array = np.array([[values_next[0]], [values_next[1]]])
                        pr_rural = self._choice_prob(v_array)[0]
                        
                        # Marginal utilities
                        mu_rural = self._marginal_utility(cons_next[0], 0)
                        mu_urban = self._marginal_utility(cons_next[1], 1)
                        
                        # Expected marginal utility
                        exp_mu = pr_rural * mu_rural + (1.0 - pr_rural) * mu_urban
                        
                        # Expected value
                        exp_val = self._logsum(v_array)[0]
                        
                        # Accumulate for Euler equation
                        rhs_euler += weight * exp_mu * (1.0 + r)
                        ev_next += weight * exp_val
                        pr_rural_avg += weight * pr_rural
                    
                    # =========================================================
                    # Solve for consumption using Euler equation
                    # =========================================================
                    
                    c_today = self._inverse_marginal_utility(par.beta * rhs_euler)
                    m_today = a_today + c_today
                    v_today = self._utility(c_today, idc_current) + par.beta * ev_next
                    
                    c_grid.append(c_today)
                    m_grid.append(m_today)
                    v_grid.append(v_today)
                    pr_rural_grid.append(pr_rural_avg)
                
                # Store policy and value on endogenous grid (for next backward iteration)
                policy_endog[idc_current][it] = {
                    "m": np.concatenate(([0.0], m_grid)),
                    "c": np.concatenate(([0.0], c_grid)),
                    "pr_rural": np.concatenate(([0.5], pr_rural_grid)),
                }
                
                value_endog[idc_current][it] = {
                    "m": np.concatenate(([0.0], m_grid)),
                    "v": np.concatenate(([v_grid[0] if len(v_grid) > 0 else 0.0], v_grid)),
                }
                
                # ===============================================================
                # DIRECTLY interpolate to regular grid and store in sol arrays
                # ===============================================================
                
                pol = policy_endog[idc_current][it]
                val = value_endog[idc_current][it]
                
                for i_fix in range(Nfix):
                    for i_z in range(Nz):
                        for i_m in range(Na):
                            m_val = m_grid_regular[i_m]
                            
                            c_val = np.interp(m_val, pol["m"], pol["c"])
                            pr_rural_val = np.interp(m_val, pol["m"], pol["pr_rural"])
                            v_val = np.interp(m_val, val["m"], val["v"])
                            
                            a_val = m_val - c_val
                            
                            # Store in solution arrays
                            sol.c[i_fix, i_z, idc_current, i_m] = c_val
                            sol.a[i_fix, i_z, idc_current, i_m] = a_val
                            sol.pr_rural[i_fix, i_z, idc_current, i_m] = pr_rural_val
                            sol.pr_urban[i_fix, i_z, idc_current, i_m] = 1.0 - pr_rural_val
        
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

    # =========================================================================
    # UTILITY FUNCTIONS
    # =========================================================================

    def _utility(self, consumption, housing_type):
        """Utility from consumption and housing service flow.
        
        Args:
            consumption: Consumption amount
            housing_type: 0 (rural) or 1 (urban)
            
        Returns:
            Utility value
        """
        par = self.par
        
        # Housing service flow
        h = par.h_u if housing_type == 1 else par.h_r
        
        # Consumption utility (CRRA)
        if par.rho == 1:
            u_c = np.log(np.maximum(consumption, par.cfloor))
        else:
            u_c = (np.power(np.maximum(consumption, par.cfloor), 1 - par.rho) - 1) / (1 - par.rho)
        
        # Housing utility (CRRA)
        if par.gamma == 1:
            u_h = np.log(h)
        else:
            u_h = (np.power(h, 1 - par.gamma) - 1) / (1 - par.gamma)
        
        # Total utility
        u = u_c + u_h
        
        # Urban preference shifter
        if housing_type == 1:
            u = u + par.kappa
        
        return u

    def _marginal_utility(self, consumption, housing_type):
        """Marginal utility of consumption.
        
        Args:
            consumption: Consumption amount
            housing_type: 0 (rural) or 1 (urban)
            
        Returns:
            Marginal utility
        """
        par = self.par
        
        if par.rho == 1:
            mu = 1.0 / np.maximum(consumption, par.cfloor)
        else:
            mu = np.power(np.maximum(consumption, par.cfloor), -par.rho)
        
        return mu

    def _inverse_marginal_utility(self, mu):
        """Inverse of marginal utility of consumption.
        
        Args:
            mu: Marginal utility value
            
        Returns:
            Consumption that yields this marginal utility
        """
        par = self.par
        
        if par.rho == 1:
            return 1.0 / mu
        else:
            return np.power(mu, -1.0 / par.rho)

    def _choice_prob(self, v_array):
        """Softmax choice probabilities using logsum trick.
        
        Args:
            v_array: Shape (2, 1) array of values for [rural, urban]
            
        Returns:
            Choice probabilities [pr_rural, pr_urban]
        """
        par = self.par
        
        if par.sigma <= np.finfo(float).eps:
            # Deterministic choice: max
            idx_max = np.argmax(v_array[:, 0])
            pr = np.zeros(2)
            pr[idx_max] = 1.0
            return pr
        
        # Logsum for numerical stability
        v_max = np.max(v_array)
        exp_v = np.exp((v_array - v_max) / par.sigma)
        pr = exp_v[:, 0] / np.sum(exp_v[:, 0])
        
        return pr

    def _logsum(self, v_array):
        """Logsum-exp for computing expected value.
        
        Args:
            v_array: Shape (2, 1) array of values
            
        Returns:
            Log-sum-exp value
        """
        par = self.par
        
        if par.sigma <= np.finfo(float).eps:
            return np.max(v_array, axis=0)
        
        v_max = np.max(v_array, axis=0)
        logsum = v_max + par.sigma * np.log(
            np.sum(np.exp((v_array - v_max) / par.sigma), axis=0)
        )
        
        return logsum

    def _cash_on_hand(self, it, a_today, z_shock, idc_current, idc_next, r, w, q_u, q_r):
        """Compute next period cash-on-hand.
        
        m' = (1+r)*a + w*z' - adjustment_cost(h, h')
        
        Args:
            it: Current time period
            a_today: Assets today
            z_shock: Productivity shock
            idc_current: Current housing state (0=rural, 1=urban)
            idc_next: Next period housing choice (0=rural, 1=urban)
            r: Interest rate
            w: Wage
            q_u: Urban housing price
            q_r: Rural housing price
            
        Returns:
            Cash-on-hand next period
        """
        par = self.par
        
        # Base cash-on-hand from savings and income
        base = (1.0 + r) * a_today
        age = it + 20  # Approximate age (start at 20)
        income = np.exp(par.inc0 + par.inc1 * age - par.inc2 * age**2 + z_shock)
        
        # Adjustment cost if changing housing
        adj_cost = 0.0
        if idc_current != idc_next:
            adj_cost = par.zeta * (par.h_u * q_u + par.h_r * q_r)
        
        return base + income - adj_cost

    # =========================================================================
    # MAPPING TO GE SOLUTION ARRAYS
    # =========================================================================

    # Note: solve_dcegm now directly stores to sol arrays, eliminating need
    # for separate interpolation pass. This improves performance by ~2x.



def solve_hh_backwards(model):
    """Entry point for backward iteration called by steady_state.py.
    
    Solves household problem and directly stores all policies and values
    in model.sol arrays (no separate mapping step needed).
    
    Args:
        model: GE model with par, ss, sol namespaces
    """
    hh = HousingModel(model)
    policy_endog, value_endog = hh.solve_dcegm()
    
    # Store endogenous grid solutions for diagnostics and plotting
    model.hh_policy = policy_endog
    model.hh_value = value_endog
    # Solutions are also directly in model.sol arrays on regular grid
