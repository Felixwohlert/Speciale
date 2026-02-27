"""household_problem.py

DC-EGM solver for discrete housing choice integrated with GE framework.
Adapted from housing_simple.py (Iskhakov et al., 2017).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm
import matplotlib.pyplot as plt
from types import SimpleNamespace


class HousingModel:
	"""Consumption-savings model with discrete housing choice (DC-EGM)."""

	def __init__(self, model=None):
		"""Initialize from GE model or standalone."""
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

	def solve_dcegm(self):
		"""Solve household problem backwards using DC-EGM."""

		par = self.par
		
		# a. Extracting dimensions of grids and time
		Nz = par.Nz if hasattr(par, 'Nz') else 1
		T = par.T if hasattr(par, 'T') else par.Tbar
		Na = par.a_grid.size if hasattr(par, 'a_grid') else par.Na
		
		# b. Accessing prices from steady state or parameters if looking at PE
		r = self.ss.r if hasattr(self.ss, 'r') else par.r
		w = self.ss.w if hasattr(self.ss, 'w') else 1.0
		q_u = self.ss.q_u if hasattr(self.ss, 'q_u') else par.q_u
		q_r = self.ss.q_r if hasattr(self.ss, 'q_r') else par.q_r
		
		# c. Savings grid and numerical quadrature to integrate over income shock
		savingsgrid = par.a_grid if hasattr(par, 'a_grid') else np.linspace(0.0, par.mmax, par.Na)
		quadp = np.linspace(0.5 / par.expn, 1.0 - 0.5 / par.expn, par.expn)
		quadw = np.ones(par.expn) / par.expn
		quadstnorm = norm.ppf(quadp)

		# d. Local storage for choice-specific value and policy functions with dimensions T x 2 x 2 x Nz
		policy = [[[[None for _ in range(T)] for _ in range(2)] for _ in range(2)] for _ in range(Nz)]
		value = [[[[None for _ in range(T)] for _ in range(2)] for _ in range(2)] for _ in range(Nz)]

		# e. Main loop over productivity types
		for iz in range(Nz):
			z_val = par.z_grid[iz] if hasattr(par, 'z_grid') else 0.0
			
			# i. Loop backwards over time from T-1 to 0
			for it in range(T - 1, -1, -1):
				
				# o. In the terminal period, households consume everything they have
				if it == T - 1:
					for idc_prev in range(2):
						for idc in range(2):
							policy[iz][idc_prev][idc][it] = {
								"m": np.array([0.0, par.mmax]),
								"c": np.array([0.0, par.mmax]),
								"pr_rural": np.array([np.nan, np.nan]),
							}
							value[iz][idc_prev][idc][it] = {
								"m": np.array([0.0, par.mmax]), 
								"v": np.array([0.0, np.nan])
							}
					continue

				# oo. Periods before T-1
				for idc_prev in range(2):  # previous housing type (0=rural, 1=urban)
					for idc in range(2):    # current housing type (0=rural, 1=urban)
						
						# a. compute cash-on-hand over the savings grid for next period
						w1 = self._budget(it, savingsgrid, quadstnorm * par.sigma_psi, idc_prev, idc, r, z=z_val)
						w1 = np.maximum(par.cfloor, w1)

						# b. Value functions for next period, conditional on current housing type idc
						vl1 = np.zeros((2, w1.size))
						for idc_next in range(2):
							vl1[idc_next, :] = self._value_function(iz, idc, idc_next, it + 1, w1.ravel(), value)

						# c. Choice probabilities over next period housing types
						pr_0 = self._chpr(vl1)  # probability of choosing type 0
						pr_1 = 1.0 - pr_0       # probability of choosing type 1

						# d. Interpolate consumption policies for next period
						c1 = np.zeros((2, w1.size))
						for idc_next in range(2):
							c1[idc_next, :] = np.interp(
								w1.ravel(), policy[iz][idc][idc_next][it + 1]["m"], policy[iz][idc][idc_next][it + 1]["c"]
							)

						# e. Expected marginal utility
						mu1 = pr_0 * self._mutil(c1[0, :], 0) + pr_1 * self._mutil(c1[1, :], 1)
						mu1 = mu1.reshape(w1.shape)  # reshape back to (expn, Na)
						pr_0_m = np.dot(quadw, pr_0.reshape(w1.shape)) # probability of choosing rural computed over the savings grid
						rhs = np.dot(quadw, mu1 * (1.0 + r))
						cons0 = self._imutil(par.df * rhs)
						m_grid = savingsgrid + cons0
						c_grid = cons0
			
						# f. Store policy function for current period, housing choice, and productivity type
						policy[iz][idc_prev][idc][it] = {
							"m": np.concatenate(([0.0], m_grid)),
							"c": np.concatenate(([0.0], c_grid)),
							"pr_rural": np.concatenate(([np.nan], pr_0_m)),
						}

						# f. Expected value function
						ev_vec = self._logsum(vl1)
						ev_vec = ev_vec.reshape(w1.shape)  # reshape back to (expn, Na)
						ev = np.dot(quadw, ev_vec)
						v_grid = self._util(cons0, idc + 1) + par.df * ev
						
						value[iz][idc_prev][idc][it] = {
							"m": np.concatenate(([0.0], m_grid)),
							"v": np.concatenate(([ev[0]], v_grid)),
						}
		
		# f. Store solution
		self.policy = policy
		self.value = value
		return policy, value












	# --- preferences ---
	def _util(self, consumption, housing_type):
		par = self.par

		# a. utility from consumption
		housing = par.h_u if housing_type == 1 else par.h_r
		if par.rho == 1:
			u_c = np.log(np.maximum(consumption, par.cfloor))
		else:
			u_c = (np.power(np.maximum(consumption, par.cfloor), 1 - par.rho) - 1) / (1 - par.rho)

		# b. utility from housing
		if par.gamma == 1:
			u_h = np.log(housing)
		else:
			u_h = (np.power(housing, 1 - par.gamma) - 1) / (1 - par.gamma)
		u = u_c + u_h
	
		if housing_type == 1:
			u = u + par.kappa

		return u

	def _mutil(self, consumption, housing_type):
		par = self.par

		# a. marginal utility of consumption
		if par.rho == 1:
			mu = 1.0 / np.maximum(consumption, par.cfloor)
		else:
			mu = np.power(np.maximum(consumption, par.cfloor), -par.rho)

		return mu

	def _imutil(self, mu):
		par = self.par

		# inverse of marginal utility
		if par.rho == 1:
			return 1.0 / mu
		return np.power(mu, -1.0 / par.rho)

	def _income(self, it, shock, z=0.0):
		par = self.par
		age = it + 19
		return np.exp(par.inc0 + par.inc1 * age - par.inc2 * age * age + shock + z)

	def _adjustment_cost(self, housing_type_prev, housing_type_new, q_u, q_r):
		par = self.par
		if housing_type_prev == housing_type_new:
			return 0.0
		else:
			return par.zeta * (par.h_u * q_u + par.h_r * q_r)

	def _budget(self, it, savings, shocks, housing_type_prev, housing_type_new, r, z=0.0):
		par = self.par
		ss = self.ss
		
		# Get prices
		q_u = ss.q_u if hasattr(ss, 'q_u') else par.q_u
		q_r = ss.q_r if hasattr(ss, 'q_r') else par.q_r
		
		# a. returns labor + capital income. it is 0-based, income uses it+1
		shocks = np.asarray(shocks)
		savings = np.asarray(savings)
		nshocks = shocks.size
		base = (1.0 + r) * savings[None, :]
		base = np.ones((nshocks, 1)) * base
		inc = self._income(it + 1, shocks, z=z)[:, None]

		# b. subtract adjustment cost if moving between housing types
		if housing_type_prev is not None and housing_type_new is not None:
			adj_cost = self._adjustment_cost(housing_type_prev, housing_type_new, q_u, q_r)
			return base + inc - adj_cost
		else:
			return base + inc

	# --- choice probabilities ---
	def _logsum(self, x):
		par = self.par

		# a. checks if sigma is large enough
		if par.sigma <= np.finfo(float).eps:
			return np.max(x, axis=0)
		
		# b. computes log-sum-exp
		mx = np.max(x, axis=0)
		return mx + par.sigma * np.log(np.sum(np.exp((x - mx) / par.sigma), axis=0))

	def _chpr(self, x):
		par = self.par

		if par.sigma <= np.finfo(float).eps:
			return (np.argmax(x, axis=0) == 0).astype(float)
		mx = np.max(x, axis=0)

		# a. probability of first row, x shape (2, ...)
		ex = np.exp((x - mx) / par.sigma)
		return ex[0] / np.sum(ex, axis=0)

	def _value_function(self, iz, idc_prev, idc, it, x, value):
		par = self.par

		# idc_prev: housing type in period t (0-based)
		# idc: housing type in period t+1 (0-based)
		vf = value[iz][idc_prev][idc][it]
		if vf is None or len(vf["m"]) < 2:
			raise ValueError(f"Value function not available for idc_prev={idc_prev}, idc={idc}, t={it}")
		x = np.asarray(x)
		res = np.empty_like(x, dtype=float)
		m_grid = vf["m"]
		v_grid = vf["v"]
		T = par.T if hasattr(par, 'T') else par.Tbar
		mask = (x < m_grid[1]) | (it == T - 1)
		# housing_type for util: convert 0-based to 1-based
		res[mask] = self._util(x[mask], idc + 1) + par.df * v_grid[0]
		res[~mask] = np.interp(x[~mask], m_grid, v_grid)
		return res





#################################
# --- GE Framework Interface ---#
#################################

def solve_hh_backwards(model):
	"""
	Solve household problem and map to GE framework output arrays.
	
	Parameters:
	- model: GE model instance with par, ss, sol namespaces
	"""
	
	# Create solver instance
	hh_model = HousingModel(model)
	
	# Solve DC-EGM
	policy, value = hh_model.solve_dcegm()

	# Store full solution for plotting/diagnostics
	model.ss.hh_policy = policy
	model.ss.hh_value = value
	model.ss.hh_model = hh_model
	
	# Map to GE framework output arrays
	_map_to_ge_arrays(model, hh_model, policy, value)






def _map_to_ge_arrays(model, hh_model, policy, value):
	"""
	Map DC-EGM solution (policy/value dicts) to GE framework grid arrays.
	
	Includes housing state dimension to properly track which state agents are in.
	
	Parameters:
	- model: GE model instance
	- hh_model: HousingModel instance with helper functions
	- policy: policy[iz][idc_prev][idc][it] dict arrays
	- value: value[iz][idc_prev][idc][it] dict arrays
	"""
	
	par = model.par
	ss = model.ss
	
	# Extract dimensions
	Nfix = par.Nfix if hasattr(par, 'Nfix') else 1
	Nz = par.Nz if hasattr(par, 'Nz') else 1
	Na = par.a_grid.size if hasattr(par, 'a_grid') else par.Na
	Nh = 2  # number of housing states (0=rural, 1=urban)
	
	# Grids
	a_grid = par.a_grid if hasattr(par, 'a_grid') else np.linspace(0.0, par.mmax, par.Na)
	m_grid = par.m_grid if hasattr(par, 'm_grid') else a_grid.copy()
	
	# Create/reinitialize output arrays with housing state dimension: (Nfix, Nz, Nh, Na)
	# Note: Framework may have pre-allocated 3D arrays, so we force 4D reshape
	model.sol.a = np.zeros((Nfix, Nz, Nh, Na))
	model.sol.c = np.zeros((Nfix, Nz, Nh, Na))
	model.sol.pr_urban = np.zeros((Nfix, Nz, Nh, Na))
	model.sol.pr_rural = np.zeros((Nfix, Nz, Nh, Na))
	model.ss.vbeg_a = np.zeros((Nfix, Nz, Nh, Na))
	model.ss.v_choice_rural = np.zeros((Nfix, Nz, Nh, Na))
	model.ss.v_choice_urban = np.zeros((Nfix, Nz, Nh, Na))
	
	# Populate output arrays for each housing state
	for i_fix in range(Nfix):
		for i_z in range(Nz):
			for i_housing in range(Nh):
				for i_a in range(Na):
					
					m_val = m_grid[i_a]
					
					# Beginning of period housing state determines idc_prev
					idc_prev = i_housing
					
					# Compute value and consumption for each next-period choice
					v_choices = np.zeros(2)
					c_choices = np.zeros(2)
					
					for idc in range(2):
						# Use policy from middle of life (time period T//2)
						it = par.T // 2 if hasattr(par, 'T') else par.Tbar // 2
						pol = policy[i_z][idc_prev][idc][it]
						
						if pol["m"] is not None and len(pol["m"]) > 1:
							c_choices[idc] = np.interp(m_val, pol["m"], pol["c"])
						
						vf = value[i_z][idc_prev][idc][it]
						if vf["m"] is not None and len(vf["m"]) > 1:
							v_choices[idc] = np.interp(m_val, vf["m"], vf["v"])
					
					# Choice probabilities
					pr_rural = hh_model._chpr(v_choices.reshape(2, 1)).item()
					pr_urban = 1.0 - pr_rural
					
					# Expected consumption
					c_expected = pr_rural * c_choices[0] + pr_urban * c_choices[1]
					a_expected = m_val - c_expected
					
					# Expected value
					v_expected = hh_model._logsum(v_choices.reshape(2, 1)).item()
					
					# Store in output arrays
					model.sol.c[i_fix, i_z, i_housing, i_a] = c_expected
					model.sol.a[i_fix, i_z, i_housing, i_a] = a_expected
					model.sol.pr_urban[i_fix, i_z, i_housing, i_a] = pr_urban
					model.sol.pr_rural[i_fix, i_z, i_housing, i_a] = pr_rural
					model.ss.vbeg_a[i_fix, i_z, i_housing, i_a] = v_expected
					model.ss.v_choice_rural[i_fix, i_z, i_housing, i_a] = v_choices[0]
					model.ss.v_choice_urban[i_fix, i_z, i_housing, i_a] = v_choices[1]
