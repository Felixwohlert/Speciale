"""housing_simple.py

Simple DC-EGM solver with discrete housing choice (rural vs urban).
Adapted from model_retirement.m (Iskhakov et al., 2017).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm
import matplotlib.pyplot as plt
from types import SimpleNamespace


class HousingModel:
	"""Consumption-savings model with discrete housing choice (DC-EGM)."""

	def __init__(self, **kwargs):
		self.par = SimpleNamespace()
		self.settings(**kwargs)

	def settings(self, **kwargs):
		""" Baseline parameters """

		par = self.par

		par.Tbar = 25
		par.ngridm = 500 
		par.mmax = 200.0
		par.expn = 5
		par.nsims = 10
		par.init = (10.0, 30.0)
		par.r = 0.05
		par.df = 0.95
		par.rho = 1.95
		par.gamma = 2.0

		# a. housing parameters
		par.h_r = 10.0  # rural housing service level
		par.h_u = 10.0  # urban housing service level
		par.q_r = 1.0  # price of rural housing
		par.q_u = 5.0  # price of urban housing relative to rural
		par.zeta = 0.1  # transaction cost as fraction of house value when switching housing types
		par.kappa = 0.1  # additive preference shifter for urban housing in marginal utility

		# b. income parameters
		par.inc0 = 0.75
		par.inc1 = 0.04
		par.inc2 = 0.0002
		par.cfloor = 0.001

		# c. smoothing parameter for choice probabilities
		par.sigma = 0.02

		# d. productivity types (fixed grid)
		par.z_grid = np.array([0.1, 0.2])
		par.z_w = np.array([0.5, 0.5])  # weights for each productivity type
		par.Nz = len(par.z_grid)

		for key, val in kwargs.items():
			setattr(par, key, val)

		# policy[iz][idc_prev][idc][t] and value[iz][idc_prev][idc][t]
		self.policy = [[[[None for _ in range(par.Tbar)] for _ in range(2)] for _ in range(2)] for _ in range(par.Nz)]
		self.value = [[[[None for _ in range(par.Tbar)] for _ in range(2)] for _ in range(2)] for _ in range(par.Nz)]
		self.sims = {}



	# --- preferences ---
	def util(self, consumption, housing_type):

		par = self.par

		# a. utility from consumption
		housing = par.h_u if housing_type == 1 else par.h_r
		if par.rho == 1:
			u_c = np.log(consumption)
		else:
			u_c = (np.power(consumption, 1 - par.rho) - 1) / (1 - par.rho)

		# b. utility from housing
		if par.gamma == 1:
			u_h = np.log(housing)
		else:
			u_h = (np.power(housing, 1 - par.gamma) - 1) / (1 - par.gamma)
		u = u_c + u_h
	
		if housing_type == 1:
			u = u + par.kappa

		return u

	def mutil(self, consumption, housing_type):

		par = self.par

		# a. marginal utility of consumption
		if par.rho == 1:
			mu = 1.0 / consumption
		else:
			mu = np.power(consumption, -par.rho)
		
		# b. additive preference shifter for urban housing (housing_type=1 is urban)
		if housing_type == 1:
			mu = mu + par.kappa
		
		return mu

	def imutil(self, mu):

		par = self.par

		# a. inverse marginal utility of consumption
		if par.rho == 1:
			return 1.0 / mu
		return np.power(mu, -1.0 / par.rho)
	







	# --- income and budget ---
	def income(self, it, shock, z=0.0):

		par = self.par

		# a. income - it is 1-based (t=1 is age 20)
		age = it + 19
		return np.exp(par.inc0 + par.inc1 * age - par.inc2 * age * age + shock + z)
	
	def adjustment_cost(self, housing_type_prev, housing_type_new):

		par = self.par

		"""Cost of moving from one housing type to another."""
		if housing_type_prev == housing_type_new:
			return 0.0  # No cost if staying in same type
		else:
			# Cost of switching housing types
			return par.zeta * (par.h_u * par.q_u + par.h_r * par.q_r)

	def budget(self, it, savings, shocks, housing_type_prev=None, housing_type_new=None, z=0.0):

		par = self.par

		# a. returns labor + capital income. it is 0-based, income uses it+1
		shocks = np.asarray(shocks)
		savings = np.asarray(savings)
		nshocks = shocks.size
		base = (1.0 + par.r) * savings[None, :]
		base = np.ones((nshocks, 1)) * base
		inc = self.income(it + 1, shocks, z=z)[:, None]

		# b. subtract adjustment cost if moving between housing types
		if housing_type_prev is not None and housing_type_new is not None:
			adj_cost = self.adjustment_cost(housing_type_prev, housing_type_new)
			return base + inc - adj_cost
		else:
			return base + inc






	# --- choice probabilities ---
	def logsum(self, x):

		par = self.par

		# a. checks if sigma is large enough
		if par.sigma <= np.finfo(float).eps:
			return np.max(x, axis=0)
		
		# b. computes log-sum-exp
		mx = np.max(x, axis=0)
		return mx + par.sigma * np.log(np.sum(np.exp((x - mx) / par.sigma), axis=0))

	def chpr(self, x):

		par = self.par

		if par.sigma <= np.finfo(float).eps:
			return (np.argmax(x, axis=0) == 0).astype(float)
		mx = np.max(x, axis=0)

		# a. probability of first row, x shape (2, ...)
		ex = np.exp((x - mx) / par.sigma)
		return ex[0] / np.sum(ex, axis=0)
	

	# --- value function with analytical constrained region ---
	def value_function(self, iz, idc_prev, idc, it, x):

		par = self.par

		# idc_prev: housing type in period t (0-based)
		# idc: housing type in period t+1 (0-based)
		# it is 0-based
		vf = self.value[iz][idc_prev][idc][it]
		if vf is None or len(vf["x"]) < 2:
			raise ValueError(f"Value function not available for idc_prev={idc_prev}, idc={idc}, t={it}")
		x = np.asarray(x)
		res = np.empty_like(x, dtype=float)
		xgrid = vf["x"]
		ygrid = vf["y"]
		mask = (x < xgrid[1]) | (it == par.Tbar - 1)
		# housing_type for util: convert 0-based to 1-based
		res[mask] = self.util(x[mask], idc + 1) + par.df * ygrid[0]
		res[~mask] = np.interp(x[~mask], xgrid, ygrid)
		return res













	# --- solver (DC-EGM) ---
	def solve_dcegm(self):

		par = self.par

		if par.sigma < np.finfo(float).eps and par.sigma > np.finfo(float).eps:
			raise ValueError(
				"Income shocks without taste shocks not supported (discontinuous EV)."
			)

		quadp = np.linspace(0.5 / par.expn, 1.0 - 0.5 / par.expn, par.expn)
		quadw = np.ones(par.expn) / par.expn
		quadstnorm = norm.ppf(quadp)
		savingsgrid = np.linspace(0.0, par.mmax, par.ngridm)


		# loop backwards over from period T - 1 to 0
		for iz in range(par.Nz):
			z_val = par.z_grid[iz]
			for it in range(par.Tbar - 1, -1, -1):
				print(f"Solving period {it} (iz={iz})...")
				if it == par.Tbar - 1:
					for idc_prev in range(2):
						for idc in range(2):
							self.policy[iz][idc_prev][idc][it] = {
								"x": np.array([0.0, par.mmax]),
								"y": np.array([0.0, par.mmax]),
								"pr_rural": np.array([np.nan, np.nan]),
							}
							self.value[iz][idc_prev][idc][it] = {"x": np.array([0.0, par.mmax]), "y": np.array([0.0, np.nan])}
					print(f"  Terminal period {it} initialized (iz={iz})")
					continue

				for idc_prev in range(2):  # previous housing type (0=rural, 1=urban)
					for idc in range(2):    # next housing type (0=rural, 1=urban)
						print(f"  Computing policy[{iz}][{idc_prev}][{idc}][{it}]")

						# a. compute cash-on-hand grid for next period
						w1 = self.budget(it, savingsgrid, quadstnorm * par.sigma, idc_prev, idc, z=z_val)
						w1 = np.maximum(par.cfloor, w1)

						# b. Value functions for next period, conditional on current housing type idc
						vl1 = np.zeros((2, w1.size))
						for idc_next in range(2):
							vl1[idc_next, :] = self.value_function(iz, idc, idc_next, it + 1, w1.ravel())

						# c. Choice probabilities over next period housing types
						pr_0 = self.chpr(vl1)  # probability of choosing type 0
						pr_1 = 1.0 - pr_0       # probability of choosing type 1

						# d. Interpolate consumption policies for next period
						c1 = np.zeros((2, w1.size))
						for idc_next in range(2):
							c1[idc_next, :] = np.interp(
								w1.ravel(), self.policy[iz][idc][idc_next][it + 1]["x"], self.policy[iz][idc][idc_next][it + 1]["y"]
							)

						# e. Expected marginal utility
						mu1 = pr_0 * self.mutil(c1[0, :], 0) + pr_1 * self.mutil(c1[1, :], 1)
						mu1 = mu1.reshape(w1.shape)  # reshape back to (expn, ngridm)
						pr_0_m = np.dot(quadw, pr_0.reshape(w1.shape))     # probability of choosing the rural area in next period
						rhs = np.dot(quadw, mu1 * (1.0 + par.r))
						cons0 = self.imutil(par.df * rhs)
						xgrid = savingsgrid + cons0
						ygrid = cons0
						self.policy[iz][idc_prev][idc][it] = {
							"x": np.concatenate(([0.0], xgrid)),
							"y": np.concatenate(([0.0], ygrid)),
							"pr_rural": np.concatenate(([np.nan], pr_0_m)),
						}

						# f. Expected value function
						ev_vec = self.logsum(vl1)
						ev_vec = ev_vec.reshape(w1.shape)  # reshape back to (expn, ngridm)
						ev = np.dot(quadw, ev_vec)
						vgrid = self.util(cons0, idc + 1) + par.df * ev
						self.value[iz][idc_prev][idc][it] = {
							"x": np.concatenate(([0.0], xgrid)),
							"y": np.concatenate(([ev[0]], vgrid)),
						}
						print(f"    Computed value[{iz}][{idc_prev}][{idc}][{it}]")










	# --- plotting ---
	def plot_policy(self, iz=0):

		par = self.par

		fig, ax = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
		for it in range(par.Tbar - 1, -1, -1):
			# plot stayers: rural->rural and urban->urban
			ax[0].plot(self.policy[iz][0][0][it]["x"], self.policy[iz][0][0][it]["y"], lw=1)
			ax[1].plot(self.policy[iz][1][1][it]["x"], self.policy[iz][1][1][it]["y"], lw=1)

		for a in ax:
			a.set_xlim(0, par.mmax)
			a.set_xlabel("Wealth")
			a.grid(True)
		ax[0].set_title(f"Rural housing (h={par.h_r})")
		ax[1].set_title(f"Urban housing (h={par.h_u})")
		ax[0].set_ylabel("Optimal consumption")
		fig.suptitle(f"optimal consumption rules")
		plt.show()

		# plot rural choice probability as a function of cash-on-hand
		fig, ax = plt.subplots(1, 1, figsize=(7, 5))
		for it in range(par.Tbar - 1, -1, -1):
			pr_rural = self.policy[iz][0][0][it].get("pr_rural")
			if pr_rural is None:
				continue
			ax.plot(self.policy[iz][0][0][it]["x"], pr_rural, lw=1)
		ax.set_xlim(0, par.mmax)
		ax.set_ylim(0, 1)
		ax.set_xlabel("Cash-on-hand")
		ax.set_ylabel("P(rural)")
		ax.set_title("Rural choice probability by cash-on-hand")
		ax.grid(True)
		plt.show()



	def plot_value_function(self, it=None, iz=0):
		"""Plot value function as a function of cash-on-hand at a specific time period.
		
		Overlays by previous housing type (where you came from).
		Left panel: agents from rural; right panel: agents from urban.
		Lines show value of choosing rural vs urban in current period.
		Also overlays the expected value function (logsum) as a dashed line.
		"""

		par = self.par

		if it is None:
			it = par.Tbar // 2  # default to middle of life

		fig, ax = plt.subplots(1, 2, figsize=(12, 5))
		fig.suptitle(f"Value function at period {it} (iz={iz})")

		prev_housing_labels = ["From Rural", "From Urban"]
		colors = {0: 'blue', 1: 'orange'}
		choice_labels = {0: "→ Rural", 1: "→ Urban"}

		# Plot by previous housing type (idc_prev)
		for idc_prev in range(2):
			# Plot choice-specific value functions
			for idc in range(2):
				vf = self.value[iz][idc_prev][idc][it]
				if vf is None or len(vf["x"]) < 2:
					continue

				label = choice_labels[idc]
				ax[idc_prev].plot(vf["x"], vf["y"], lw=2, color=colors[idc], label=label)

			# Compute and overlay expected value function (logsum of choices)
			vf0 = self.value[iz][idc_prev][0][it]
			vf1 = self.value[iz][idc_prev][1][it]
			
			if vf0 is not None and vf1 is not None and len(vf0["x"]) >= 2 and len(vf1["x"]) >= 2:
				# Create common wealth grid
				m_grid = np.linspace(0, par.mmax, 300)
				
				# Interpolate both value functions
				v0_interp = np.interp(m_grid, vf0["x"], vf0["y"])
				v1_interp = np.interp(m_grid, vf1["x"], vf1["y"])
				
				# Compute logsum (expected value)
				vl1 = np.vstack([v0_interp, v1_interp])
				v_expected = self.logsum(vl1)
				
				ax[idc_prev].plot(m_grid, v_expected, lw=2.5, color='green', 
								  label='Expected V', linestyle='--')

			ax[idc_prev].set_xlabel("Cash-on-hand")
			ax[idc_prev].set_ylabel("Value")
			ax[idc_prev].set_title(prev_housing_labels[idc_prev])
			ax[idc_prev].grid(True)
			ax[idc_prev].set_xlim(0, 15)
			ax[idc_prev].legend()

		plt.tight_layout()
		plt.show()




if __name__ == "__main__":
	model = HousingModel()
	model.solve_dcegm()
	model.plot_policy()
