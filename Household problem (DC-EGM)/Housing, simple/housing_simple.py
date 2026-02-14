"""housing_simple.py

Simple DC-EGM solver with discrete housing choice (rural vs urban).
Adapted from model_retirement.m (Iskhakov et al., 2017).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm
import matplotlib.pyplot as plt


class HousingModel:
	"""Consumption-savings model with discrete housing choice (DC-EGM)."""

	def __init__(self, **kwargs):
		# Defaults
		self.label = "Consumption model with housing choice"
		self.Tbar = 25
		self.ngridm = 500
		self.mmax = 50.0
		self.expn = 5
		self.nsims = 10
		self.init = (10.0, 30.0)
		self.r = 0.05
		self.df = 0.95
		self.rho = 1.95
		self.gamma = 2.0
		self.h_r = 10.0  # rural housing service level
		self.h_u = 10.5  # urban housing service level
		self.q_r = 1.0  # price of rural housing
		self.q_u = 5.0  # price of urban housing relative to rural
		self.zeta = 0.  # transaction cost as fraction of house value when switching housing types
		self.kappa = 0.1  # additive preference shifter for urban housing in marginal utility
		self.inc0 = 0.75
		self.inc1 = 0.04
		self.inc2 = 0.0002
		self.cfloor = 0.001
		self.sigma = 0.02

		for key, val in kwargs.items():
			setattr(self, key, val)

		# policy[idc_prev][idc][t] and value[idc_prev][idc][t]
		self.policy = [[[None for _ in range(self.Tbar)] for _ in range(2)] for _ in range(2)]
		self.value = [[[None for _ in range(self.Tbar)] for _ in range(2)] for _ in range(2)]
		self.sims = {}








	# --- preferences ---
	def util(self, consumption, housing_type):

		# a. utility from consumption
		housing = self.h_u if housing_type == 1 else self.h_r
		if self.rho == 1:
			u_c = np.log(consumption)
		else:
			u_c = (np.power(consumption, 1 - self.rho) - 1) / (1 - self.rho)

		# b. utility from housing
		if self.gamma == 1:
			u_h = np.log(housing)
		else:
			u_h = (np.power(housing, 1 - self.gamma) - 1) / (1 - self.gamma)
		u = u_c + u_h
	
		if housing_type == 1:
			u = u + self.kappa

		return u

	def mutil(self, consumption, housing_type):

		# a. marginal utility of consumption
		if self.rho == 1:
			mu = 1.0 / consumption
		else:
			mu = np.power(consumption, -self.rho)
		
		# b. additive preference shifter for urban housing (housing_type=1 is urban)
		if housing_type == 1:
			mu = mu + self.kappa
		
		return mu

	def imutil(self, mu):

		# a. inverse marginal utility of consumption
		if self.rho == 1:
			return 1.0 / mu
		return np.power(mu, -1.0 / self.rho)
	







	# --- income and budget ---
	def income(self, it, shock):

		# a. income - it is 1-based (t=1 is age 20)
		age = it + 19
		return np.exp(self.inc0 + self.inc1 * age - self.inc2 * age * age + shock)
	
	def adjustment_cost(self, housing_type_prev, housing_type_new):

		"""Cost of moving from one housing type to another."""
		if housing_type_prev == housing_type_new:
			return 0.0  # No cost if staying in same type
		else:
			# Cost of switching housing types
			return self.zeta * (self.h_u * self.q_u + self.h_r * self.q_r)

	def budget(self, it, savings, shocks, housing_type_prev=None, housing_type_new=None):

		# a. returns labor + capital income. it is 0-based, income uses it+1
		shocks = np.asarray(shocks)
		savings = np.asarray(savings)
		nshocks = shocks.size
		base = (1.0 + self.r) * savings[None, :]
		base = np.ones((nshocks, 1)) * base
		inc = self.income(it + 1, shocks)[:, None]

		# b. subtract adjustment cost if moving between housing types
		if housing_type_prev is not None and housing_type_new is not None:
			adj_cost = self.adjustment_cost(housing_type_prev, housing_type_new)
			return base + inc - adj_cost
		else:
			return base + inc






	# --- choice probabilities ---
	def logsum(self, x):
		# a. checks if sigma is large enough
		if self.sigma <= np.finfo(float).eps:
			return np.max(x, axis=0)
		
		# b. computes log-sum-exp
		mx = np.max(x, axis=0)
		return mx + self.sigma * np.log(np.sum(np.exp((x - mx) / self.sigma), axis=0))

	def chpr(self, x):
		if self.sigma <= np.finfo(float).eps:
			return (np.argmax(x, axis=0) == 0).astype(float)
		mx = np.max(x, axis=0)

		# a. probability of first row, x shape (2, ...)
		ex = np.exp((x - mx) / self.sigma)
		return ex[0] / np.sum(ex, axis=0)
	










	# --- value function with analytical constrained region ---
	def value_function(self, idc_prev, idc, it, x):
		# idc_prev: housing type in period t (0-based)
		# idc: housing type in period t+1 (0-based)
		# it is 0-based
		vf = self.value[idc_prev][idc][it]
		if vf is None or len(vf["x"]) < 2:
			raise ValueError(f"Value function not available for idc_prev={idc_prev}, idc={idc}, t={it}")
		x = np.asarray(x)
		res = np.empty_like(x, dtype=float)
		xgrid = vf["x"]
		ygrid = vf["y"]
		mask = (x < xgrid[1]) | (it == self.Tbar - 1)
		# housing_type for util: convert 0-based to 1-based
		res[mask] = self.util(x[mask], idc + 1) + self.df * ygrid[0]
		res[~mask] = np.interp(x[~mask], xgrid, ygrid)
		return res













	# --- solver (DC-EGM) ---
	def solve_dcegm(self):
		if self.sigma < np.finfo(float).eps and self.sigma > np.finfo(float).eps:
			raise ValueError(
				"Income shocks without taste shocks not supported (discontinuous EV)."
			)

		quadp = np.linspace(0.5 / self.expn, 1.0 - 0.5 / self.expn, self.expn)
		quadw = np.ones(self.expn) / self.expn
		quadstnorm = norm.ppf(quadp)
		savingsgrid = np.linspace(0.0, self.mmax, self.ngridm)


		# loop backwards over from period T - 1 to 0
		for it in range(self.Tbar - 1, -1, -1):
			print(f"Solving period {it}...")
			if it == self.Tbar - 1:
				for idc_prev in range(2):
					for idc in range(2):
						self.policy[idc_prev][idc][it] = {
							"x": np.array([0.0, self.mmax]),
							"y": np.array([0.0, self.mmax]),
							"pr_rural": np.array([np.nan, np.nan]),
						}
						self.value[idc_prev][idc][it] = {"x": np.array([0.0, self.mmax]), "y": np.array([0.0, np.nan])}
				print(f"  Terminal period {it} initialized")
				continue

			for idc_prev in range(2):  # previous housing type (0=rural, 1=urban)
				for idc in range(2):    # next housing type (0=rural, 1=urban)
					print(f"  Computing policy[{idc_prev}][{idc}][{it}]")

					# a. compute cash-on-hand grid for next period
					w1 = self.budget(it, savingsgrid, quadstnorm * self.sigma, idc_prev, idc)
					w1 = np.maximum(self.cfloor, w1)

					# b. Value functions for next period, conditional on current housing type idc
					vl1 = np.zeros((2, w1.size))
					for idc_next in range(2):
						vl1[idc_next, :] = self.value_function(idc, idc_next, it + 1, w1.ravel())

					# c. Choice probabilities over next period housing types
					pr_0 = self.chpr(vl1)  # probability of choosing type 0
					pr_1 = 1.0 - pr_0       # probability of choosing type 1

					# d. Interpolate consumption policies for next period
					c1 = np.zeros((2, w1.size))
					for idc_next in range(2):
						c1[idc_next, :] = np.interp(
							w1.ravel(), self.policy[idc][idc_next][it + 1]["x"], self.policy[idc][idc_next][it + 1]["y"]
						)

					# e. Expected marginal utility
					mu1 = pr_0 * self.mutil(c1[0, :], 0) + pr_1 * self.mutil(c1[1, :], 1)
					mu1 = mu1.reshape(w1.shape)  # reshape back to (expn, ngridm)
					pr_0_m = np.dot(quadw, pr_0.reshape(w1.shape))     # probability of choosing the rural area in next period
					rhs = np.dot(quadw, mu1 * (1.0 + self.r))
					cons0 = self.imutil(self.df * rhs)
					xgrid = savingsgrid + cons0
					ygrid = cons0
					self.policy[idc_prev][idc][it] = {
						"x": np.concatenate(([0.0], xgrid)),
						"y": np.concatenate(([0.0], ygrid)),
						"pr_rural": np.concatenate(([np.nan], pr_0_m)),
					}

					# f. Expected value function
					ev_vec = self.logsum(vl1)
					ev_vec = ev_vec.reshape(w1.shape)  # reshape back to (expn, ngridm)
					ev = np.dot(quadw, ev_vec)
					vgrid = self.util(cons0, idc + 1) + self.df * ev
					self.value[idc_prev][idc][it] = {
						"x": np.concatenate(([0.0], xgrid)),
						"y": np.concatenate(([ev[0]], vgrid)),
					}
					print(f"    Computed value[{idc_prev}][{idc}][{it}]")










	# --- plotting ---
	def plot_policy(self):
		fig, ax = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
		for it in range(self.Tbar - 1, -1, -1):
			# plot stayers: rural->rural and urban->urban
			ax[0].plot(self.policy[0][0][it]["x"], self.policy[0][0][it]["y"], lw=1)
			ax[1].plot(self.policy[1][1][it]["x"], self.policy[1][1][it]["y"], lw=1)

		for a in ax:
			a.set_xlim(0, self.mmax)
			a.set_xlabel("Wealth")
			a.grid(True)
		ax[0].set_title(f"Rural housing (h={self.h_r})")
		ax[1].set_title(f"Urban housing (h={self.h_u})")
		ax[0].set_ylabel("Optimal consumption")
		fig.suptitle(f"{self.label}: optimal consumption rules")
		plt.show()

		# plot rural choice probability as a function of cash-on-hand
		fig, ax = plt.subplots(1, 1, figsize=(7, 5))
		for it in range(self.Tbar - 1, -1, -1):
			pr_rural = self.policy[0][0][it].get("pr_rural")
			if pr_rural is None:
				continue
			ax.plot(self.policy[0][0][it]["x"], pr_rural, lw=1)
		ax.set_xlim(0, self.mmax)
		ax.set_ylim(0, 1)
		ax.set_xlabel("Cash-on-hand")
		ax.set_ylabel("P(rural)")
		ax.set_title("Rural choice probability by cash-on-hand")
		ax.grid(True)
		plt.show()


if __name__ == "__main__":
	model = HousingModel()
	model.solve_dcegm()
	model.plot_policy()
