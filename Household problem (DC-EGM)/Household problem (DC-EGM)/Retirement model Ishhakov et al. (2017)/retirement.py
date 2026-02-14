"""retirement.py

Python implementation of model_retirement.m (Iskhakov et al., 2017).
Simple DC-EGM solver with discrete work/retire choice and taste shocks.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm
import matplotlib.pyplot as plt


class RetirementModel:
	"""Consumption-savings model with retirement choice (DC-EGM)."""

	def __init__(self, **kwargs):
		# Defaults (from MATLAB)
		self.label = "Consumption model with retirement"
		self.Tbar = 25
		self.ngridm = 500
		self.mmax = 50.0
		self.expn = 5
		self.nsims = 10
		self.init = (10.0, 30.0)
		self.r = 0.05
		self.df = 0.95
		self.sigma = 0.25
		self.duw = 0.35
		self.theta = 1.95
		self.inc0 = 0.75
		self.inc1 = 0.04
		self.inc2 = 0.0002
		self.cfloor = 0.001
		self.lambda_ = 0.02

		for key, val in kwargs.items():
			setattr(self, key, val)

		self.policy = [[None for _ in range(self.Tbar)] for _ in range(2)]
		self.value = [[None for _ in range(self.Tbar)] for _ in range(2)]
		self.sims = {}

	# --- preferences ---
	def util(self, consumption, working):
		if self.theta == 1:
			u = np.log(consumption)
		else:
			u = (np.power(consumption, 1 - self.theta) - 1) / (1 - self.theta) 
		return u - self.duw * (working == 1)

	def mutil(self, consumption):
		if self.theta == 1:
			return 1.0 / consumption
		return np.power(consumption, -self.theta)

	def imutil(self, mu):
		if self.theta == 1:
			return 1.0 / mu
		return np.power(mu, -1.0 / self.theta)

	# --- income and budget ---
	def income(self, it, shock):
		# it is 1-based (t=1 is age 20)
		age = it + 19
		return np.exp(self.inc0 + self.inc1 * age - self.inc2 * age * age + shock)

	def budget(self, it, savings, shocks, working):
		# it is 0-based, income uses it+1
		shocks = np.asarray(shocks)
		savings = np.asarray(savings)
		nshocks = shocks.size
		base = (1.0 + self.r) * savings[None, :]
		base = np.ones((nshocks, 1)) * base
		if working == 1:
			inc = self.income(it + 1, shocks)[:, None]
		else:
			inc = np.zeros((nshocks, 1))
		return base + inc

	# --- choice probabilities ---
	def logsum(self, x):
		# x shape (2, ...)
		if self.lambda_ <= np.finfo(float).eps:
			return np.max(x, axis=0)
		mx = np.max(x, axis=0)
		return mx + self.lambda_ * np.log(np.sum(np.exp((x - mx) / self.lambda_), axis=0))

	def chpr(self, x):
		# probability of first row, x shape (2, ...)
		if self.lambda_ <= np.finfo(float).eps:
			return (np.argmax(x, axis=0) == 0).astype(float)
		mx = np.max(x, axis=0)
		ex = np.exp((x - mx) / self.lambda_)
		return ex[0] / np.sum(ex, axis=0)

	# --- value function with analytical constrained region ---
	def value_function(self, working, it, x):
		# working is 1 or 2, it is 0-based
		vf = self.value[working - 1][it]
		if vf is None or len(vf["x"]) < 2:
			raise ValueError(f"Value function not available for t={it}")
		x = np.asarray(x)
		res = np.empty_like(x, dtype=float)
		xgrid = vf["x"]
		ygrid = vf["y"]
		mask = (x < xgrid[1]) | (it == self.Tbar - 1)
		res[mask] = self.util(x[mask], working) + self.df * ygrid[0]
		res[~mask] = np.interp(x[~mask], xgrid, ygrid)
		return res







	# --- solver (DC-EGM) ---
	def solve_dcegm(self):
		if self.lambda_ < np.finfo(float).eps and self.sigma > np.finfo(float).eps:
			raise ValueError(
				"Income shocks without taste shocks not supported (discontinuous EV)."
			)

		quadp = np.linspace(0.5 / self.expn, 1.0 - 0.5 / self.expn, self.expn)
		quadw = np.ones(self.expn) / self.expn
		quadstnorm = norm.ppf(quadp)
		savingsgrid = np.linspace(0.0, self.mmax, self.ngridm)

		for it in range(self.Tbar - 1, -1, -1):
			if it == self.Tbar - 1:
				for idc in (1, 2):
					self.policy[idc - 1][it] = {"x": np.array([0.0, self.mmax]), "y": np.array([0.0, self.mmax])}
					self.value[idc - 1][it] = {"x": np.array([0.0, self.mmax]), "y": np.array([0.0, np.nan])}
				continue

			for idc in (1, 2):
				w1 = self.budget(it, savingsgrid, quadstnorm * self.sigma, idc)
				w1 = np.maximum(self.cfloor, w1)

				vl1_worker = self.value_function(1, it + 1, w1.ravel()).reshape(w1.shape)
				vl1_retire = self.value_function(2, it + 1, w1.ravel()).reshape(w1.shape)

				if idc == 1:
					pr1 = self.chpr(np.stack([vl1_worker, vl1_retire]))
				else:
					pr1 = np.zeros_like(w1)

				c1_worker = np.interp(
					w1.ravel(), self.policy[0][it + 1]["x"], self.policy[0][it + 1]["y"]
				).reshape(w1.shape)
				c1_retire = np.interp(
					w1.ravel(), self.policy[1][it + 1]["x"], self.policy[1][it + 1]["y"]
				).reshape(w1.shape)
				mu1 = pr1 * self.mutil(c1_worker) + (1.0 - pr1) * self.mutil(c1_retire)

				mw1 = (1.0 + self.r)
				rhs = np.dot(quadw, mu1 * mw1)
				cons0 = self.imutil(self.df * rhs)

				xgrid = savingsgrid + cons0
				ygrid = cons0
				self.policy[idc - 1][it] = {
					"x": np.concatenate(([0.0], xgrid)),
					"y": np.concatenate(([0.0], ygrid)),
				}

				if idc == 1:
					ev = np.dot(quadw, self.logsum(np.stack([vl1_worker, vl1_retire])))
				else:
					ev = np.dot(quadw, vl1_retire)

				vgrid = self.util(cons0, idc) + self.df * ev
				self.value[idc - 1][it] = {
					"x": np.concatenate(([0.0], xgrid)),
					"y": np.concatenate(([ev[0]], vgrid)),
				}








	# --- retiree-only solver ---
	def solve_retiree(self):
		quadp = np.linspace(0.5 / self.expn, 1.0 - 0.5 / self.expn, self.expn)
		quadw = np.ones(self.expn) / self.expn
		quadstnorm = norm.ppf(quadp)
		savingsgrid = np.linspace(0.0, self.mmax, self.ngridm)

		pol = [None for _ in range(self.Tbar)]
		val = [None for _ in range(self.Tbar)]

		def vfcalc(it, x):
			vf = val[it]
			x = np.asarray(x)
			res = np.empty_like(x, dtype=float)
			xgrid = vf["x"]
			ygrid = vf["y"]
			mask = (x < xgrid[1]) | (it == self.Tbar - 1)
			res[mask] = self.util(x[mask], 2) + self.df * ygrid[0]
			res[~mask] = np.interp(x[~mask], xgrid, ygrid)
			return res

		for it in range(self.Tbar - 1, -1, -1):
			if it == self.Tbar - 1:
				pol[it] = {"x": np.array([0.0, self.mmax]), "y": np.array([0.0, self.mmax])}
				val[it] = {"x": np.array([0.0, self.mmax]), "y": np.array([0.0, np.nan])}
			else:
				w1 = self.budget(it, savingsgrid, quadstnorm * self.sigma, 2)
				c1 = np.interp(w1.ravel(), pol[it + 1]["x"], pol[it + 1]["y"]).reshape(w1.shape)
				c1 = np.maximum(c1, self.cfloor)
				rhs = np.dot(quadw, self.mutil(c1) * (1.0 + self.r))
				cons0 = self.imutil(self.df * rhs)

				xgrid = savingsgrid + cons0
				pol[it] = {"x": np.concatenate(([0.0], xgrid)), "y": np.concatenate(([0.0], cons0))}

				ev = np.dot(quadw, vfcalc(it + 1, w1))
				vgrid = self.util(cons0, 2) + self.df * ev
				val[it] = {"x": np.concatenate(([0.0], xgrid)), "y": np.concatenate(([ev[0]], vgrid))}

		return {"policy": pol, "value": val}














	# --- simulation ---
	def sim(self, seed=7134):
		if self.policy[0][0] is None:
			raise ValueError("Solve the model first")

		rng = np.random.default_rng(seed)
		T = self.Tbar

		self.sims = {
			"wealth0": np.full((self.nsims, T), np.nan),
			"wealth1": np.full((self.nsims, T), np.nan),
			"consumption": np.full((self.nsims, T), np.nan),
			"shock": np.full((self.nsims, T), np.nan),
			"income": np.full((self.nsims, T), np.nan),
			"worker": np.full((self.nsims, T), np.nan),
			"prob_work": np.full((self.nsims, T), np.nan),
			"retirement_age": np.full(self.nsims, np.nan),
		}

		working = np.ones(self.nsims, dtype=bool)

		for it in range(T):
			if it == 0:
				self.sims["wealth0"][:, it] = self.init[0] + rng.random(self.nsims) * (
					self.init[1] - self.init[0]
				)
				self.sims["worker"][:, it] = 1
			else:
				self.sims["worker"][working, it] = 1
				self.sims["worker"][~working, it] = 2
				newly_retired = (self.sims["worker"][:, it - 1] == 1) & (
					self.sims["worker"][:, it] == 2
				)
				self.sims["retirement_age"][newly_retired] = it + 1

				self.sims["shock"][working, it] = rng.standard_normal(np.sum(working)) * self.sigma
				self.sims["wealth0"][:, it] = np.diag(
					self.budget(it - 1, self.sims["wealth1"][:, it - 1], np.zeros(self.nsims), 2)
				)
				self.sims["wealth0"][working, it] = np.diag(
					self.budget(
						it - 1,
						self.sims["wealth1"][working, it - 1],
						self.sims["shock"][working, it],
						1,
					)
				)
				self.sims["income"][working, it] = self.income(it + 1, self.sims["shock"][working, it])

			vl1_worker = self.value_function(1, it, self.sims["wealth0"][:, it])
			vl1_retire = self.value_function(2, it, self.sims["wealth0"][:, it])
			prob_work = self.chpr(np.vstack([vl1_worker, vl1_retire]))
			prob_work = prob_work * (self.sims["worker"][:, it] == 1)
			self.sims["prob_work"][:, it] = prob_work
			working = prob_work > rng.random(self.nsims)

			self.sims["consumption"][working, it] = np.interp(
				self.sims["wealth0"][working, it],
				self.policy[0][it]["x"],
				self.policy[0][it]["y"],
			)
			self.sims["consumption"][~working, it] = np.interp(
				self.sims["wealth0"][~working, it],
				self.policy[1][it]["x"],
				self.policy[1][it]["y"],
			)
			self.sims["wealth1"][:, it] = (
				self.sims["wealth0"][:, it] - self.sims["consumption"][:, it]
			)










	# --- plotting ---
	def plot_policy(self):
		fig, ax = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
		for it in range(self.Tbar - 1, -1, -1):
			ax[0].plot(self.policy[0][it]["x"], self.policy[0][it]["y"], lw=1)
			ax[1].plot(self.policy[1][it]["x"], self.policy[1][it]["y"], lw=1)

		for a in ax:
			a.set_xlim(0, self.mmax)
			a.set_xlabel("Wealth")
			a.grid(True)
		ax[0].set_title("Worker")
		ax[1].set_title("Retiree")
		ax[0].set_ylabel("Optimal consumption")
		fig.suptitle(f"{self.label}: optimal consumption rules")
		plt.show()


if __name__ == "__main__":
	model = RetirementModel()
	model.solve_dcegm()
	model.plot_policy()
