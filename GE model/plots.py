import numpy as np
from scipy.stats import norm
import matplotlib.pyplot as plt
from types import SimpleNamespace

# --- plotting for GE framework with grid-based policies ---

def plot_policy(self, i_fix=0, i_z=0, i_housing=0):
	"""Plot consumption and asset policies as functions of asset grid.
	
	Parameters:
	- i_fix: fixed type index
	- i_z: productivity type index
	- i_housing: housing type index (0=rural, 1=urban)
	"""
	
	par = self.par
	sol = self.sol
	
	fig, axes = plt.subplots(2, 2, figsize=(10, 10))
	
	# Get grids
	a_grid = par.a_grid
	m_grid = par.m_grid if hasattr(par, 'm_grid') else a_grid
	
	# Plot 1: Consumption policy as function of cash-on-hand
	ax = axes[0, 0]
	c_policy = sol.c[i_fix, i_z, i_housing, :]
	# Remove outliers that may be at boundaries
	c_clean = np.where(np.isfinite(c_policy) & (c_policy > 0), c_policy, np.nan)
	ax.plot(m_grid, c_clean, 'b-', lw=2)
	ax.set_xlabel('Cash-on-hand (m)')
	ax.set_ylabel('Consumption (c)')
	ax.set_title(f'Consumption Policy (i_fix={i_fix}, i_z={i_z}, i_housing={i_housing})')
	ax.set_xlim(0, 200)      # Adjust x range
	ax.set_ylim(0, 200)      # Adjust y range
	ax.grid(True)
	
	# Plot 2: Asset policy (savings) - keep assets on x-axis
	ax = axes[0, 1]
	a_policy = sol.a[i_fix, i_z, i_housing, :]
	# Remove outliers
	a_clean = np.where(np.isfinite(a_policy) & (a_policy >= 0), a_policy, np.nan)
	ax.plot(a_grid, a_clean, 'r-', lw=2)
	ax.plot(a_grid, a_grid, 'k--', alpha=0.5, label='45° line')
	ax.set_xlabel('Current Assets (a)')
	ax.set_ylabel('Next Period Assets (a\')')
	ax.set_title(f'Asset Policy (i_fix={i_fix}, i_z={i_z}, i_housing={i_housing})')
	# ax.set_xlim(0, 50)      # Adjust x range
	# ax.set_ylim(0, 50)      # Adjust y range
	ax.legend()
	ax.grid(True)
	
	# Plot 3: Urban housing choice as function of cash-on-hand
	ax = axes[1, 0]
	h_u_policy = sol.pr_urban[i_fix, i_z, i_housing, :]
	ax.plot(m_grid, h_u_policy, 'orange', lw=2)
	ax.set_xlabel('Cash-on-hand (m)')
	ax.set_ylabel('P(urban | m)')
	ax.set_title(f'Urban Housing Policy (i_fix={i_fix}, i_z={i_z}, i_housing={i_housing})')
	# ax.set_xlim(0, 50)      # Adjust x range
	# ax.set_ylim(0, 12)      # Adjust y range
	ax.grid(True)
	
	# Plot 4: Rural housing choice as function of cash-on-hand
	ax = axes[1, 1]
	h_r_policy = sol.pr_rural[i_fix, i_z, i_housing, :]
	ax.plot(m_grid, h_r_policy, 'green', lw=2)
	ax.set_xlabel('Cash-on-hand (m)')
	ax.set_ylabel('P(rural | m)')
	ax.set_title(f'Rural Housing Policy (i_fix={i_fix}, i_z={i_z}, i_housing={i_housing})')
	# ax.set_xlim(0, 50)      # Adjust x range
	# ax.set_ylim(0, 12)      # Adjust y range
	ax.grid(True)
	
	plt.tight_layout()
	plt.show()



def plot_value_function(self, i_fix=0, i_z=0, i_housing=0):
	"""Plot value functions: choice-specific and expected.
	
	Shows v_choice_rural, v_choice_urban, and v_expected (logsum).
	
	Parameters:
	- i_fix: fixed type index
	- i_z: productivity type index
	- i_housing: housing type index (0=rural, 1=urban)
	"""
	
	par = self.par
	a_grid = par.a_grid
	m_grid = par.m_grid if hasattr(par, 'm_grid') else a_grid
	
	# Check availability
	has_expected = hasattr(self.ss, 'vbeg_a')
	has_rural = hasattr(self.ss, 'v_choice_rural')
	has_urban = hasattr(self.ss, 'v_choice_urban')
	
	if not (has_expected or has_rural or has_urban):
		print("No value functions available in model.ss")
		return
	
	fig, ax = plt.subplots(figsize=(12, 7))
	
	# Plot choice-specific value functions
	if has_rural:
		v_rural = self.ss.v_choice_rural[i_fix, i_z, i_housing, :]
		ax.plot(m_grid, v_rural, 'g-', lw=2.5, label='v_choice_rural (if choose rural)')
	
	if has_urban:
		v_urban = self.ss.v_choice_urban[i_fix, i_z, i_housing, :]
		ax.plot(m_grid, v_urban, 'orange', lw=2.5, label='v_choice_urban (if choose urban)')
	
	# Plot expected value function
	if has_expected:
		v_expected = self.ss.vbeg_a[i_fix, i_z, i_housing, :]
		ax.plot(m_grid, v_expected, 'b-', lw=2.5, label='v_expected (logsum over choices)')
	
	ax.set_xlabel('Cash-on-hand (m)', fontsize=12)
	ax.set_ylabel('Value', fontsize=12)
	ax.set_title(f'Value Functions by Housing Choice (i_fix={i_fix}, i_z={i_z}, i_housing={i_housing})', fontsize=13)
	ax.legend(fontsize=11, loc='best')
	ax.grid(True, alpha=0.3)
	plt.tight_layout()
	plt.show()


def plot_value_function_tplus1(self, t, i_fix=0, i_z=0, idc_prev=0):
	"""Plot t+1 value functions by choice and the period-t inclusive value.

	Plots V_{t+1}(m | idc_prev, idc=0/1) and
	E_t[V_{t+1}] using the logsum (inclusive value).

	Parameters:
	- t: current period (0-based). Plots value functions at t+1
	- i_fix: fixed type index (unused in DC-EGM core)
	- i_z: productivity type index
	- idc_prev: housing state at start of period t (0=rural, 1=urban)
	"""

	par = self.par
	ss = self.ss

	if not hasattr(ss, 'hh_model') or not hasattr(ss, 'hh_value'):
		print("Full household solution not available. Run solve_hh_backwards() first.")
		return

	hh_model = ss.hh_model
	value = ss.hh_value

	T = par.T if hasattr(par, 'T') else par.Tbar
	if t < 0 or t >= T - 1:
		print(f"t must be in [0, {T-2}] to plot t+1 value functions")
		return

	# Use a common cash-on-hand grid (match housing_simple plotting)
	m_grid = np.linspace(0, par.mmax, 300)

	# Pull t+1 choice-specific value functions and interpolate to common grid
	vf_rural = value[i_z][idc_prev][0][t + 1]
	vf_urban = value[i_z][idc_prev][1][t + 1]
	if vf_rural is None or vf_urban is None:
		print("Value functions not available for requested t+1 and state")
		return

	v_rural = np.interp(m_grid, vf_rural["x"], vf_rural["y"])
	v_urban = np.interp(m_grid, vf_urban["x"], vf_urban["y"])

	# Inclusive value (logsum) for period t over t+1 choices
	v_stack = np.vstack([v_rural, v_urban])
	v_inclusive = hh_model._logsum(v_stack)

	fig, ax = plt.subplots(figsize=(12, 7))
	ax.plot(m_grid, v_rural, color='green', lw=2.5, ls='--', alpha=0.9,
			marker='o', markevery=max(1, len(m_grid)//25), ms=3,
			label='V_{t+1} if choose rural', zorder=2)
	ax.plot(m_grid, v_urban, color='orange', lw=2.5, ls='-', alpha=0.9,
			marker='s', markevery=max(1, len(m_grid)//25), ms=3,
			label='V_{t+1} if choose urban', zorder=3)
	ax.plot(m_grid, v_inclusive, color='blue', lw=2.5, ls='-', alpha=0.9,
			label='Inclusive value (logsum)', zorder=1)

	ax.set_xlabel('Cash-on-hand (m)', fontsize=12)
	ax.set_ylabel('Value', fontsize=12)
	ax.set_title(f'Value Functions at t+1 (t={t}, i_z={i_z}, idc_prev={idc_prev})', fontsize=13)
	ax.set_xlim(0, 30)
	ax.set_ylim(0, 10)
	ax.legend(fontsize=11, loc='best')
	ax.grid(True, alpha=0.3)
	plt.tight_layout()
	plt.show()