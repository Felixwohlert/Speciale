import numpy as np
import os
from scipy.stats import norm
import matplotlib.pyplot as plt
from types import SimpleNamespace

# --- plotting for GE framework with grid-based policies ---

def plot_policy(self, i_fix=0, i_z=0, i_housing=0):
	"""Plot consumption and asset policies as functions of asset grid.
	
	Parameters:
	- i_fix: fixed type index
	- i_z: productivity type index (all Nz types have identical policies; can be any valid index)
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
	ax.set_title(f'Consumption Policy (i_housing={i_housing})')
	ax.set_xlim(0, 200)      # Adjust x range
	ax.set_ylim(0, 200)      # Adjust y range
	ax.grid(True)
	
	# Plot 2: Asset policy (savings) - assets as function of cash-on-hand
	ax = axes[0, 1]
	a_policy = sol.a[i_fix, i_z, i_housing, :]
	# Remove outliers
	a_clean = np.where(np.isfinite(a_policy) & (a_policy >= 0), a_policy, np.nan)
	ax.plot(m_grid, a_clean, 'r-', lw=2)
	ax.plot(m_grid, m_grid, 'k--', alpha=0.5, label='45° line')
	ax.set_xlabel('Cash-on-hand (m)')
	ax.set_ylabel('Next Period Assets (a\')')
	ax.set_title(f'Asset Policy (i_housing={i_housing})')
	ax.set_xlim(0, 200)      # Adjust x range
	ax.set_ylim(0, 200)      # Adjust y range
	ax.legend()
	ax.grid(True)
	
	# Plot 3: Urban housing choice as function of cash-on-hand
	ax = axes[1, 0]
	h_u_policy = sol.pr_urban[i_fix, i_z, i_housing, :]
	ax.plot(m_grid, h_u_policy, 'orange', lw=2)
	ax.set_xlabel('Cash-on-hand (m)')
	ax.set_ylabel('P(urban | m)')
	ax.set_title(f'Urban Housing Policy (i_housing={i_housing})')
	ax.set_xlim(0, 200)     # Adjust x range
	ax.set_ylim(0, 1.0)     # Adjust y range
	ax.grid(True)
	
	# Plot 4: Rural housing choice as function of cash-on-hand
	ax = axes[1, 1]
	h_r_policy = sol.pr_rural[i_fix, i_z, i_housing, :]
	ax.plot(m_grid, h_r_policy, 'green', lw=2)
	ax.set_xlabel('Cash-on-hand (m)')
	ax.set_ylabel('P(rural | m)')
	ax.set_title(f'Rural Housing Policy (i_housing={i_housing})')
	ax.set_xlim(0, 200)       # Adjust x range
	ax.set_ylim(0, 1.0)      # Adjust y range
	ax.grid(True)
	
	plt.tight_layout()
	plt.show()





def plot_value_function(self, t, i_fix=0, i_z=0, idc_prev=0):
	"""Plot t+1 value functions by housing state and the inclusive value.

	Plots V_{t+1}(m | housing=rural/urban) and the inclusive value (logsum).

	Parameters:
	- t: current period (0-based). Plots value functions at t+1
	- i_fix: fixed type index (unused in DC-EGM core)
	- i_z: productivity type index (unused; all Nz types have identical value functions)
	- idc_prev: (unused, kept for compatibility)
	"""

	par = self.par

	# Get endogenous grid solutions (stored after solve_hh_backwards)
	if not hasattr(self, 'hh_value'):
		print("Full household solution not available. Run solve_hh_backwards() first.")
		return

	value = self.hh_value

	T = par.T if hasattr(par, 'T') else par.Tbar
	if t < 0 or t >= T - 1:
		print(f"t must be in [0, {T-2}] to plot t+1 value functions")
		return

	# Use a common cash-on-hand grid
	m_grid = np.linspace(0, par.mmax, 300)

	# Pull t+1 choice-specific value functions and interpolate to common grid
	# value[idc][it] where idc is the housing state (0=rural, 1=urban)
	vf_rural = value[0][t + 1]  # Rural housing state at t+1
	vf_urban = value[1][t + 1]  # Urban housing state at t+1
	if vf_rural is None or vf_urban is None:
		print("Value functions not available for requested t+1 and state")
		return

	v_rural = np.interp(m_grid, vf_rural["m"], vf_rural["v"])
	v_urban = np.interp(m_grid, vf_urban["m"], vf_urban["v"])

	# Inclusive value (logsum) for period t over t+1 choices
	v_stack = np.vstack([v_rural, v_urban])
	
	# Need to use HousingModel to access _logsum method
	from household_problem import HousingModel
	hh = HousingModel(self)
	v_inclusive = hh._logsum(v_stack)

	fig, ax = plt.subplots(figsize=(12, 7))
	ax.plot(m_grid, v_rural, color='green', lw=2.5, ls='--', alpha=0.9,
			marker='o', markevery=max(1, len(m_grid)//25), ms=3,
			label='V(m | rural housing)', zorder=2)
	ax.plot(m_grid, v_urban, color='orange', lw=2.5, ls='-', alpha=0.9,
			marker='s', markevery=max(1, len(m_grid)//25), ms=3,
			label='V(m | urban housing)', zorder=3)
	ax.plot(m_grid, v_inclusive, color='blue', lw=2.5, ls='-', alpha=0.9,
			label='Inclusive value (logsum)', zorder=1)

	ax.set_xlabel('Cash-on-hand (m)', fontsize=12)
	ax.set_ylabel('Value', fontsize=12)
	ax.set_ylim(0, 60) 
	ax.set_title(f'Value Functions at t={t+1}', fontsize=13)
	ax.legend(fontsize=11, loc='best')
	ax.grid(True, alpha=0.3)
	plt.tight_layout()
	plt.show()



def _arr(x):
    return np.asarray(x, dtype=float)

def plot_transition(results, shock_t=0, outdir="figures"):
    """
    Plot transition paths after a TFP shock.

    Expected keys in `results`:
      - 't' or inferred 0..T-1
      - 'A_hh' : household savings
      - 'K'    : capital
      - 'w'    : wage
      - 'r'    : interest/rate
      - 'Y'    : output
      - 'H_regions'  : dict[str, array] housing stock by region
      - 'PH_regions' : dict[str, array] housing price by region
    """
    os.makedirs(outdir, exist_ok=True)

    # Core series
    A_hh = _arr(results["A_hh"])
    K    = _arr(results["K"])
    w    = _arr(results["w"])
    r    = _arr(results["r"])
    Y    = _arr(results["Y"])

    T = len(A_hh)
    t = _arr(results.get("t", np.arange(T)))

    # ---------- Figure 1: Key aggregate variables ----------
    fig, axs = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)

    series_info = [
        (A_hh, r"$A_{hh}$ (Savings)"),
        (K,    r"$K$ (Capital)"),
        (w,    r"$w$ (Wage)"),
        (r,    r"$r$ (Rate)"),
        (Y,    r"$Y$ (Output)"),
    ]

    for i, (s, title) in enumerate(series_info):
        ax = axs.flat[i]
        ax.plot(t, s, lw=2)
        ax.axvline(shock_t, ls="--", lw=1)
        ax.set_title(title)
        ax.set_xlabel("Time")
        ax.grid(alpha=0.25)

    # Optional 6th panel: aggregate housing if available
    ax6 = axs.flat[5]
    if "H_regions" in results and isinstance(results["H_regions"], dict) and len(results["H_regions"]) > 0:
        H_sum = np.zeros(T)
        for _, h in results["H_regions"].items():
            H_sum += _arr(h)
        ax6.plot(t, H_sum, lw=2)
        ax6.set_title("Aggregate Housing")
    else:
        ax6.axis("off")

    if ax6.has_data():
        ax6.axvline(shock_t, ls="--", lw=1)
        ax6.set_xlabel("Time")
        ax6.grid(alpha=0.25)

    fig.suptitle("Transition after TFP shock: aggregate variables", y=1.02)
    fig.savefig(os.path.join(outdir, "tfp_transition_aggregates.png"), dpi=200)
    plt.close(fig)

    # ---------- Figure 2: Housing stock by region ----------
    H_regions = results.get("H_regions", {})
    if isinstance(H_regions, dict) and len(H_regions) > 0:
        fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
        for region, h in H_regions.items():
            ax.plot(t, _arr(h), lw=2, label=str(region))
        ax.axvline(shock_t, ls="--", lw=1)
        ax.set_title("Housing stock transition by region")
        ax.set_xlabel("Time")
        ax.set_ylabel("Housing")
        ax.grid(alpha=0.25)
        ax.legend(ncol=2, frameon=False)
        plt.close(fig)

    # ---------- Figure 3: Housing prices by region ----------
    PH_regions = results.get("PH_regions", {})
    if isinstance(PH_regions, dict) and len(PH_regions) > 0:
        fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
        for region, p in PH_regions.items():
            ax.plot(t, _arr(p), lw=2, label=str(region))
        ax.axvline(shock_t, ls="--", lw=1)
        ax.set_title("Housing price transition by region")
        ax.set_xlabel("Time")
        ax.set_ylabel("Price")
        ax.grid(alpha=0.25)
        ax.legend(ncol=2, frameon=False)
        plt.close(fig)