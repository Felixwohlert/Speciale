


##############
# 1. imports #
##############

import time
import numpy as np

# consav package
from consav import ModelClass, jit # baseline model class and jit
from consav import linear_interp # for linear interpolation
from consav import golden_section_search # for optimization in 1D
from consav.grids import nonlinspace # grids
from consav.quadrature import create_PT_shocks # income shocks

# EconModel and GEModelTools
from EconModel import EconModelClass
from GEModelTools import GEModelClass


# local modules


# local modules for GE
import steady_state
import household_problem
import blocks
import plots


class HANCHousingModelClass(EconModelClass,GEModelClass):    

    def settings(self):
        """ fundamental settings """

        # a. namespaces (typically not changed)     
        self.namespaces = ['par','ini','sim','ss','path','sol']
        
        # b. household
        self.grids_hh = ['a'] # grids
        self.pols_hh = ['a', 'c', 'h_u', 'h_r'] # policy functions
        self.inputs_hh = ['r','w', 'q_u', 'q_r'] # direct inputs
        self.inputs_hh_z = [] # transition matrix inputs
        self.outputs_hh = ['a', 'c', 'h_u', 'h_r'] # outputs
        self.intertemps_hh = ['vbeg_a'] # intertemporal variables

        # c. GE
        self.shocks = ['Gamma'] # exogenous shocks
        self.unknowns = ['K_tilde','L_tilde', 'K_u', 'K_r', 'L_u', 'L_r', 'H_u', 'H_r'] # endogenous unknowns
        self.targets = ['clearing_A','clearing_L', 'clearing_K', 'clearing_Y', 'clearing_H_u', 'clearing_H_r'] # targets = 0

        # d. DAG ordering here 
        self.blocks = [ # list of strings to block-functions
            'blocks.production_firm',
            'blocks.mutual_fund',
            'hh', # household block
            'blocks.market_clearing']
    
        # e. functions
        self.solve_hh_backwards = household_problem.solve_hh_backwards
        self.plot_policy = plots.plot_policy
        self.plot_value_function = plots.plot_value_function

    def setup(self):
        """ set baseline parameters """

        par = self.par
        
        # Grid parameters
        par.T = 100  # number of periods
        par.Na = 500  # number of asset grid points
        par.ngridm = par.Na
        par.mmax = 200.0
        par.expn = 5
        par.a_max = 1000.0
        
        # Fixed types
        par.Nfix = 1  # number of fixed types (could expand for heterogeneity)
        
        # Productivity types
        par.Nz = 2
        par.z_grid = np.array([0.1, 0.2])  # productivity levels
        par.z_trans = np.ones((par.Nfix, par.Nz, par.Nz)) / par.Nz  # uniform transition
        par.z_ergodic = np.ones((par.Nfix, par.Nz)) / par.Nz  # uniform ergodic distribution
        par.z_trans_cumsum = np.cumsum(par.z_trans, axis=2)
        par.Nz_total = par.Nfix * par.Nz
    



        # 0. Production and technology
        par.alpha = 1.0/3.0  # capital share in production
        par.delta = 0.025  # depreciation rate      
        par.Gamma = 1.0  # total factor productivity
        
        # 1. partial equilibrium objects (initial guesses)
        par.r = 0.05
        par.q_r = 1.0  # price of rural housing
        par.q_u = 5.0  # price of urban housing relative to rural

        # 2. preferences
        par.beta = 0.95
        par.rho = 2.00
        par.gamma = 2.0
        par.kappa = 0.1  # additive preference shifter for urban housing in marginal utility

        # 3. housing parameters
        par.h_r = 10.0  # rural housing service level
        par.h_u = 11.0  # urban housing service level
        par.zeta = 0.1  # transaction cost as fraction of house value when switching housing types
        
        # 4. income parameters
        par.rho_z = 0.93 # AR(1) parameter
        par.sigma_psi = 0.5 # std. of persistent shock
        par.inc0 = 0.75
        par.inc1 = 0.04
        par.inc2 = 0.0002
        par.cfloor = 0.001

        # 5. smoothing parameter for choice probabilities
        par.sigma = 0.02
        
        # 6. simulation
        par.simT = par.T  # number of periods to simulate
        par.simN = 1000  # number of households to simulate



    def allocate(self):
        """ allocate model """

        par = self.par

        # a. grids - create first
        self.create_grids()
        
        # b. solution - GE framework allocation
        self.allocate_GE() # should always be called here
        
        # c. Re-ensure grids are correct (allocate_GE might reset them)
        if not hasattr(par, 'a_grid') or par.a_grid is None or len(par.a_grid) < 2 or not np.any(par.a_grid > 0):
            # Grid was overwritten, recreate it
            from consav.grids import equilogspace
            par.a_grid = equilogspace(0.0, par.a_max, par.Na)
            par.m_grid = par.a_grid.copy()

    def create_grids(self):
        """ create grids for model """

        par = self.par

        # Asset grid - use equilogspace for better numerical stability
        from consav.grids import equilogspace
        par.a_grid = equilogspace(0.0, par.a_max, par.Na)

        # Validate grid
        if len(par.a_grid) < 2:
            raise ValueError(f"Asset grid too short: {len(par.a_grid)} points")

        grid_diff = np.diff(par.a_grid)
        if np.any(grid_diff <= 0):
            raise ValueError("Asset grid created by equilogspace is not strictly increasing")

        # Cash-on-hand grid (same as asset grid for now)
        par.m_grid = par.a_grid.copy()

        # Housing grids (discrete, but create for compatibility)
        par.h_u_grid = np.array([0.0, par.h_u])
        par.h_r_grid = np.array([0.0, par.h_r])
    

    prepare_hh_ss = steady_state.prepare_hh_ss
    find_ss_beta = steady_state.find_ss_beta
    find_ss_direct = steady_state.find_ss_direct





