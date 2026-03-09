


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
import transition


class HANCHousingModelClass(EconModelClass,GEModelClass):    

    def settings(self):
        """ fundamental settings """

        # a. namespaces (typically not changed)     
        self.namespaces = ['par','ini','sim','ss','path','sol']
        
        # b. household
        self.grids_hh = ['a'] # grids
        self.pols_hh = ['a', 'c', 'pr_urban', 'pr_rural'] # policy functions (individual, state-contingent)
        self.inputs_hh = ['r','w', 'q_u', 'q_r'] # direct inputs
        self.inputs_hh_z = [] # transition matrix inputs
        self.outputs_hh = ['a', 'c', 'h_u', 'h_r'] # outputs (lowercase maps to A_hh, C_hh, H_u_hh, H_r_hh aggregates)
        self.intertemps_hh = ['vbeg_a'] # intertemporal variables

        # c. GE
        self.shocks = ['Gamma'] # exogenous shocks
        self.unknowns = ['K_tilde','L_tilde', 'H_u', 'H_r'] # endogenous unknowns
        self.targets = ['clearing_A','clearing_L', 'clearing_H_u', 'clearing_H_r'] 

        # d. DAG-ordering 
        self.blocks = [ # list of strings to block-functions
            'blocks.production_firm',
            'blocks.housing_investment',
            'blocks.construction_firm',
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
        par.Nh = 2  # number of housing states (rural=0, urban=1)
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
        par.X_u = 1.0 # land in the urban region
        par.X_r = 2.0 # land in the rural region
        par.mu_1 = 1.0/3.0 # capital share in construction
        par.mu_2 = 1.0/3.0 # labor share in construction
        par.delta_H = 0.025 # housing depreciation
        
        # 1. partial equilibrium objects (initial guesses)
        par.r = 0.05
        par.q_r = 1.0  # price of rural housing
        par.q_u = 5.0  # price of urban housing relative to rural

        # 2. preferences
        par.beta = 0.95
        par.rho = 1.95
        par.gamma = 2.0
        par.kappa = 0.1  # additive preference shifter for urban housing in marginal utility

        # 3. housing parameters
        par.h_r = 10.0  # rural housing service level
        par.h_u = 11.0  # urban housing service level
        par.zeta = 0.1  # transaction cost as fraction of house value when switching housing types
        
        # 4. income parameters
        par.rho_z = 0.9 # AR(1) parameter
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
        
        # 7. steady state targets (for indirect method - will be overwritten if specified)
        par.r_ss_target = 0.03  # default target interest rate
        par.w_ss_target = 1.0   # default target wage
        par.q_u_ss_target = 5.0 # default target urban house price
        par.q_r_ss_target = 1.0 # default target rural house price
        par.rK_ss_target = 0.055  # default target rental rate of capital



    def allocate_GE(self):
        """
        Custom allocation method that bypasses GEModelTools assertions.
        
        We override this to work independently of GEModelTools' restrictive validation
        that expects pols_hh to be a subset of outputs_hh. In our model:
        - pols_hh = ['a', 'c', 'pr_urban', 'pr_rural'] - individual policy functions
        - outputs_hh = ['a', 'c', 'h_u', 'h_r'] - aggregate outputs
        
        The probabilities (pr_urban, pr_rural) affect distribution dynamics but
        aren't aggregate outputs themselves.
        """
        par = self.par
        
        # Allocate steady state and path arrays for GE variables
        # This is the essential part of allocate_GE without the assertions
        
        # Allocate household aggregate outputs: A_hh, C_hh, H_u_hh, H_r_hh
        for varname in self.outputs_hh:
            # Map lowercase outputs_hh names to actual variable names
            # 'a' -> 'A_hh', 'c' -> 'C_hh', 'h_u' -> 'H_u_hh', 'h_r' -> 'H_r_hh'
            if varname == 'a':
                Varname_hh = 'A_hh'
            elif varname == 'c':
                Varname_hh = 'C_hh'
            elif varname == 'h_u':
                Varname_hh = 'H_u_hh'
            elif varname == 'h_r':
                Varname_hh = 'H_r_hh'
            else:
                # Fallback: capitalize first letter only
                Varname_hh = f'{varname[0].upper()}{varname[1:]}_hh'
            
            # ss: scalar values
            setattr(self.ss, Varname_hh, 0.0)
            # path: time series
            setattr(self.path, Varname_hh, np.zeros((par.T, 1)))
        
        # Allocate GE equilibrium variables from varlist (if it exists)
        if hasattr(self, 'unknowns'):
            for varname in self.unknowns:
                if not hasattr(self.ss, varname):
                    setattr(self.ss, varname, 0.0)
                if not hasattr(self.path, varname):
                    setattr(self.path, varname, np.zeros((par.T, 1)))
        
        if hasattr(self, 'targets'):
            for varname in self.targets:
                if not hasattr(self.ss, varname):
                    setattr(self.ss, varname, 0.0)
                if not hasattr(self.path, varname):
                    setattr(self.path, varname, np.zeros((par.T, 1)))
        
        # Allocate shocks
        if hasattr(self, 'shocks'):
            for varname in self.shocks:
                if not hasattr(self.ss, varname):
                    setattr(self.ss, varname, getattr(par, varname, 0.0))
                if not hasattr(self.path, varname):
                    setattr(self.path, varname, np.zeros((par.T, 1)))

        # Allocate household inputs
        for varname in self.inputs_hh:
            if not hasattr(self.ss, varname):
                setattr(self.ss, varname, 0.0)
            if not hasattr(self.path, varname):
                setattr(self.path, varname, np.zeros((par.T, 1)))
        
        # Build varlist: all GE equilibrium variables
        # This includes household aggregates, unknowns, targets, inputs, and shocks
        self.varlist = []
        


        # Add household aggregate outputs - new VARLIST (maybe delete)
        for varname in self.outputs_hh:
            if varname == 'a':
                self.varlist.append('A_hh')
            elif varname == 'c':
                self.varlist.append('C_hh')
            elif varname == 'h_u':
                self.varlist.append('H_u_hh')
            elif varname == 'h_r':
                self.varlist.append('H_r_hh')
        
        # Add unknowns, targets, inputs, and shocks
        if hasattr(self, 'unknowns'):
            self.varlist.extend(self.unknowns)
        if hasattr(self, 'targets'):
            self.varlist.extend(self.targets)
        if hasattr(self, 'inputs_hh'):
            self.varlist.extend(self.inputs_hh)
        if hasattr(self, 'shocks'):
            self.varlist.extend(self.shocks)
        
        # Scan all block function signatures and allocate every variable
        # that appears as a parameter (except par, ini, ss, and 'hh' block).
        import inspect, importlib
        for blockstr in self.blocks:
            if blockstr == 'hh':
                continue
            module_name, func_name = blockstr.split('.')
            module = importlib.import_module(module_name)
            func = getattr(module, func_name)
            sig = inspect.signature(func)
            for pname in sig.parameters.keys():
                if pname in ('par', 'ini', 'ss'):
                    continue
                if pname not in self.varlist:
                    if not hasattr(self.ss, pname):
                        setattr(self.ss, pname, 0.0)
                    if not hasattr(self.path, pname):
                        setattr(self.path, pname, np.zeros((par.T, 1)))
                    self.varlist.append(pname)





    def allocate(self):
        """ allocate model """

        par = self.par

        # a. grids - create first
        self.create_grids()
        
        # b. solution - custom GE allocation (bypasses GEModelTools assertions)
        self.allocate_GE()
        
        # c. Re-ensure grids are correct (allocate_GE might reset them)
        if not hasattr(par, 'a_grid') or par.a_grid is None or len(par.a_grid) < 2 or not np.any(par.a_grid > 0):
            # Grid was overwritten, recreate it
            from consav.grids import equilogspace
            par.a_grid = equilogspace(0.0, par.a_max, par.Na)
            par.m_grid = par.a_grid.copy()

        # d. Allocate household policy arrays on regular grids
        Nfix = par.Nfix
        Nz = par.Nz
        Nh = 2  # housing states (rural=0, urban=1)
        Na = par.Na
        self.sol.a = np.zeros((Nfix, Nz, Nh, Na))
        self.sol.c = np.zeros((Nfix, Nz, Nh, Na))
        self.sol.pr_urban = np.zeros((Nfix, Nz, Nh, Na))
        self.sol.pr_rural = np.zeros((Nfix, Nz, Nh, Na))
        
        # e. Allocate distribution arrays with housing dimension
        # Distribution D has shape (Nz, Nh, Nm) where Nh=2 for housing states
        Nz = par.Nz
        Nh = 2  # housing states (rural=0, urban=1)
        Nm = par.Na
        T = par.T
        
        self.ss.D = np.zeros((Nz, Nh, Nm))
        self.path.D = np.zeros((T, Nz, Nh, Nm))
        
        # Note: outputs_hh = ['a', 'c', 'h_u', 'h_r'] map to A_hh, C_hh, H_u_hh, H_r_hh (aggregates)
        # They're allocated by allocate_GE() and computed by simulate_hh_ss()
        # Policy arrays (sol.a, sol.c, sol.pr_urban, sol.pr_rural) have shape (Nfix, Nz, Nh, Nm)

    







    ############################
    # Transition path methods  #
    ############################
    
    def evaluate_blocks(self, ini='ss', ncols=1, use_jac_hh=False):
        """ Evaluate transition path using block structure """
        transition.evaluate_path_blocks(self, use_hh_jac=use_jac_hh)
    
    def _set_unknowns(self, x, inputs=None):
        """ Set unknowns from solver vector """
        par = self.par
        path = self.path
        
        if inputs is None:
            inputs = self.unknowns
        
        x = x.reshape((len(inputs), par.T))
        for i, varname in enumerate(inputs):
            path.__dict__[varname][:, 0] = x[i, :]
    
    def _get_errors(self, inputs=None):
        """ Get errors from targets """
        errors = np.zeros((len(self.targets), self.par.T))
        for i, varname in enumerate(self.targets):
            errors[i, :] = self.path.__dict__[varname][:, 0]
        return errors
    
    def _evaluate_H(self, x, do_print=False):
        """ Evaluate error in equation system for targets """
        self._set_unknowns(x, self.unknowns)
        self.evaluate_blocks(use_jac_hh=True)
        errors = self._get_errors()
        
        if do_print:
            max_abs_error = np.max(np.abs(errors))
            for k in self.targets:
                v = getattr(self.path, k)
                print(f'{k:15s} = {np.max(np.abs(v)):8.1e}')
            print(f'\nmax abs. error: {max_abs_error:8.1e}')
        
        return errors.ravel()
    
    def compute_jacs(self, dx=1e-4, do_print=False):
        """ Compute all Jacobians using direct method """
        transition.compute_jacobians_complete(self, dx=dx, do_print=do_print)
    
    def _set_shocks(self, shocks='all', std_shock=False):
        """ Set shocks as AR(1) or from specification """
        Tshock = self.par.T // 2
        
        if type(shocks) is list or shocks == 'all':
            for shockname in self.shocks:
                patharray = getattr(self.path, shockname)
                ssvalue = getattr(self.ss, shockname)
                patharray[:, 0] = ssvalue
                
                if type(shocks) is list and shockname not in shocks:
                    continue
                
                # Get jump size
                jumpname = f'jump_{shockname}'
                if hasattr(self.par, jumpname):
                    scale = getattr(self.par, jumpname)
                else:
                    continue
                
                # Get persistence
                rhoname = f'rho_{shockname}'
                rho = getattr(self.par, rhoname) if hasattr(self.par, rhoname) else 0.9
                
                # Apply AR(1) path
                patharray[:Tshock, 0] += scale * rho ** np.arange(Tshock)
    
    def _set_unknowns_ss(self):
        """ Set unknowns to steady state """
        for unknownname in self.unknowns:
            self.path.__dict__[unknownname][:, 0] = self.ss.__dict__[unknownname]
    
    def _set_ini(self, ini_input=None):
        """ Set initial distribution and values """
        if ini_input is None or ini_input == 'ss':
            for varname in self.varlist:
                self.ini.__dict__[varname] = self.ss.__dict__[varname]
            self.ini.Dbeg = self.ss.Dbeg.copy()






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
    

    solve_hh_backwards = household_problem.solve_hh_backwards
    prepare_hh_ss = steady_state.prepare_hh_ss
    find_ss_indirect_housing = steady_state.find_ss_indirect_housing
    compute_jacobian_household_one_step_forwards = transition.compute_jacobian_household_one_step_forwards






