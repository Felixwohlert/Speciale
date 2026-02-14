import numpy as np
from numba import njit, prange

 # consav
from consav import linear_interp # for linear interpolation
from consav import golden_section_search # for optimization in keeper problem

# quantecon
import quantecon as qe # for optimization in adjuster problem

# local modules
import utility
import trans

@njit
def value_of_choice(t,c,s,z,x,inv_v_keep,inv_v_adj,par):
    
    # a. end-of-period-assets
    a = x-c-s
    
    # b. continuation value
    w = 0
    for ishock in range(par.Nshocks):
        
        # i. shocks
        psi = par.psi[ishock]
        psi_w = par.psi_w[ishock]
        xi = par.xi[ishock]
        xi_w = par.xi_w[ishock]
        
        # ii. next-period states
        z_plus = trans.z_plus_func(z,psi,par)
        h_plus = trans.h_plus_func(s,par)
        m_plus = trans.m_plus_func(a,z_plus,xi,par)
        x_plus = trans.x_plus_func(m_plus,h_plus,par)
        
        # iii. weight
        weight = psi_w*xi_w

        # iv. update
        inv_v_plus_keep_now = linear_interp.interp_3d(par.grid_z,par.grid_h,par.grid_m,
                                  inv_v_keep[t+1], z_plus, h_plus,
                                                      m_plus)

        inv_v_plus_adj_now = linear_interp.interp_2d(par.grid_z, par.grid_x, 
                                 inv_v_adj[t+1], z_plus, x_plus)
        
        v_plus_now = - np.inf  # huge negative value
        
        if inv_v_plus_keep_now > inv_v_plus_adj_now and inv_v_plus_keep_now > 0:
            v_plus_now = -1/inv_v_plus_keep_now
        elif inv_v_plus_adj_now > 0:
            v_plus_now = -1/inv_v_plus_adj_now
            
        w += weight*par.beta*v_plus_now
        
    # v. total value
    v = utility.func(c,s,par) + w

    return v # we are minimizing
         
########
# keep #
########
    
@njit
def obj_keep(c,t,h,z,m,inv_v_keep,inv_v_adj,par): # max wrt. c
    """ evaluate bellman equation keepers """
    
    # unpack (helps numba optimize)
    s = h
    x = m + h

    penalty = 0
    if c <= 1e-12:
        penalty = 10_000*(1e-12-c)
        c = 1e-12

    return -value_of_choice(t,c,s,z,x,inv_v_keep,inv_v_adj,par) + penalty # minimization

# b. solve keep
@njit(parallel=True)
def solve_keep(t,sol,par):
    """solve bellman equation for keepers using vfi"""

    for region in range(2):

        # unpack (helps numba optimize)
        inv_v = sol.inv_v_keep[region,t]
        c = sol.c_keep[region,t]
        
        # keep: loop over outer states
        for i_z in prange(par.Nz): # loop in parallel        
            for i_h in range(par.Nh):

                z = par.grid_z[i_z]
                h = par.grid_h[i_h]
            
                # loop over cash-on-hand
                for i_m in range(par.Nm):

                    # a. cash-on-hand
                    m = par.grid_m[i_m]
                    if i_m == 0: 
                        c[i_z,i_h,i_m] = 0
                        inv_v[i_z,i_h,i_m] = 0
                        continue
                    
                    # b. optimal choice
                    c_low = np.fmin(m/2,1e-8)
                    c_high = m
                    c_opt = golden_section_search.optimizer(obj_keep,c_low,c_high,
                        args=(t,h,z,m,sol.inv_v_keep[region],sol.inv_v_adj[region],par),tol=par.tol)
                    c[i_z,i_h,i_m] = c_opt

                    # c. optimal value
                    v = -obj_keep(c[i_z,i_h,i_m],t,h,z,m,sol.inv_v_keep[region],sol.inv_v_adj[region],par)
                    inv_v[i_z,i_h,i_m] = -1/v
                
#######
# adj #
#######

@njit
def obj_adj(choices,t,z,h,x,inv_v_keep,inv_v_adj,par):
    """ evaluate bellman equation adjusters """
    
    # load consumption and durable consumption guesses from optimizer
    c = choices[0]
    s = choices[1]

    # create penalty function to comply with c + d < x (not included in bounds of Nelder-Mead)
    penalty = 0

    if c+s > x:

        penalty = 10_000*(c+s-x)
        c /= (c+s)/x
        s /= (c+s)/x

    return value_of_choice(t,c,s,z,x,inv_v_keep,inv_v_adj,par) - penalty # maximization

# c. solve adjuster problem (2D optimization)
@njit(parallel=True)
def solve_adj(t,sol,par):

    # unpack (helps numba optimize)
    for region in range(2):

        inv_v = sol.inv_v_adj[region,t]
        h = sol.h_adj[region,t]
        s = sol.s_adj[region,t]
        c = sol.c_adj[region,t]

        # adj: loop over outer states (now with h dimension)
        for i_z in prange(par.Nz):
            for i_h in range(par.Nh):
                z = par.grid_z[i_z]
                choices = np.zeros(2)
        
                # loop over x state
                for i_x in range(par.Nx):
                    
                    # a. cash-on-hand
                    x = par.grid_x[i_x]
                    
                    if i_x == 0:
                        h[i_z,i_h,i_x] = 0
                        s[i_z,i_h,i_x] = 0
                        c[i_z,i_h,i_x] = 0
                        inv_v[i_z,i_h,i_x] = 0
                        continue
                    elif i_x == 1: # initial guesses for Nelder-Mead
                        choices[0] = x/3
                        choices[1] = x/3
            
                    # b. optimal choice
                    results = qe.optimize.nelder_mead(obj_adj,choices, 
                        bounds = np.array([[1e-8,x],[1e-8,x]]), 
                        args=(t,z,x,par.grid_h[i_h],sol.inv_v_keep[region],sol.inv_v_adj[region],par),
                        tol_x=par.tol, 
                        max_iter=1000)

                    choices = results[0]
                    minf = results[1]

                    # c. optimal values
                    c[i_z,i_h,i_x] = choices[0]
                    s[i_z,i_h,i_x] = choices[1]  
                    h[i_z,i_h,i_x] = choices[1]  # h equals the durables choice s
                    inv_v[i_z,i_h,i_x] = -1/minf # minus due to maximization