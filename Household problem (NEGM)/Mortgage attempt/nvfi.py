import numpy as np
from numba import njit, prange

# consav
from consav import linear_interp # for linear interpolation
from consav import golden_section_search

# local modules
import utility

########
# keep #
########

@njit
def obj_keep(c,n,m,b,inv_w,grid_a,grid_b,d_ubar,alpha,rho):
    """ evaluate bellman equation """

    # a. end-of-period assets
    a = m-c
    
    # b. continuation value (now need to interpolate over both a and b grids)
    # For keepers, mortgage debt b stays the same (b' = b)
    w = -1.0/linear_interp.interp_2d(grid_a,grid_b,inv_w,a,b)

    # c. total value
    value_of_choice = utility.func_nopar(c,n,d_ubar,alpha,rho) + w

    return -value_of_choice # we are minimizing


@njit(parallel=True)
def solve_keep(t,sol,par):
    """solve bellman equation for keepers using nvfi"""

    # unpack output
    inv_v = sol.inv_v_keep[t]
    inv_marg_u = sol.inv_marg_u_keep[t]
    c = sol.c_keep[t]

    # unpack input
    inv_w = sol.inv_w[t]
    grid_a = par.grid_a
    grid_b = par.grid_b
    d_ubar = par.d_ubar
    alpha = par.alpha
    rho = par.rho

    # loop over outer states
    for i_p in prange(par.Np):
        for i_b in range(par.Nb):
            for i_n in range(par.Nn):
                
                # outer states
                b = par.grid_b[i_b]
                n = par.grid_n[i_n]

                # loop over m state
                for i_m in range(par.Nm):
                    
                    # a. cash-on-hand
                    m = par.grid_m[i_m]
                    if i_m == 0:
                        c[i_p,i_b,i_n,i_m] = 0
                        inv_v[i_p,i_b,i_n,i_m] = 0
                        if par.do_marg_u:
                            inv_marg_u[i_p,i_b,i_n,i_m] = 0        
                        continue

                    # b. optimal choice
                    c_low = np.fmin(m/2,1e-8)
                    c_high = m
                    c[i_p,i_b,i_n,i_m] = golden_section_search.optimizer(obj_keep,c_low,c_high,args=(n,m,b,inv_w[i_p,i_b,i_n],grid_a,grid_b,d_ubar,alpha,rho),tol=par.tol)

                    # c. optimal value
                    v = -obj_keep(c[i_p,i_b,i_n,i_m],n,m,b,inv_w[i_p,i_b,i_n],grid_a,grid_b,d_ubar,alpha,rho)
                    inv_v[i_p,i_b,i_n,i_m] = -1/v
                    if par.do_marg_u:
                        inv_marg_u[i_p,i_b,i_n,i_m] = 1/utility.marg_func_nopar(c[i_p,i_b,i_n,i_m],n,d_ubar,alpha,rho)

#######
# adj #
#######

@njit
def obj_adj(d,n_old,x,theta,zeta,inv_v_keep,grid_b,grid_n,grid_m):
    """ evaluate bellman equation """

    # a. new mortgage (binding LTV constraint) #ADDED LTV constraint
    b_plus = theta * d

    # b. adjustment cost (LTV paper style) #ADDED LTV constraint
    adj_cost = zeta * (n_old + d) #ADDED LTV constraint
    
    # c. cash-on-hand after housing purchase, adjustment cost, and mortgage #ADDED LTV constraint
    # Resources: x = m + n_old (full value of old housing) #ADDED LTV constraint
    # Budget: x - adj_cost + b' = c + d + a
    # So: m = x - adj_cost + b' - d
    m = x - adj_cost + b_plus - d #ADDED LTV constraint

    # d. durables
    n = d
    
    # e. value-of-choice (interpolate at new mortgage level b_plus)
    return -linear_interp.interp_3d(grid_b,grid_n,grid_m,inv_v_keep,b_plus,n,m)  # we are minimizing

@njit(parallel=True)
def solve_adj(t,sol,par):
    """solve bellman equation for adjusters using nvfi"""

    # unpack output
    inv_v = sol.inv_v_adj[t]
    inv_marg_u = sol.inv_marg_u_adj[t]
    d = sol.d_adj[t]
    c = sol.c_adj[t]

    # unpack input
    inv_v_keep = sol.inv_v_keep[t]
    c_keep = sol.c_keep[t]
    grid_b = par.grid_b
    grid_n = par.grid_n
    grid_m = par.grid_m
    d_ubar = par.d_ubar
    alpha = par.alpha
    rho = par.rho
    theta = par.theta  #ADDED LTV constraint
    zeta = par.zeta  #ADDED LTV constraint

    # loop over outer states
    for i_p in prange(par.Np):
        for i_b in range(par.Nb):
            for i_n in range(par.Nn):  #ADDED LTV constraint - need to loop over old housing
            
                # outer states
                b = par.grid_b[i_b]
                n_old = par.grid_n[i_n]  #ADDED LTV constraint
                
                # loop over x state
                for i_x in range(par.Nx):
                    
                    # a. total resources: x = m + n_old (full value of old housing) #ADDED LTV constraint
                    x = par.grid_x[i_x]  #ADDED LTV constraint
                    
                    if i_x == 0:
                        d[i_p,i_b,i_n,i_x] = 0  #ADDED LTV constraint
                        c[i_p,i_b,i_n,i_x] = 0  #ADDED LTV constraint
                        inv_v[i_p,i_b,i_n,i_x] = 0  #ADDED LTV constraint
                        if par.do_marg_u:
                            inv_marg_u[i_p,i_b,i_n,i_x] = 0  #ADDED LTV constraint
                        continue

                    # b. optimal housing choice (LTV constraint: b' = theta * d) #ADDED LTV constraint
                    d_low = np.fmin(x/2,1e-8)  #ADDED LTV constraint
                    # Effective upper bound: need m = x - zeta*(n_old + d) + theta*d - d >= 0 #ADDED LTV constraint
                    # So: d <= (x - zeta*n_old) / (1 + zeta - theta) #ADDED LTV constraint
                    d_high = np.fmin((x - zeta*n_old) / (1.0 + zeta - theta + 1e-10), par.n_max) #ADDED LTV constraint
                    d[i_p,i_b,i_n,i_x] = golden_section_search.optimizer(obj_adj,d_low,d_high,args=(n_old,x,theta,zeta,inv_v_keep[i_p],grid_b,grid_n,grid_m),tol=par.tol)  #ADDED LTV constraint

                    # c. implied mortgage, adjustment cost, and cash-on-hand #ADDED LTV constraint
                    b_plus = theta * d[i_p,i_b,i_n,i_x] #ADDED LTV constraint
                    adj_cost_val = zeta * (n_old + d[i_p,i_b,i_n,i_x])  #ADDED LTV constraint
                    m = x - adj_cost_val + b_plus - d[i_p,i_b,i_n,i_x]  #ADDED LTV constraint
                    c[i_p,i_b,i_n,i_x] = linear_interp.interp_3d(par.grid_b,par.grid_n,par.grid_m,c_keep[i_p],b_plus,d[i_p,i_b,i_n,i_x],m)  #ADDED LTV constraint
                    inv_v[i_p,i_b,i_n,i_x] = -obj_adj(d[i_p,i_b,i_n,i_x],n_old,x_raw,theta,zeta,inv_v_keep[i_p],grid_b,grid_n,grid_m)  #ADDED LTV constraint
                    if par.do_marg_u:
                        inv_marg_u[i_p,i_b,i_n,i_x] = 1/utility.marg_func_nopar(c[i_p,i_b,i_n,i_x],d[i_p,i_b,i_n,i_x],d_ubar,alpha,rho)  #ADDED LTV constraint