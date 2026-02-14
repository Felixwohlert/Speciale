import numpy as np
from numba import njit, prange

# consav
from consav import golden_section_search

# local modules
import utility

# a. objective
@njit
def obj_last_period(s,x,par):
    """ objective function in last period """
    
    # implied consumption - must consume all remaining resources in last period
    c = x-s

    return -utility.func(c,s,par)

@njit(parallel=True)
def solve(t,sol,par):
    """ solve the problem in the last period with discrete region choice """
    ## NOTE: in the last period, people will not choose to move or adjust, but will liquidate as much of their housing as possible

    # Loop over both regions
    for region in range(2):

        # unpack region-specific arrays
        inv_v_keep = sol.inv_v_keep[region,t]
        inv_marg_u_keep = sol.inv_marg_u_keep[region,t]
        c_keep = sol.c_keep[region,t]
        inv_v_adj = sol.inv_v_adj[region,t]
        inv_marg_u_adj = sol.inv_marg_u_adj[region,t]
        s_adj = sol.s_adj[region,t]
        c_adj = sol.c_adj[region,t]
        inv_v_move = sol.inv_v_move[region,t]
        inv_marg_u_move = sol.inv_marg_u_move[region,t]
        s_move = sol.s_move[region,t]
        c_move = sol.c_move[region,t]

        # a. keep (stay in current region with same housing)
        for i_z in prange(par.Nz):
            for i_h in range(par.Nh):
                for i_m in range(par.Nm):
                                
                    # i. states
                    h = par.grid_h[i_h]
                    m = par.grid_m[i_m]

                    if m == 0: # forced c = 0 
                        c_keep[i_z,i_h,i_m] = 0
                        inv_v_keep[i_z,i_h,i_m] = 0
                        inv_marg_u_keep[i_z,i_h,i_m] = 0
                        continue
                    
                    # ii. optimal choice
                    c_keep[i_z,i_h,i_m] = m #consume all remaining resources in last period

                    # iii. optimal value
                    v_keep = utility.func(c_keep[i_z,i_h,i_m],h,par)
                    inv_v_keep[i_z,i_h,i_m] = -1.0/v_keep
                    inv_marg_u_keep[i_z,i_h,i_m] = 1.0/utility.marg_func(c_keep[i_z,i_h,i_m],h,par)

        # b. adj (adjust housing within current region)
        for i_z in prange(par.Nz):
            for i_h in range(par.Nh):
                for i_x in range(par.Nx):
                    
                    # i. states
                    x = par.grid_x[i_x]

                    if x == 0: # forced c = s = 0
                        s_adj[i_z,i_h,i_x] = 0
                        c_adj[i_z,i_h,i_x] = 0
                        inv_v_adj[i_z,i_h,i_x] = 0
                        inv_marg_u_adj[i_z,i_h,i_x] = 0
                        continue

                    # ii. optimal choices
                    s_low = np.fmin(x/2,1e-8)
                    s_high = np.fmin(x,par.h_max)            
                    s_adj[i_z,i_h,i_x] = golden_section_search.optimizer(obj_last_period,s_low,s_high,args=(x,par),tol=par.tol)
                    c_adj[i_z,i_h,i_x] = x-s_adj[i_z,i_h,i_x] 

                    # iii. optimal value
                    v_adj = -obj_last_period(s_adj[i_z,i_h,i_x],x,par)
                    inv_v_adj[i_z,i_h,i_x] = -1.0/v_adj
                    inv_marg_u_adj[i_z,i_h,i_x] = 1.0/utility.marg_func(c_adj[i_z,i_h,i_x],s_adj[i_z,i_h,i_x],par)

        # c. move (move to OTHER region and choose new housing)
        for i_z in prange(par.Nz):
            for i_h in range(par.Nh):
                for i_x in range(par.Nx):
                    
                    # i. states and moving cost
                    x = par.grid_x[i_x]

                    if x <= 0: # cannot afford to move
                        s_move[i_z,i_h,i_x] = 0
                        c_move[i_z,i_h,i_x] = 0
                        inv_v_move[i_z,i_h,i_x] = 0
                        inv_marg_u_move[i_z,i_h,i_x] = 0
                        continue

                    # ii. optimal choices after moving cost
                    s_low = np.fmin(x/2,1e-8)
                    s_high = np.fmin(x,par.h_max)            
                    s_move[i_z,i_h,i_x] = golden_section_search.optimizer(obj_last_period,s_low,s_high,args=(x,par),tol=par.tol)
                    c_move[i_z,i_h,i_x] = x-s_move[i_z,i_h,i_x]

                    # iii. optimal value
                    v_move = -obj_last_period(s_move[i_z,i_h,i_x],x,par)
                    inv_v_move[i_z,i_h,i_x] = -1.0/v_move
                    inv_marg_u_move[i_z,i_h,i_x] = 1.0/utility.marg_func(c_move[i_z,i_h,i_x],s_move[i_z,i_h,i_x],par)
