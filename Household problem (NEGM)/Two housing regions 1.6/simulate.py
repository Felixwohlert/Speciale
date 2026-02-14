import numpy as np
from numba import njit, prange

 # consav
from consav import linear_interp # for linear interpolation

# local modules
import trans
import utility

@njit(parallel=True)
def lifecycle(sim,sol,par):
    """ simulate full life-cycle """

    # unpack
    z = sim.z
    h = sim.h
    m = sim.m
    c = sim.c
    s = sim.s
    a = sim.a
    region = sim.region
    discrete = sim.discrete
    
    for t in range(par.T):
        for i in prange(par.simN):
            
            # a. beginning of period states
            if t == 0:
                z[t,i] = trans.z_plus_func(sim.z0[i],sim.psi[t,i],par)
                h[t,i] = trans.h_plus_func_region(sim.s0[i],sim.region0[i],par)
                m[t,i] = trans.m_plus_func(sim.a0[i],z[t,i],sim.xi[t,i],par)
                region[t,i] = sim.region0[i]
            else:
                z[t,i] = trans.z_plus_func(z[t-1,i],sim.psi[t,i],par)
                # Region might have changed if moved
                if discrete[t-1,i] == 2:  # moved
                    region[t,i] = 1 - region[t-1,i]  # switch to other region
                else:
                    region[t,i] = region[t-1,i]  # stay in same region
                h[t,i] = trans.h_plus_func_region(s[t-1,i],region[t,i],par)
                m[t,i] = trans.m_plus_func(a[t-1,i],z[t,i],sim.xi[t,i],par)
            
            # b. optimal choices and post decision states
            optimal_choice(t,region[t,i],z[t,i],h[t,i],m[t,i],discrete[t,i:],s[t,i:],c[t,i:],a[t,i:],sol,par)
            
@njit            
def optimal_choice(t,region,z,h,m,discrete,s,c,a,sol,par):

    # Compute resources for adjusting (lower cost) and moving (higher cost)
    x_adj = trans.x_plus_func_region(m,h,0,region,par)
    x_move = trans.x_plus_func_move(m,h,0,region,par)

    # a. discrete choice - need to interpolate over h for adj and move
    inv_v_keep = linear_interp.interp_3d(par.grid_z,par.grid_h,par.grid_m,sol.inv_v_keep[region,t],z,h,m)
    inv_v_adj = linear_interp.interp_3d(par.grid_z,par.grid_h,par.grid_x,sol.inv_v_adj[region,t],z,h,x_adj)
    inv_v_move = linear_interp.interp_3d(par.grid_z,par.grid_h,par.grid_x,sol.inv_v_move[region,t],z,h,x_move)
    adjust = inv_v_adj >= inv_v_keep and inv_v_adj >= inv_v_move
    move = inv_v_move > inv_v_keep and inv_v_move > inv_v_adj
    
    # b. continuous choices
    if adjust:

        discrete[0] = 1
        
        # Find closest h index for interpolation
        i_h = 0
        for ih in range(par.Nh):
            if par.grid_h[ih] <= h:
                i_h = ih
        
        # Extract 2D slice for interpolation
        s_adj_2d = sol.s_adj[region,t,:,i_h,:]
        c_adj_2d = sol.c_adj[region,t,:,i_h,:]
        
        s[0] = linear_interp.interp_2d(
            par.grid_z,par.grid_x,s_adj_2d,
            z,x_adj)

        c[0] = linear_interp.interp_2d(
            par.grid_z,par.grid_x,c_adj_2d,
            z,x_adj)

        tot = s[0]+c[0]
        if tot > x_adj: 
            s[0] *= x_adj/tot
            c[0] *= x_adj/tot
            a[0] = 0.0
        else:
            a[0] = x_adj - tot

    elif move:

        discrete[0] = 2

        # Find closest h index for interpolation
        i_h = 0
        for ih in range(par.Nh):
            if par.grid_h[ih] <= h:
                i_h = ih

        # Extract 2D slice for interpolation
        s_move_2d = sol.s_move[region,t,:,i_h,:]
        c_move_2d = sol.c_move[region,t,:,i_h,:]

        s[0] = linear_interp.interp_2d(
            par.grid_z,par.grid_x,s_move_2d,
            z,x_move)

        c[0] = linear_interp.interp_2d(
            par.grid_z,par.grid_x,c_move_2d,
            z,x_move)

        tot = s[0]+c[0]
        if tot > x_move: 
            s[0] *= x_move/tot
            c[0] *= x_move/tot
            a[0] = 0.0
        else:
            a[0] = x_move - tot
            
    else: 
            
        discrete[0] = 0

        s[0] = h

        c[0] = linear_interp.interp_3d(
            par.grid_z,par.grid_h,par.grid_m,sol.c_keep[region,t],
            z,h,m)

        if c[0] > m: 
            c[0] = m
            a[0] = 0.0
        else:
            a[0] = m - c[0]
        

@njit            
def euler_errors(sim,sol,par):

    # unpack
    euler_error = sim.euler_error
    euler_error_c = sim.euler_error_c
    
    for i in prange(par.simN):
        
        discrete_plus = np.zeros(1)
        s_plus = np.zeros(1)
        c_plus = np.zeros(1)
        a_plus = np.zeros(1)

        for t in range(par.T-1):

            constrained = sim.a[t,i] < par.euler_cutoff
            
            if constrained:

                euler_error[t,i] = np.nan
                euler_error_c[t,i] = np.nan
                continue

            else:

                RHS = 0.0
                for ishock in range(par.Nshocks):
                        
                    # i. shocks
                    psi = par.psi[ishock]
                    psi_w = par.psi_w[ishock]
                    xi = par.xi[ishock]
                    xi_w = par.xi_w[ishock]

                    # ii. next-period states
                    z_plus = trans.z_plus_func(sim.z[t,i],psi,par)
                    region_plus = sim.region[t+1,i] if t+1 < par.T else sim.region[t,i]
                    h_plus = trans.h_plus_func_region(sim.s[t,i],region_plus,par)
                    m_plus = trans.m_plus_func(sim.a[t,i],z_plus,xi,par)

                    # iii. weight
                    weight = psi_w*xi_w

                    # iv. next-period choices
                    optimal_choice(t+1,region_plus,z_plus,h_plus,m_plus,discrete_plus,s_plus,c_plus,a_plus,sol,par)

                    # v. next-period marginal utility
                    RHS += weight*par.beta*par.R*utility.marg_func(c_plus[0],s_plus[0],par)
                
                euler_error[t,i] = sim.c[t,i] - utility.inv_marg_func(RHS,sim.s[t,i],par)

                euler_error_c[t,i] = sim.c[t,i]

@njit(parallel=True)
def calc_utility(sim,sol,par):
    """ calculate utility for each individual """

    # unpack
    u = sim.utility
    
    for t in range(par.T):
        for i in prange(par.simN):
            
            u[i] += par.beta**t*utility.func(sim.c[t,i],sim.s[t,i],par)
            
