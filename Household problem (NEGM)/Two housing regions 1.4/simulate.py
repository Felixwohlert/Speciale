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
    discrete = sim.discrete
    
    for t in range(par.T):
        for i in prange(par.simN):
            
            # a. beginning of period states
            if t == 0:
                z[t,i] = trans.z_plus_func(sim.z0[i],sim.psi[t,i],par)
                h[t,i] = trans.h_plus_func(sim.s0[i],par)
                m[t,i] = trans.m_plus_func(sim.a0[i],z[t,i],sim.xi[t,i],par)
            else:
                z[t,i] = trans.z_plus_func(z[t-1,i],sim.psi[t,i],par)
                h[t,i] = trans.h_plus_func(s[t-1,i],par)
                m[t,i] = trans.m_plus_func(a[t-1,i],z[t,i],sim.xi[t,i],par)
            
            # b. optimal choices and post decision states
            optimal_choice(t,z[t,i],h[t,i],m[t,i],discrete[t,i:],s[t,i:],c[t,i:],a[t,i:],sol,par)
            
@njit            
def optimal_choice(t,z,h,m,discrete,s,c,a,sol,par):

    x = trans.x_plus_func(m,h,par)
    region = 0

    # a. discrete choice
    inv_v_keep = linear_interp.interp_3d(par.grid_z,par.grid_h,par.grid_m,sol.inv_v_keep[region,t],z,h,m)
    inv_v_adj = linear_interp.interp_2d(par.grid_z,par.grid_x,sol.inv_v_adj[region,t],z,x)
    inv_v_move = linear_interp.interp_2d(par.grid_z,par.grid_x,sol.inv_v_move[region,t],z,x)
    adjust = inv_v_adj >= inv_v_keep and inv_v_adj >= inv_v_move
    move = inv_v_move > inv_v_keep and inv_v_move > inv_v_adj
    
    # b. continuous choices
    if adjust:

        discrete[0] = 1
        
        s[0] = linear_interp.interp_2d(
            par.grid_z,par.grid_x,sol.s_adj[region,t],
            z,x)

        c[0] = linear_interp.interp_2d(
            par.grid_z,par.grid_x,sol.c_adj[region,t],
            z,x)

        tot = s[0]+c[0]
        if tot > x: 
            s[0] *= x/tot
            c[0] *= x/tot
            a[0] = 0.0
        else:
            a[0] = x - tot

    elif move:

        discrete[0] = 2

        s[0] = linear_interp.interp_2d(
            par.grid_z,par.grid_x,sol.s_move[region,t],
            z,x)

        c[0] = linear_interp.interp_2d(
            par.grid_z,par.grid_x,sol.c_move[region,t],
            z,x)

        tot = s[0]+c[0]
        if tot > x: 
            s[0] *= x/tot
            c[0] *= x/tot
            a[0] = 0.0
        else:
            a[0] = x - tot
            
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
                    h_plus = trans.h_plus_func(sim.s[t,i],par)
                    m_plus = trans.m_plus_func(sim.a[t,i],z_plus,xi,par)

                    # iii. weight
                    weight = psi_w*xi_w

                    # iv. next-period choices
                    optimal_choice(t+1,z_plus,h_plus,m_plus,discrete_plus,s_plus,c_plus,a_plus,sol,par)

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
            
