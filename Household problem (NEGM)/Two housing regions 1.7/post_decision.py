import numpy as np
from numba import njit, prange

# consav
from consav import linear_interp # for linear interpolation

# local modules
import utility
import trans

@njit(parallel=True)
def compute_wq(t,sol,par,compute_q=False):
    """ compute the post-decision functions w and/or q with discrete region choice """

    # Loop over both regions
    for region in range(2):

        # unpack region-specific arrays
        inv_w = sol.inv_w[region,t]
        q = sol.q[region,t]
        q_b = sol.q_b[region,t]  # marginal value w.r.t. mortgage

        # loop over outermost post-decision states
        for i_z in prange(par.Nz):

            # allocate temporary containers for current region (stay)
            m_plus = np.zeros(par.Na)
            b_plus = np.zeros(par.Na)  # amortized mortgage
            x_plus_same = np.zeros(par.Na)
            x_plus_other = np.zeros(par.Na)
            w = np.zeros(par.Na) 
            q_b_accum = np.zeros(par.Na)  # accumulate marginal value w.r.t. b
            inv_v_keep_plus = np.zeros(par.Na)
            inv_marg_u_keep_plus = np.zeros(par.Na)
            inv_v_adj_plus = np.zeros(par.Na)
            inv_marg_u_adj_plus = np.zeros(par.Na)
            inv_v_move_plus = np.zeros(par.Na)
            inv_marg_u_move_plus = np.zeros(par.Na)
            
            # loop over other outer post-decision states
            for i_h in range(par.Nh):
                for i_b in range(par.Nb):

                    # a. permanent income and durable stock, mortgage
                    z = par.grid_z[i_z]
                    h = par.grid_h[i_h]
                    b = par.grid_b[i_b]

                    # b. initialize at zero
                    for i_a in range(par.Na):
                        w[i_a] = 0.0
                        q[i_z,i_h,i_b,i_a] = 0.0
                        q_b_accum[i_a] = 0.0

                # c. loop over shocks
                for ishock in range(par.Nshocks):
                    
                    # i. shocks
                    psi_plus = par.psi[ishock]
                    psi_plus_w = par.psi_w[ishock]
                    xi_plus = par.xi[ishock]
                    xi_plus_w = par.xi_w[ishock]

                    # ii. next-period income and durables (region-specific depreciation)
                    z_plus = trans.z_plus_func(z,psi_plus,par)
                    h_plus = trans.h_plus_func_region(h,region,par)

                    # iii. prepare interpolators for SAME region
                    prep_keep = linear_interp.interp_3d_prep(par.grid_z,par.grid_h,z_plus,h_plus,par.Na)
                    prep_adj = linear_interp.interp_2d_prep(par.grid_z,z_plus,par.Na)
                    prep_move = linear_interp.interp_2d_prep(par.grid_z,z_plus,par.Na)

                    # iv. weight
                    weight = psi_plus_w*xi_plus_w

                    # v. next-period cash-on-hand and total resources
                    for i_a in range(par.Na):
            
                        m_plus[i_a] = trans.m_plus_func(par.grid_a[i_a],z_plus,xi_plus,par)
                        # resources in same region (adjust within region: lower cost)
                        x_plus_same[i_a] = trans.x_plus_func_region(m_plus[i_a],h,h_plus,region,par)
                        # resources if moving to OTHER region (higher cost: zeta + zeta_move)
                        x_plus_other[i_a] = trans.x_plus_func_move(m_plus[i_a],h,h_plus,region,par)
                    
                    # vi. interpolate value functions
                    # Stay in same region: keeper or adjuster
                    linear_interp.interp_3d_only_last_vec_mon(prep_keep,par.grid_z,par.grid_h,par.grid_m,
                                                               sol.inv_v_keep[region,t+1],z_plus,h_plus,m_plus,inv_v_keep_plus)
                    linear_interp.interp_2d_only_last_vec_mon(prep_adj,par.grid_z,par.grid_x,
                                                               sol.inv_v_adj[region,t+1,:,i_h,:],z_plus,x_plus_same,inv_v_adj_plus)
                    # Move to OTHER region
                    other_region = 1 - region
                    linear_interp.interp_2d_only_last_vec_mon(prep_move,par.grid_z,par.grid_x,
                                                               sol.inv_v_move[other_region,t+1,:,i_h,:],z_plus,x_plus_other,inv_v_move_plus)
                    
                    if compute_q:
                        linear_interp.interp_3d_only_last_vec_mon_rep(prep_keep,par.grid_z,par.grid_h,par.grid_m,
                                                                       sol.inv_marg_u_keep[region,t+1],z_plus,h_plus,m_plus,inv_marg_u_keep_plus)
                        linear_interp.interp_2d_only_last_vec_mon_rep(prep_adj,par.grid_z,par.grid_x,
                                                                       sol.inv_marg_u_adj[region,t+1,:,i_h,:],z_plus,x_plus_same,inv_marg_u_adj_plus)
                        linear_interp.interp_2d_only_last_vec_mon_rep(prep_move,par.grid_z,par.grid_x,
                                                                       sol.inv_marg_u_move[other_region,t+1,:,i_h,:],z_plus,x_plus_other,inv_marg_u_move_plus)
                         
                    # vii. max over three choices and accumulate
                    if compute_q:

                        for i_a in range(par.Na):                                

                            # Three-way comparison: keep, adjust, move
                            if inv_v_keep_plus[i_a] >= inv_v_adj_plus[i_a] and inv_v_keep_plus[i_a] >= inv_v_move_plus[i_a]:
                                # Keep is best
                                v_plus = -1/inv_v_keep_plus[i_a]
                                marg_u_plus = 1/inv_marg_u_keep_plus[i_a]
                            elif inv_v_adj_plus[i_a] >= inv_v_move_plus[i_a]:
                                # Adjust is best
                                v_plus = -1/inv_v_adj_plus[i_a]
                                marg_u_plus = 1/inv_marg_u_adj_plus[i_a]
                            else:
                                # Move is best
                                v_plus = -1/inv_v_move_plus[i_a]
                                marg_u_plus = 1/inv_marg_u_move_plus[i_a]

                            w[i_a] += weight*par.beta*v_plus
                            q[i_z,i_h,i_a] += weight*par.beta*par.R*marg_u_plus

                    else:

                        for i_a in range(par.Na):
                            # Take max over three choices
                            max_inv_v = np.fmax(np.fmax(inv_v_keep_plus[i_a],inv_v_adj_plus[i_a]),inv_v_move_plus[i_a])
                            w[i_a] += weight*par.beta*(-1.0/max_inv_v)
            
                # d. transform post decision value function
                for i_a in range(par.Na):
                    inv_w[i_z,i_h,i_a] = -1/w[i_a]