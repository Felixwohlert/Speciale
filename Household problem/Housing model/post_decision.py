import numpy as np
from numba import njit, prange

# consav
from consav import linear_interp # for linear interpolation

# local modules
import utility
import trans

@njit(parallel=True)
def compute_wq(t,sol,par,compute_q=False):
    """ compute the post-decision functions w and/or q """

    # unpack
    inv_w = sol.inv_w[t]
    q = sol.q[t]

    # loop over outermost post-decision state
    for i_p in prange(par.Np):

        # allocate temporary containers
        m_plus = np.zeros(par.Na)
        x_plus = np.zeros(par.Na)
        w = np.zeros(par.Na) 
        inv_v_keep_plus = np.zeros(par.Na)
        inv_marg_u_keep_plus = np.zeros(par.Na)
        inv_v_adj_plus = np.zeros(par.Na)
        inv_marg_u_adj_plus = np.zeros(par.Na)
        
        # loop over mortgage debt state
        for i_b in range(par.Nb):
        
            # loop over other outer post-decision states
            for i_n in range(par.Nn):

                # a. permanent income, mortgage debt, and durable stock
                p = par.grid_p[i_p]
                b = par.grid_b[i_b]
                n = par.grid_n[i_n]

                # b. initialize at zero
                for i_a in range(par.Na):
                    w[i_a] = 0.0
                    q[i_p,i_b,i_n,i_a] = 0.0

            # c. loop over shocks and then end-of-period assets
            for ishock in range(par.Nshocks):
                
                # i. shocks
                psi_plus = par.psi[ishock]
                psi_plus_w = par.psi_w[ishock]
                xi_plus = par.xi[ishock]
                xi_plus_w = par.xi_w[ishock]

                # ii. next-period income and durables
                p_plus = trans.p_plus_func(p,psi_plus,par)
                n_plus = trans.n_plus_func(n,par)

                # iii. prepare interpolators
                prep_keep = linear_interp.interp_3d_prep(par.grid_p,par.grid_n,p_plus,n_plus,par.Na)
                prep_adj = linear_interp.interp_2d_prep(par.grid_p,p_plus,par.Na)

                # iv. weight
                weight = psi_plus_w*xi_plus_w

                # v. next-period cash-on-hand and total resources
                # Note: for keepers (post-decision), b_plus = b, so mortgage terms cancel: R*a + y - R*b + b = R*a + y
                for i_a in range(par.Na):
                    y_plus = p_plus*xi_plus
                    m_plus[i_a] = par.R*par.grid_a[i_a] + y_plus
                    x_plus[i_a] = trans.x_plus_func(m_plus[i_a],n_plus,par)
                
                # vi. interpolate
                # keeper: 3D (p, n, m) - independent of mortgage since b_plus = b for keepers
                linear_interp.interp_3d_only_last_vec_mon(prep_keep,par.grid_p,par.grid_n,par.grid_m,sol.inv_v_keep[t+1],p_plus,n_plus,m_plus,inv_v_keep_plus)
                # adjuster: 4D (p, b, n, x) - extract slice at mortgage level i_b: shape (Np, Nn, Nx)
                # Then interpolate over (p, n) with x vectorized
                inv_v_adj_b = sol.inv_v_adj[t+1, :, i_b, :, :]  
                prep_adj_b = linear_interp.interp_2d_prep(par.grid_p,par.grid_n,p_plus,n_plus)
                linear_interp.interp_2d_only_last_vec_mon(prep_adj_b,par.grid_p,par.grid_n,inv_v_adj_b,p_plus,n_plus,inv_v_adj_plus)
                if compute_q:
                    linear_interp.interp_3d_only_last_vec_mon_rep(prep_keep,par.grid_p,par.grid_n,par.grid_m,sol.inv_marg_u_keep[t+1],p_plus,n_plus,m_plus,inv_marg_u_keep_plus)
                    inv_marg_u_adj_b = sol.inv_marg_u_adj[t+1, :, i_b, :, :]
                    linear_interp.interp_2d_only_last_vec_mon_rep(prep_adj_b,par.grid_p,par.grid_n,inv_marg_u_adj_b,p_plus,n_plus,inv_marg_u_adj_plus)
                     
                # vii. max and accumulate
                if compute_q:

                    for i_a in range(par.Na):                                

                        keep = inv_v_keep_plus[i_a] > inv_v_adj_plus[i_a]
                        if keep:
                            v_plus = -1/inv_v_keep_plus[i_a]
                            marg_u_plus = 1/inv_marg_u_keep_plus[i_a]
                        else:
                            v_plus = -1/inv_v_adj_plus[i_a]
                            marg_u_plus = 1/inv_marg_u_adj_plus[i_a]

                        w[i_a] += weight*par.beta*v_plus
                        q[i_p,i_b,i_n,i_a] += weight*par.beta*par.R*marg_u_plus

                else:

                    for i_a in range(par.Na):
                        w[i_a] += weight*par.beta*(-1.0/np.fmax(inv_v_keep_plus[i_a],inv_v_adj_plus[i_a]))
        
                # d. transform post decision value function
                for i_a in range(par.Na):
                    inv_w[i_p,i_b,i_n,i_a] = -1/w[i_a]