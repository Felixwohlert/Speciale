import numpy as np
from numba import njit, prange

# consav
from consav import linear_interp # for linear interpolation
from consav import upperenvelope

# local modules
import utility

negm_upperenvelope = upperenvelope.create(utility.func,use_inv_w=True)

@njit(parallel=True)
def solve_keep(t,sol,par):
    """solve the bellman equation using the endogenous grid method with regions"""

    # ADDED: loop over regions (0 and 1)
    for region in range(2):

        # unpack region-specific views
        inv_v = sol.inv_v_keep[region,t]
        inv_marg_u = sol.inv_marg_u_keep[region,t]
        c = sol.c_keep[region,t]
        q_c = sol.q_c[region,t]
        q_m = sol.q_m[region,t]
        q = sol.q[region,t]
        inv_w = sol.inv_w[region,t]

        for i_z in prange(par.Nz):
            
            # temporary container
            v_ast_vec = np.zeros(par.Nm)

            for i_h in range(par.Nh):
                
                # use euler equation
                h = par.grid_h[i_h]
                for i_a in range(par.Na):
                    q_c[i_z,i_h,i_a] = utility.inv_marg_func(q[i_z,i_h,i_a],h,par)
                    q_m[i_z,i_h,i_a] = par.grid_a[i_a] + q_c[i_z,i_h,i_a]
            
                # upperenvelope
                negm_upperenvelope(par.grid_a,q_m[i_z,i_h],q_c[i_z,i_h],inv_w[i_z,i_h],
                   par.grid_m,c[i_z,i_h],v_ast_vec,h,par)        
                # negative inverse
                for i_m in range(par.Nm):
                    inv_v[i_z,i_h,i_m] = -1/v_ast_vec[i_m]
                    if par.do_marg_u:
                        inv_marg_u[i_z,i_h,i_m] = 1/utility.marg_func(c[i_z,i_h,i_m],h,par)