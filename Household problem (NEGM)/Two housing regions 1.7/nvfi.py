import numpy as np
from numba import njit, prange

# consav
from consav import linear_interp # for linear interpolation
from consav import golden_section_search

# local modules
import utility
import trans

########
# keep #
########

@njit
def obj_keep(c,h,m,b,inv_w,grid_a,d_ubar,alpha,rho,chi):
    """ evaluate bellman equation for keeper with mortgage payment """

    # a. mortgage payment reduces available cash
    mortgage_payment = chi * b
    m_after_mortgage = m - mortgage_payment
    
    if m_after_mortgage <= 0:  # cannot pay mortgage, invalid choice
        return 1e10
    
    # b. end-of-period assets 
    a = m_after_mortgage - c
    
    if a < 0:  # no borrowing except mortgages
        return 1e10
    
    # c. continuation value
    w = -1.0/linear_interp.interp_1d(grid_a,inv_w,a)

    # d. total value
    value_of_choice = utility.func_nopar(c,h,d_ubar,alpha,rho) + w

    return -value_of_choice # we are minimizing


@njit(parallel=True)
def solve_keep(t,sol,par):
    """solve bellman equation for keepers using nvfi with region and mortgage dimensions"""

    # Loop over both regions
    for region in range(2):

        # unpack output
        inv_v = sol.inv_v_keep[region,t]
        inv_marg_u = sol.inv_marg_u_keep[region,t]
        c = sol.c_keep[region,t]

        # unpack input
        inv_w = sol.inv_w[region,t]
        grid_a = par.grid_a
        d_ubar = par.d_ubar
        alpha = par.alpha
        rho = par.rho
        chi = par.chi

        # loop over outer states z, h, b, m
        for i_z in prange(par.Nz):
            for i_h in range(par.Nh):
                for i_b in range(par.Nb):
                    
                    # outer states
                    h = par.grid_h[i_h]
                    b = par.grid_b[i_b]

                    # loop over m state
                    for i_m in range(par.Nm):
                        
                        # a. cash-on-hand
                        m = par.grid_m[i_m]
                        if i_m == 0:
                            c[i_z,i_h,i_b,i_m] = 0
                            inv_v[i_z,i_h,i_b,i_m] = 0
                            if par.do_marg_u:
                                inv_marg_u[i_z,i_h,i_b,i_m] = 0        
                            continue

                        # b. optimal choice (consumption, mortgage choice implicit via a)
                        # Maximum consumption is m - mortgage_payment
                        mortgage_payment = chi * b
                        m_after_mortgage = m - mortgage_payment
                        
                        if m_after_mortgage <= 0:
                            c[i_z,i_h,i_b,i_m] = 0
                            inv_v[i_z,i_h,i_b,i_m] = 0
                            if par.do_marg_u:
                                inv_marg_u[i_z,i_h,i_b,i_m] = 0
                            continue
                        
                        c_low = np.fmin(m_after_mortgage/2,1e-8)
                        c_high = m_after_mortgage
                        c[i_z,i_h,i_b,i_m] = golden_section_search.optimizer(obj_keep,c_low,c_high,args=(h,m,b,inv_w[i_z,i_h,i_b],grid_a,d_ubar,alpha,rho,chi),tol=par.tol)

                        # c. optimal value
                        v = -obj_keep(c[i_z,i_h,i_b,i_m],h,m,b,inv_w[i_z,i_h,i_b],grid_a,d_ubar,alpha,rho,chi)
                        inv_v[i_z,i_h,i_b,i_m] = -1/v
                        if par.do_marg_u:
                            inv_marg_u[i_z,i_h,i_b,i_m] = 1/utility.marg_func_nopar(c[i_z,i_h,i_b,i_m],h,d_ubar,alpha,rho)

#######
# adj #
#######

@njit
def obj_adj(s,x,inv_v_keep,grid_h,grid_m,region,par):
    """ evaluate bellman equation """

    # a. durables
    h = s
  
    # b. h_plus
    h_plus = (1-par.delta)*h
    h_plus = np.fmin(h_plus,par.h_max)

    # c. cash-on-hand after adjustment cost
    if region == 0:
        q = par.q1
    else:
        q = par.q2
    cost = par.zeta*q*(h + h_plus)
    m = x-cost
    
    # d. value-of-choice
    return -linear_interp.interp_2d(grid_h,grid_m,inv_v_keep,h,m)  # we are minimizing



@njit(parallel=True)
def solve_adj(t,sol,par):
    """solve bellman equation for adjusters using nvfi with region dimension"""

    # Loop over both regions
    for region in range(2):

        # unpack output
        inv_v = sol.inv_v_adj[region,t]
        inv_marg_u = sol.inv_marg_u_adj[region,t]
        s = sol.s_adj[region,t]
        c = sol.c_adj[region,t]

        # unpack input
        inv_v_keep = sol.inv_v_keep[region,t]
        c_keep = sol.c_keep[region,t]
        grid_h = par.grid_h
        grid_m = par.grid_m
        d_ubar = par.d_ubar
        alpha = par.alpha
        rho = par.rho

        # loop over outer states z and h (as opposed to Druedahl 2020, here I also need to loop over h since it enters adjustment cost)
        for i_z in prange(par.Nz):
            for i_h in range(par.Nh):
                
                # loop over x state
                for i_x in range(par.Nx):

                    # a. cash-on-hand
                    x = par.grid_x[i_x]

                    if i_x == 0:
                        s[i_z,i_h,i_x] = 0
                        c[i_z,i_h,i_x] = 0
                        inv_v[i_z,i_h,i_x] = 0
                        if par.do_marg_u:
                            inv_marg_u[i_z,i_h,i_x] = 0        
                        continue

                    # b. optimal choice
                    s_low = np.fmin(x/2,1e-8)
                    s_high = np.fmin(x,par.h_max)
                    s[i_z,i_h,i_x] = golden_section_search.optimizer(obj_adj,s_low,s_high,args=(x,inv_v_keep[i_z],grid_h,grid_m,region,par),tol=par.tol)

                    # c. compute cash-on-hand after adjustment cost
                    if region == 0:
                        q = par.q1
                    else:
                        q = par.q2
                    h_plus = (1-par.delta)*s[i_z,i_h,i_x]
                    h_plus = np.fmin(h_plus,par.h_max)
                    cost_adj = par.zeta*q*(s[i_z,i_h,i_x] + h_plus)
                    m = x - cost_adj

                    # d. check if can afford adjustment
                    if m <= 0:
                        s[i_z,i_h,i_x] = 0
                        c[i_z,i_h,i_x] = 0
                        inv_v[i_z,i_h,i_x] = 0
                        if par.do_marg_u:
                            inv_marg_u[i_z,i_h,i_x] = 0
                        continue

                    # e. optimal value
                    c[i_z,i_h,i_x] = linear_interp.interp_2d(par.grid_h,par.grid_m,c_keep[i_z],s[i_z,i_h,i_x],m)
                    inv_v[i_z,i_h,i_x] = -obj_adj(s[i_z,i_h,i_x],x,inv_v_keep[i_z],grid_h,grid_m,region,par)
                    if par.do_marg_u:
                        inv_marg_u[i_z,i_h,i_x] = 1/utility.marg_func_nopar(c[i_z,i_h,i_x],s[i_z,i_h,i_x],d_ubar,alpha,rho)






########
# move #
########


@njit
def obj_move(s,x,inv_v_keep,grid_h,grid_m,region,par):
    """ evaluate bellman equation """

    # a. durables
    h = s

    # b. h_plus
    h_plus = (1-par.delta)*h
    h_plus = np.fmin(h_plus,par.h_max)

    # c. cash-on-hand after moving cost
    if region == 0:
        q = par.q1
        p = par.q2
    else:
        q = par.q2
        p = par.q1
    cost = par.zeta*(q*(h) + p*(h_plus))
    m = x-cost
    
    # d. value-of-choice
    return -linear_interp.interp_2d(grid_h,grid_m,inv_v_keep,h,m)  # we are minimizing



@njit(parallel=True)
def solve_move(t,sol,par):
    """solve bellman equation for movers using nvfi with region dimension"""

    # Loop over both regions
    for region in range(2):

        # unpack output for moving FROM current region TO other region
        inv_v = sol.inv_v_move[region,t]
        inv_marg_u = sol.inv_marg_u_move[region,t]
        s = sol.s_move[region,t]
        c = sol.c_move[region,t]

        # unpack input from OTHER region (where we're moving to)
        other_region = 1 - region
        inv_v_keep_other = sol.inv_v_keep[other_region,t]
        c_keep_other = sol.c_keep[other_region,t]
        grid_h = par.grid_h
        grid_m = par.grid_m
        d_ubar = par.d_ubar
        alpha = par.alpha
        rho = par.rho

        # loop over outer states
        for i_z in prange(par.Nz):
            for i_h in range(par.Nh):
                
                # loop over x state
                for i_x in range(par.Nx):

                    # a. cash-on-hand
                    x = par.grid_x[i_x]

                    if x <= 0:
                        s[i_z,i_h,i_x] = 0
                        c[i_z,i_h,i_x] = 0
                        inv_v[i_z,i_h,i_x] = 0
                        if par.do_marg_u:
                            inv_marg_u[i_z,i_h,i_x] = 0        
                        continue

                    # b. optimal choice
                    s_low = np.fmin(x/2,1e-8)
                    s_high = np.fmin(x,par.h_max)
                    s[i_z,i_h,i_x] = golden_section_search.optimizer(obj_move,s_low,s_high,args=(x,inv_v_keep_other[i_z],grid_h,grid_m,region,par),tol=par.tol)

                    # c. compute cash-on-hand after moving cost
                    if region == 0:
                        q = par.q1
                        p = par.q2
                    else:
                        q = par.q2
                        p = par.q1
                    h_plus = (1-par.delta)*s[i_z,i_h,i_x]
                    h_plus = np.fmin(h_plus,par.h_max)
                    cost_move = par.zeta*(q*par.grid_h[i_h] + p*h_plus)
                    m = x - cost_move

                    # d. check if can afford move
                    if m <= 0:
                        s[i_z,i_h,i_x] = 0
                        c[i_z,i_h,i_x] = 0
                        inv_v[i_z,i_h,i_x] = 0
                        if par.do_marg_u:
                            inv_marg_u[i_z,i_h,i_x] = 0
                        continue

                    # e. optimal value
                    c[i_z,i_h,i_x] = linear_interp.interp_2d(par.grid_h,par.grid_m,c_keep_other[i_z],s[i_z,i_h,i_x],m)
                    inv_v[i_z,i_h,i_x] = -obj_move(s[i_z,i_h,i_x],x,inv_v_keep_other[i_z],grid_h,grid_m,region,par)
                    if par.do_marg_u:
                        inv_marg_u[i_z,i_h,i_x] = 1/utility.marg_func_nopar(c[i_z,i_h,i_x],s[i_z,i_h,i_x],d_ubar,alpha,rho)