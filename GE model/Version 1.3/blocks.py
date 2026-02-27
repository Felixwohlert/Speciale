import numpy as np
import numba as nb

from GEModelTools import lag, lead

# lags and leads of unknowns and shocks
# K_lag = lag(ini.K,K) # copy, same as [ini.K,K[0],K[1],...,K[-2]]
# K_lead = lead(K,ss.K) # copy, same as [K[1],K[1],...,K[-1],ss.K]

# @nb.njit
# def lag(inivalue,pathvalue):

#     output = np.empty_like(pathvalue)
#     output[0,:] = inivalue
#     output[1:,:] = pathvalue[:-1,:]
#     return output

# @nb.njit
# def lead(pathvalue,ssvalue):

#     output = np.empty_like(pathvalue)
#     output[:-1,:] = pathvalue[1:,:]
#     output[-1,:] = ssvalue
#     return output


@nb.njit # required decorator for numba
def production_firm(par,ini,ss,Gamma,K_tilde,L_tilde,rK,w, Y):

    # par: parameters
    # ini: initial state (e.g. ss)
    # ss: steady state (at end)
    # *: input (Gamma,K,L) and output (rk,w,Y) variables (order does not matter)

    # a. implied prices (remember K and L are inputs)
    rK[:] = par.alpha*Gamma*(K_tilde/L_tilde)**(par.alpha-1.0)
    w[:] = (1.0-par.alpha)*Gamma*(K_tilde/L_tilde)**par.alpha
    
    # b. production and investment
    Y[:] = Gamma*K_tilde**(par.alpha)*L_tilde**(1-par.alpha)


@nb.njit
def construction_firm(par,ini,ss,Gamma, K_u, L_u, K_r, L_r, rK,w,q_u, q_r, IH_u, IH_r):

    # par: parameters
    # ini: initial state (e.g. ss)
    # ss: steady state (at end)
    # *: input (Gamma,K,L) and output (rk,w,Y) variables (order does not matter)

    # a. implied housing prices
    q_u[:] = ((par.IH_u*(rK/par.mu_1)**(par.mu_1/(1-par.mu_1-par.mu_2)))*((w/par.mu_2)**(par.mu_2/(1-par.mu_1-par.mu_2)))*par.X_u)**((1-par.mu_1-par.mu_2)/(par.mu_1+par.mu_2))
    q_r[:] = ((par.IH_r*(rK/par.mu_1)**(par.mu_1/(1-par.mu_1-par.mu_2)))*((w/par.mu_2)**(par.mu_2/(1-par.mu_1-par.mu_2)))*par.X_r)**((1-par.mu_1-par.mu_2)/(par.mu_1+par.mu_2))

    # b. production of housing investment
    IH_u[:] = Gamma*K_u**(par.mu_1)*L_u**(par.mu_2)*par.X_u**(1.0-par.mu_1-par.mu_2)
    IH_r[:] = Gamma*K_r**(par.mu_1)*L_r**(par.mu_2)*par.X_r**(1.0-par.mu_1-par.mu_2)

    # c. prices of housing investment (imposing zero profits):
    q_u[:] = (rK[:]*K_u + w[:]*L_u)/IH_u[:]
    q_r[:] = (rK[:]*K_r + w[:]*L_r)/IH_r[:] #tjek at man må stille det op på den måde^

    K_u[:] = q_u[:]*par.mu_1*(IH_u[:]/rK[:])
    K_r[:] = q_r[:]*par.mu_1*(IH_r[:]/rK[:])
    L_u[:] = q_u[:]*par.mu_2*(IH_u[:]/w[:])
    L_r[:] = q_r[:]*par.mu_2*(IH_r[:]/w[:])

@nb.njit
def mutual_fund(par,ini,ss,K,rK,A,r):

    # a. total assets
    A[:] = K

    # b. return
    r[:] = rK-par.delta


@nb.njit
def market_clearing(par,ini,ss,
                    A,A_hh,K,Y,C_hh, # inputs
                    K_tilde, K_u, K_r, L_tilde, L_u, L_r,
                    I,clearing_A,clearing_L,clearing_Y, clearing_K, clearing_H_u, clearing_H_r, # outputs
                    IH_u, IH_r, H_u, H_r, H_u_hh, H_r_hh):

    clearing_A[:] = A-A_hh
    clearing_K[:] = K - K_tilde - K_u - K_r
    clearing_L[:] = 1.0 - L_tilde - L_u - L_r
    clearing_H_u[:] = H_u - H_u_hh
    clearing_H_r[:] = H_r - H_r_hh
    I[:] = K-(1.0-par.delta)*lag(ini.K,K)
    IH_u[:] = H_u - (1.0 - par.delta)*lag(ini.H_u,H_u)
    IH_r[:] = H_r - (1.0 - par.delta)*lag(ini.H_r,H_r)
    clearing_Y[:] = Y-C_hh-I