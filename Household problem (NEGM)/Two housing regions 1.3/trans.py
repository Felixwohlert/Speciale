import numpy as np
from numba import njit

@njit(fastmath=True)
def z_plus_func(z,psi,par):
    z_plus = z*psi
    z_plus = np.fmax(z_plus,par.z_min) # lower bound
    z_plus = np.fmin(z_plus,par.z_max) # upper bound
    return z_plus

@njit(fastmath=True)
def h_plus_func(s,par):
    h_plus = (1-par.delta)*s
    h_plus = np.fmin(h_plus,par.h_max) # upper bound
    return h_plus

@njit(fastmath=True)
def h_plus_func_region(s,region,par):
    """Region-specific depreciation (region=0 for region 1, region=1 for region 2)"""
    if region == 0:
        delta = par.delta1
    else:
        delta = par.delta2
    h_plus = (1-delta)*s
    h_plus = np.fmin(h_plus,par.h_max) # upper bound
    return h_plus

@njit(fastmath=True)
def m_plus_func(a,z_plus,xi_plus,par):
    y_plus = z_plus*xi_plus
    m_plus = par.R*a+ y_plus
    return m_plus

@njit(fastmath=True)
def x_plus_func(m_plus,h_plus,par):
    return m_plus + (1-par.tau)*h_plus

@njit(fastmath=True)
def x_plus_func_region(m_plus,h,h_plus,region,par):
    """Region-specific adjustment cost (region=0 for region 1, region=1 for region 2)"""
    if region == 0:
        tau = par.tau1
    else:
        tau = par.tau2
    return m_plus + (1-tau)*(h + h_plus)