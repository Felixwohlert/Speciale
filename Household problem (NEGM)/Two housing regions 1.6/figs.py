import numpy as np

import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D
colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
plt.rcParams.update({"axes.grid" : True, "grid.color": "black", "grid.alpha":"0.25", "grid.linestyle": "--"})
plt.rcParams.update({'font.size': 14})
import ipywidgets as widgets

from consav import linear_interp

# local modules
import utility

######################
# decision functions #
######################

def _decision_functions(model,t,i_z,i_h,name):

    if name == 'discrete':
        _discrete(model,t,i_z,i_h)
    elif name == 'adj':
        _adj(model,t,i_z,i_h)
    elif name == 'keep':
        _keep(model,t,i_z)
    elif name == 'post_decision' and t <= model.par.T-2:
        _w(model,t,i_z)        

def decision_functions(model):
    widgets.interact(_decision_functions,
        model=widgets.fixed(model),
        t=widgets.Dropdown(description='t', 
            options=list(range(model.par.T)), value=0),
        i_z=widgets.Dropdown(description='iz', 
            options=list(range(model.par.Nz)), value=np.int_(model.par.Nz/2)),
        i_h=widgets.Dropdown(description='ih', 
            options=list(range(model.par.Nh)), value=np.int_(model.par.Nh/2)),
        name=widgets.Dropdown(description='name', 
            options=['discrete','adj','keep','post_decision'], value='discrete')
        )

def _discrete(model,t,i_z,i_h):

    par = model.par

    # a. figure with 2 subplots (one per region)
    fig = plt.figure(figsize=(14,6))
    
    for region in range(2):
        ax = fig.add_subplot(1,2,region+1)
        
        # b. interpolation - for given current housing i_h
        h_grid, m_grid = np.meshgrid(par.grid_h,par.grid_m,indexing='ij')
        x = m_grid + (1-par.zeta)*par.grid_h[i_h]
        
        inv_v_adj = np.zeros(x.size)
        linear_interp.interp_1d_vec(par.grid_x,model.sol.inv_v_adj[region,t,i_z,i_h,:],x.ravel(),inv_v_adj)
        inv_v_adj = inv_v_adj.reshape(x.shape)

        # c. best discrete choice
        I = inv_v_adj > model.sol.inv_v_keep[region,t,i_z,:,:]

        x_adjust = m_grid[I].ravel()
        y_adjust = h_grid[I].ravel()
        ax.scatter(x_adjust,y_adjust,s=2,label='adjust')
        
        x_keep = m_grid[~I].ravel()
        y_keep = h_grid[~I].ravel()
        ax.scatter(x_keep,y_keep,s=2,label='keep')
            
        ax.set_title(f'region {region}: optimal discrete choice ($t = {t}$, $z = {par.grid_z[i_z]:.2f}$, $h_{{current}} = {par.grid_h[i_h]:.2f}$)',pad=10)

        legend = ax.legend(loc='upper center', shadow=True)
        frame = legend.get_frame()
        frame.set_facecolor('0.90')

        # d. details
        ax.grid(True)
        ax.set_xlabel('$m_t$')
        ax.set_xlim([par.grid_m[0],par.grid_m[-1]])
        ax.set_ylabel('$h_t$')
        ax.set_ylim([par.grid_h[0],par.grid_h[-1]])
    
    plt.show()

def _adj(model,t,i_z,i_h):

    # a. unpack
    par = model.par
    sol = model.sol

    # b. figure with 2 columns (one per region)
    fig = plt.figure(figsize=(14,6))
    
    for region in range(2):
        # c. plot consumption
        ax_b = fig.add_subplot(2,2,region*2+1)
        ax_b.plot(par.grid_x,sol.s_adj[region,t,i_z,i_h,:],lw=2)
        ax_b.set_title(f'region {region}: $s^{{adj}}$ ($t = {t}$, $z = {par.grid_z[i_z]:.2f}$, $h_{{current}} = {par.grid_h[i_h]:.2f}$)',pad=10)
        ax_b.grid(True)
        ax_b.set_xlabel('$x_t$')
        ax_b.set_xlim([par.grid_x[0],par.grid_x[-1]])

        # d. plot value function
        ax_v = fig.add_subplot(2,2,region*2+2)
        ax_v.plot(par.grid_x,sol.inv_v_adj[region,t,i_z,i_h,:],lw=2)
        ax_v.set_title(f'region {region}: neg. inverse $v^{{adj}}$ ($t = {t}$, $z = {par.grid_z[i_z]:.2f}$, $h_{{current}} = {par.grid_h[i_h]:.2f}$)',pad=10)
        ax_v.grid(True)
        ax_v.set_xlabel('$x_t$')
        ax_v.set_xlim([par.grid_x[0],par.grid_x[-1]])

    plt.show()

def _w(model,t,i_z):

    # a. unpack
    par = model.par
    sol = model.sol

    # b. figure with 2 subplots (one per region)
    fig = plt.figure(figsize=(14,6))
    
    for region in range(2):
        ax = fig.add_subplot(1,2,region+1,projection='3d')

        h,a = np.meshgrid(par.grid_h, par.grid_a,indexing='ij')

        # c. plot consumption
        ax.plot_surface(h,a,sol.inv_w[region,t,i_z,:,:],cmap=cm.viridis,edgecolor='none')
        ax.set_title(f'region {region}: neg. inverse $w$ ($t = {t}$, $z = {par.grid_z[i_z]:.2f}$)',pad=10)

        # d. details
        ax.grid(True)
        ax.set_xlabel('$h_t$')
        ax.set_xlim([par.grid_h[0],par.grid_h[-1]])
        ax.set_ylabel('$a_t$')
        ax.set_ylim([par.grid_a[0],par.grid_a[-1]])
        ax.invert_xaxis()

    plt.show()

def _keep(model,t,i_z):

    # unpack
    par = model.par
    sol = model.sol

    # b. figure with 2 columns (one per region)
    fig = plt.figure(figsize=(14,6))
    
    for region in range(2):
        h,m = np.meshgrid(par.grid_h, par.grid_m,indexing='ij')

        # c. plot consumption
        ax_c = fig.add_subplot(2,2,region*2+1,projection='3d')
        ax_c.plot_surface(h,m,sol.c_keep[region,t,i_z,:,:],cmap=cm.viridis,edgecolor='none')
        ax_c.set_title(f'region {region}: $c^{{keep}}$ ($t = {t}$, $z = {par.grid_z[i_z]:.2f}$)',pad=10)
        ax_c.grid(True)
        ax_c.set_xlabel('$h_t$')
        ax_c.set_xlim([par.grid_h[0],par.grid_h[-1]])
        ax_c.set_ylabel('$m_t$')
        ax_c.set_ylim([par.grid_m[0],par.grid_m[-1]])
        ax_c.invert_xaxis()

        # d. plot value function
        ax_v = fig.add_subplot(2,2,region*2+2,projection='3d')
        ax_v.plot_surface(h,m,sol.inv_v_keep[region,t,i_z,:,:],cmap=cm.viridis,edgecolor='none')
        ax_v.set_title(f'region {region}: neg. inverse $v^{{keep}}$ ($t = {t}$, $z = {par.grid_z[i_z]:.2f}$)',pad=10)
        ax_v.grid(True)
        ax_v.set_xlabel('$h_t$')
        ax_v.set_xlim([par.grid_h[0],par.grid_h[-1]])
        ax_v.set_ylabel('$m_t$')
        ax_v.set_ylim([par.grid_m[0],par.grid_m[-1]])
        ax_v.invert_xaxis()

    plt.show()

#######
# egm #
#######

def egm(model):
    widgets.interact(_egm,
        model=widgets.fixed(model),
        region=widgets.Dropdown(description='region', options=[0,1], value=0),
        t=widgets.Dropdown(description='t', 
            options=list(range(model.par.T-1)), value=0),
        i_z=widgets.Dropdown(description='iz', 
            options=list(range(model.par.Nz)), value=np.int(model.par.Nz/2)),
        i_h=widgets.Dropdown(description='ih', 
            options=list(range(model.par.Nh)), value=np.int(model.par.Nh/2))
        )

def _egm(model,t,i_z,i_h,region=0):

    # a. unpack
    par = model.par
    sol = model.sol

    # b. figure
    fig = plt.figure(figsize=(12,6))
    ax_c = fig.add_subplot(1,2,1)
    ax_v = fig.add_subplot(1,2,2)
    
    # c. plot before
    c_vec = sol.q_c[region,t,i_z,i_h]
    m_vec = sol.q_m[region,t,i_z,i_h]
    ax_c.plot(m_vec,c_vec,'o',MarkerSize=0.5,label='before')
    ax_c.set_title(f'$c$ ($t = {t}$, $z = {par.grid_z[i_z]:.2f}$, $h = {par.grid_h[i_h]:.2f}$)',pad=10)

    inv_v_vec = np.zeros(par.Na)
    for i_a in range(par.Na):
        inv_v_vec[i_a] = utility.func(c_vec[i_a],par.grid_h[i_h],par) + (-1/sol.inv_w[region,t,i_z,i_h,i_a])
    inv_v_vec = -1.0/inv_v_vec

    ax_v.plot(m_vec,inv_v_vec,'o',MarkerSize=0.5,label='before')
    ax_v.set_title(f'neg. inverse $v$ ($t = {t}$, $z = {par.grid_z[i_z]:.2f}$, $h = {par.grid_h[i_h]:.2f}$)',pad=10)

    # d. plot after
    c_vec = sol.c_keep[region,t,i_z,i_h,:]
    ax_c.plot(par.grid_m,c_vec,'o',MarkerSize=0.5,label='after')
    
    inv_v_vec = sol.inv_v_keep[region,t,i_z,i_h,:]
    ax_v.plot(par.grid_m,inv_v_vec,'o',MarkerSize=0.5,label='after')

    # e. details
    ax_c.legend()
    ax_c.set_ylabel('$c_t$')
    ax_c.set_ylim([c_vec[0],c_vec[-1]])
    ax_v.set_ylim([inv_v_vec[0],inv_v_vec[-1]])
    for ax in [ax_c,ax_v]:
        ax.grid(True)
        ax.set_xlabel('$m_t$')
        ax.set_xlim([par.grid_m[0],par.grid_m[-1]])

    plt.show()

#############
# lifecycle #
#############

def lifecycle(model):

    # a. unpack
    par = model.par
    sim = model.sim

    # b. figure
    fig = plt.figure(figsize=(12,16))

    simvarlist = [('z','$z_t$'),
                  ('h','$h_t$'),
                  ('m','$m_t$'),
                  ('c','$c_t$'),
                  ('a','$a_t$')]

    age = np.arange(par.T)
    
    # Plot continuous variables
    for i,(simvar,simvarlatex) in enumerate(simvarlist):

        ax = fig.add_subplot(4,2,i+1)

        simdata = getattr(sim,simvar)[:par.T,:]

        if simvar == 'h':
            region_data = sim.region[:par.T,:]
            h_region0 = np.where(region_data == 0, simdata, np.nan)
            h_region1 = np.where(region_data == 1, simdata, np.nan)

            ax.plot(age,np.nanmean(h_region0,axis=1),lw=2,label='region 0')
            ax.plot(age,np.nanmean(h_region1,axis=1),lw=2,label='region 1')
            ax.legend()
        else:
            ax.plot(age,np.mean(simdata,axis=1),lw=2)
            ax.plot(age,np.percentile(simdata,25,axis=1),
                ls='--',lw=1,color='black')
            ax.plot(age,np.percentile(simdata,75,axis=1),
                ls='--',lw=1,color='black')

        ax.set_title(simvarlatex)
        if par.T > 10:
            ax.xaxis.set_ticks(age[::5])
        else:
            ax.xaxis.set_ticks(age)

        ax.grid(True)
        if i >= len(simvarlist)-2:
            ax.set_xlabel('age')

    # Plot discrete choice shares
    ax = fig.add_subplot(4,2,6)
    discrete_data = sim.discrete[:par.T,:]
    keeper_share = np.mean(discrete_data == 0, axis=1)
    adjuster_share = np.mean(discrete_data == 1, axis=1)
    mover_share = np.mean(discrete_data == 2, axis=1)
    
    ax.plot(age, keeper_share, lw=2, label='keep')
    ax.plot(age, adjuster_share, lw=2, label='adjust')
    ax.plot(age, mover_share, lw=2, label='move')
    ax.set_title('choice shares')
    ax.legend()
    if par.T > 10:
        ax.xaxis.set_ticks(age[::5])
    else:
        ax.xaxis.set_ticks(age)
    ax.grid(True)
    ax.set_xlabel('age')
    ax.set_ylim([0, 1])

    plt.tight_layout()
    plt.show()

def lifecycle_compare(model1,latex1,model2,latex2,do_euler_errors=False):

    # a. unpack
    par = model1.par
    sim1 = model1.sim
    sim2 = model2.sim

    # b. figure
    fig = plt.figure(figsize=(12,16))

    simvarlist = [('z','$z_t$',None),
                ('h','$h_t$',None),
                ('m','$m_t$',None),
                ('c','$c_t$',None),
                ('s','$s_t$',None),
                ('a','$a_t$',None),
                ('discrete','adjuster share',None)]
            
    if do_euler_errors:
        simvarlist.append(('euler_error_rel','avg. euler error',None))

    age = np.arange(par.T)
    for i,(simvar,simvarlatex,j) in enumerate(simvarlist):

        ax = fig.add_subplot(4,2,i+1)

        if simvar == 'euler_error_rel':

            simdata = getattr(sim1,simvar)[:par.T-1,:]
            ax.plot(age[:-1],np.nanmean(simdata,axis=1),lw=2,label=latex1)

            simdata = getattr(sim2,simvar)[:par.T-1,:]
            ax.plot(age[:-1],np.nanmean(simdata,axis=1),lw=2,label=latex2)

        else:

            simdata = getattr(sim1,simvar)[:par.T,:]
            ax.plot(age,np.mean(simdata,axis=1),lw=2,label=latex1)

            simdata = getattr(sim2,simvar)[:par.T,:]
            ax.plot(age,np.mean(simdata,axis=1),lw=2,label=latex2)

        ax.set_title(simvarlatex)
        if par.T > 10:
            ax.xaxis.set_ticks(age[::5])
        else:
            ax.xaxis.set_ticks(age)

        ax.grid(True)
        if simvar in ['discrete','euler_error_rel']:
            ax.set_xlabel('age')
    
        ax.legend()
        
    plt.show()