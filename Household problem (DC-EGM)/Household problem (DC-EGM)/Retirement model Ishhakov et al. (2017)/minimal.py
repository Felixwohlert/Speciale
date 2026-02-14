import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

# Parameters
EXPN = 10        # Number of quadrature points
MMAX = 10        # Maximum wealth
NM = 100         # Number of grid points
TBAR = 25        # Number of time periods
SIGMA = 0.25     # Std dev of log-normal shock
Y = 1.0          # Wage income
R = 0.05         # Interest rate
DF = 0.95        # Discount factor

# ---- Quadrature (simple equal-weight approximation on [0,1]) ----
# Equivalent to quadpoints(EXPN,0,1)
quadp = np.linspace(0.5/EXPN, 1 - 0.5/EXPN, EXPN)
quadw = np.ones(EXPN) / EXPN

# Transform to standard normal points
quadstnorm = norm.ppf(quadp)

# Post-decision grid on savings
savingsgrid = np.linspace(0, MMAX, NM)

# Policy storage (list of dictionaries)
policy = [{} for _ in range(TBAR)]

# Terminal period
policy[TBAR-1]['w'] = np.array([0, MMAX])
policy[TBAR-1]['c'] = np.array([0, MMAX])

# Backward induction
for it in range(TBAR-2, -1, -1):

    # Next period wealth for all savings and shocks
    w1 = Y + np.exp(np.outer(quadstnorm * SIGMA, 
                             np.ones(NM))) * (1 + R) * savingsgrid

    # Interpolate next-period consumption
    c1 = np.interp(w1,
                   policy[it+1]['w'],
                   policy[it+1]['c'])

    # RHS of Euler equation (log utility => u'(c)=1/c)
    rhs = quadw @ (1.0 / c1)

    # Current consumption policy
    c_current = 1.0 / (DF * (1 + R) * rhs)

    # Add borrowing constraint point
    policy[it]['c'] = np.concatenate(([0], c_current))
    policy[it]['w'] = np.concatenate(([0], savingsgrid + c_current))

# ---- Plot policy functions ----
plt.figure()
for it in reversed(range(TBAR)):
    plt.plot(policy[it]['w'], policy[it]['c'])

plt.xlim(0, MMAX)
plt.xlabel('Wealth')
plt.ylabel('Optimal consumption')
plt.title('Optimal consumption rules by age')
plt.show()
