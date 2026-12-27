import numpy as np
from naura_topopt.topology.mma import MMA


def test_mma_quadratic():
    # min 0.5*(x-0.7)^2  s.t. x<=0.6 ; expects x*=0.6
    n = 1
    mma = MMA(np.zeros(n), np.ones(n), move=0.5)
    x = np.array([0.2])
    for _ in range(20):
        f0 = 0.5*(x[0]-0.7)**2; df0 = np.array([x[0]-0.7])
        f1 = np.array([x[0]-0.6]); df1 = np.array([1.0])
        xn = mma.step(x, f0, df0, f1[0], df1)
        if np.max(np.abs(xn-x)) < 1e-8:
            break
        x = xn
    assert abs(x[0]-0.6) < 1e-3, x


def test_mma_infeasible_start_recovers():
    n = 1
    mma = MMA(np.zeros(n), np.ones(n), move=0.3)
    x = np.array([0.9])
    for _ in range(40):
        f0 = 0.5*(x[0]-0.3)**2; df0 = np.array([x[0]-0.3])
        f1 = x[0]-0.5; df1 = np.array([1.0])
        x = mma.step(x, f0, df0, f1, df1)
    assert x[0] <= 0.51
