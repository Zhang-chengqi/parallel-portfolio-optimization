"""Seven QP families from the OSQP benchmark generators.

The formulas and random draws follow osqp/osqp_benchmarks (Apache-2.0),
problem_classes at 5c79e870c4bd697383f66f5dff26aea29dc1ebfa.
"""
import numpy as np
import scipy.linalg as la
import scipy.sparse as sp

from portfolio.benchmarks.paper_bench import make_problem as existing_problem


FAMILIES = ("Control", "Equality", "Huber", "Lasso", "Portfolio", "Random", "SVM")


def make_problem(family, size, seed):
    if family in ("Portfolio", "Random"):
        return existing_problem(family, size, seed)
    np.random.seed(seed)
    n = int(size)
    if family == "Equality":
        m = n // 2
        G = sp.random(n, n, density=.15, data_rvs=np.random.randn, format="csc")
        P = G @ G.T + .01 * sp.eye(n)
        q = np.random.randn(n)
        A = sp.random(m, n, density=.15, data_rvs=np.random.randn, format="csc")
        low = A @ np.random.randn(n)
        high = low.copy()
    elif family == "Control":
        return control_problem(n)
    elif family == "Huber":
        m = 100 * n
        data = sp.random(m, n, density=.15, data_rvs=np.random.randn)
        truth = np.random.randn(n) / np.sqrt(n)
        inlier = (np.random.rand(m) < .95).astype(float)
        target = data @ truth + .5*np.random.randn(m)*inlier + 10*np.random.rand(m)*(1-inlier)
        I = sp.eye(m)
        P = sp.block_diag((sp.csc_matrix((n, n)), I, sp.csc_matrix((2*m, 2*m))))
        q = np.r_[np.zeros(n+m), np.ones(2*m)]
        A = sp.bmat([[data, -I, -I, I], [None, None, I, None], [None, None, None, I]])
        low = np.r_[target, np.zeros(2*m)]
        high = np.r_[target, np.full(2*m, np.inf)]
    elif family == "Lasso":
        m = 100 * n
        data = sp.random(m, n, density=.15, data_rvs=np.random.randn)
        truth = (np.random.rand(n) > .5).astype(float) * np.random.randn(n) / np.sqrt(n)
        target = data @ truth + np.random.randn(m)
        penalty = .2 * np.linalg.norm(data.T @ target, np.inf)
        I = sp.eye(n)
        empty = sp.csc_matrix((n, m))
        P = sp.block_diag((sp.csc_matrix((n, n)), 2*sp.eye(m), sp.csc_matrix((n, n))))
        q = np.r_[np.zeros(n+m), penalty*np.ones(n)]
        A = sp.bmat([[data, -sp.eye(m), sp.csc_matrix((m, n))],
                     [I, empty, -I], [I, empty, I]])
        low = np.r_[target, np.full(n, -np.inf), np.zeros(n)]
        high = np.r_[target, np.zeros(n), np.full(n, np.inf)]
    elif family == "SVM":
        m = 100 * n
        upper = sp.random(m//2, n, density=.15, data_rvs=np.random.randn)
        lower = sp.random(m//2, n, density=.15, data_rvs=np.random.randn)
        data = sp.vstack([upper/np.sqrt(n)+(upper != 0).astype(float)/n,
                          lower/np.sqrt(n)-(lower != 0).astype(float)/n])
        labels = np.r_[np.ones(m//2), -np.ones(m//2)]
        P = sp.block_diag((sp.eye(n), sp.csc_matrix((m, m))))
        q = np.r_[np.zeros(n), .5*np.ones(m)]
        A = sp.bmat([[sp.diags(labels) @ data, -sp.eye(m)],
                     [sp.csc_matrix((m, n)), sp.eye(m)]])
        low = np.r_[np.full(m, -np.inf), np.zeros(m)]
        high = np.r_[-np.ones(m), np.full(m, np.inf)]
    else:
        raise ValueError(f"Unknown benchmark family {family}")
    return standard_problem(P, q, A, low, high)


def standard_problem(P, q, A, low, high):
    P, A = P.tocsc(), A.tocsc()
    P.sort_indices()
    A.sort_indices()
    return dict(P=P, q=q, A=A, l=low, u=high, n=len(q), m=len(low))


def control_problem(n):
    inputs, horizon = n // 2, 10
    dynamics = sp.eye(n) + .1*sp.random(n, n, density=1., data_rvs=np.random.randn)
    values, vectors = np.linalg.eig(dynamics.todense())
    magnitudes = np.abs(values)
    for i in range(n):
        if magnitudes[i] >= .99:
            values[i] /= magnitudes[i] + .01
    dynamics = sp.csc_matrix((vectors @ np.diag(values) @ np.linalg.inv(vectors)).real)
    control = sp.random(n, inputs, density=1., data_rvs=np.random.randn)
    R = .1 * sp.eye(inputs)
    selected = np.random.rand(n) < .7
    Q = sp.diags(np.random.rand(n) * selected)
    terminal = la.solve_discrete_are(dynamics.toarray(), control.toarray(), Q.toarray(), R.toarray())
    terminal = sp.csc_matrix(terminal @ terminal.T)
    input_low = -np.random.rand(inputs)
    input_high = -input_low
    state_low = -1.-np.random.rand(n)
    state_high = -state_low
    initial = .5*state_low + np.random.rand(n)*(.5*state_high-.5*state_low)
    P = 2*sp.block_diag([sp.kron(sp.eye(horizon), Q), terminal, sp.kron(sp.eye(horizon), R)])
    q = np.zeros((horizon+1)*n+horizon*inputs)
    state_rows = sp.kron(sp.eye(horizon+1), -sp.eye(n)) + sp.kron(sp.eye(horizon+1, k=-1), dynamics)
    input_rows = sp.kron(sp.vstack([sp.csc_matrix((1, horizon)), sp.eye(horizon)]), control)
    equality = sp.hstack([state_rows, input_rows])
    A = sp.vstack([equality, sp.eye(len(q))])
    low = np.r_[-initial, np.zeros(horizon*n),
                np.tile(state_low, horizon+1), np.tile(input_low, horizon)]
    high = np.r_[-initial, np.zeros(horizon*n),
                 np.tile(state_high, horizon+1), np.tile(input_high, horizon)]
    return standard_problem(P, q, A, low, high)
