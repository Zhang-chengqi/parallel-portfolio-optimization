#!/usr/bin/env python3
"""PyADMM: Pure PyTorch ADMM+PCG solver (same algorithm as cuOSQP)."""

import torch
import time
import numpy as np


class PyADMM:
    def __init__(self, P_csc, q_np, A_csc, l_np, u_np, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.n = P_csc.shape[1]; self.m = A_csc.shape[0]
        coo = P_csc.tocoo()
        self.P = torch.sparse_coo_tensor(
            torch.as_tensor(np.stack((coo.row, coo.col)),
                            dtype=torch.long, device=self.device),
            torch.FloatTensor(coo.data).to(self.device), coo.shape)
        At_csc = A_csc.transpose().tocsc()
        coo = A_csc.tocoo()
        self.A = torch.sparse_coo_tensor(
            torch.as_tensor(np.stack((coo.row, coo.col)),
                            dtype=torch.long, device=self.device),
            torch.FloatTensor(coo.data).to(self.device), coo.shape)
        coo = At_csc.tocoo()
        self.At = torch.sparse_coo_tensor(
            torch.as_tensor(np.stack((coo.row, coo.col)),
                            dtype=torch.long, device=self.device),
            torch.FloatTensor(coo.data).to(self.device), coo.shape)
        self.q = torch.tensor(q_np, dtype=torch.float32, device=self.device)
        self.l = torch.tensor(l_np, dtype=torch.float32, device=self.device)
        self.u = torch.tensor(u_np, dtype=torch.float32, device=self.device)

    def _spmv(self, M, x):
        return torch.sparse.mm(M, x.unsqueeze(1)).squeeze(1)

    def _pcg(self, rhs, sigma, rho, max_iter=20, tol=1e-6):
        n = self.n; x = torch.zeros(n, device=self.device, dtype=torch.float32)
        P, A, At = self.P, self.A, self.At
        r = rhs - (self._spmv(P, x) + sigma * x + rho * self._spmv(At, self._spmv(A, x)))
        p = r.clone(); rsold = torch.dot(r, r); rhs_norm = rhs.norm() + 1e-8
        for _ in range(max_iter):
            Kp = self._spmv(P, p) + sigma * p + rho * self._spmv(At, self._spmv(A, p))
            alpha = rsold / (torch.dot(p, Kp) + 1e-12)
            x = x + alpha * p; r = r - alpha * Kp
            rsnew = torch.dot(r, r)
            if torch.sqrt(rsnew) < tol * rhs_norm: break
            p = r + (rsnew / (rsold + 1e-12)) * p; rsold = rsnew
        return x

    def solve(self, max_iter=20000, rho=0.1, sigma=0.1, tol=1e-3):
        n, m, q, l, u = self.n, self.m, self.q, self.l, self.u
        A, At = self.A, self.At
        x = torch.zeros(n, device=self.device, dtype=torch.float32)
        z = torch.zeros(m, device=self.device, dtype=torch.float32)
        y = torch.zeros(m, device=self.device, dtype=torch.float32)
        self.converged = False
        self.last_primal_res = float("inf")
        self.last_dual_res = float("inf")
        for k in range(max_iter):
            rhs = sigma * x - q + self._spmv(At, rho * z - y)
            x_new = self._pcg(rhs, sigma, rho)
            Ax = self._spmv(A, x_new)
            z = torch.clamp(Ax + y / rho, l, u)
            y = y + rho * (Ax - z)
            primal_res = torch.norm(Ax - z, p=float('inf'))
            dual_res = torch.norm(
                self._spmv(self.P, x_new) + q + self._spmv(At, y),
                p=float('inf'),
            )
            self.last_primal_res = float(primal_res.item())
            self.last_dual_res = float(dual_res.item())
            if primal_res < tol and dual_res < tol:
                x = x_new
                self.converged = True
                break
            x = x_new
        return x, k + 1


def solve_pytorch(prob, max_iter=20000, device='cuda', rho=0.1, sigma=0.1):
    t0 = time.perf_counter()
    solver = PyADMM(prob["P"], prob["q"], prob["A"], prob["l"], prob["u"], device=device)
    t_setup = time.perf_counter()
    x, iters = solver.solve(max_iter=max_iter, rho=rho, sigma=sigma)
    t_end = time.perf_counter()
    return {
        "status": "solved" if solver.converged else "max_iter",
        "iter": iters,
        "setup_s": t_setup - t0,
        "solve_s": t_end - t_setup,
        "solver_total_s": t_end - t0,
        "time_s": t_end - t0,
        "wall_s": t_end - t0,
        "primal_res": solver.last_primal_res,
        "dual_res": solver.last_dual_res,
        "x": x,
    }
