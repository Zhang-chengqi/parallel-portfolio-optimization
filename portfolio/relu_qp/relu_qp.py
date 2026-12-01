#!/usr/bin/env python3
"""ReLU-QP Jacobi variant: PyTorch ADMM with Jacobi-preconditioned PCG.

This is a local Jacobi-preconditioned ADMM baseline derived from the ReLU-QP
paper's projection structure. It does not implement the paper's trained,
weight-shared network.
"""

import torch
import numpy as np
import time


def _sparse_to_torch(csc_mat, device):
    coo = csc_mat.tocoo()
    idx = torch.as_tensor(np.stack((coo.row, coo.col)), dtype=torch.long, device=device)
    val = torch.FloatTensor(coo.data).to(device)
    return torch.sparse_coo_tensor(idx, val, coo.shape)


def _compute_ata_diag(A_csc):
    ata = np.zeros(A_csc.shape[1], dtype=np.float32)
    for j in range(A_csc.shape[1]):
        for k in range(A_csc.indptr[j], A_csc.indptr[j + 1]):
            v = A_csc.data[k]
            ata[j] += v * v
    return ata


class ReLUQPSolver:
    def __init__(self, P_csc, q_np, A_csc, l_np, u_np, sigma=0.1, rho=0.1, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.n = P_csc.shape[1]
        self.m = A_csc.shape[0]

        self.P = _sparse_to_torch(P_csc.tocsc(), self.device)
        self.A = _sparse_to_torch(A_csc.tocsc(), self.device)
        At_csc = A_csc.transpose().tocsc()
        self.At = _sparse_to_torch(At_csc, self.device)

        self.q = torch.tensor(q_np, dtype=torch.float32, device=self.device)
        self.l = torch.tensor(l_np, dtype=torch.float32, device=self.device)
        self.u = torch.tensor(u_np, dtype=torch.float32, device=self.device)

        self.sigma = sigma
        self.rho = rho

        self._build_preconditioner(P_csc, A_csc, sigma, rho)

    def _build_preconditioner(self, P_csc, A_csc, sigma, rho):
        P_diag = P_csc.diagonal().astype(np.float32)
        ata_diag = _compute_ata_diag(A_csc)
        precond = sigma + P_diag + rho * ata_diag
        precond = np.maximum(precond, 1e-8)
        self.precond_inv = torch.tensor(1.0 / precond, dtype=torch.float32, device=self.device)

    def _spmv(self, M, x):
        return torch.sparse.mm(M, x.unsqueeze(1)).squeeze(1)

    def _pcg(self, rhs, sigma, rho, max_iter=20, tol=1e-6):
        n = self.n
        x = torch.zeros(n, device=self.device, dtype=torch.float32)
        r = rhs.clone()
        y = self.precond_inv * r
        p = y.clone()
        rTy = torch.dot(r, y)
        rhs_norm = rhs.norm() + 1e-10

        for _ in range(max_iter):
            Kp = (self._spmv(self.P, p) + sigma * p
                  + rho * self._spmv(self.At, self._spmv(self.A, p)))
            pKp = torch.dot(p, Kp)
            if pKp <= 0:
                break
            alpha = rTy / pKp
            x = x + alpha * p
            r = r - alpha * Kp

            if r.norm() < tol * rhs_norm:
                break

            y = self.precond_inv * r
            rTy_new = torch.dot(r, y)
            beta = rTy_new / rTy
            p = y + beta * p
            rTy = rTy_new

        return x

    def solve(self, max_iter=20000, tol=1e-3):
        n, m = self.n, self.m
        q, l, u = self.q, self.l, self.u
        A, At = self.A, self.At
        sigma, rho = self.sigma, self.rho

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

            z_new = torch.clamp(Ax + y / rho, l, u)
            y_new = y + rho * (Ax - z_new)
            primal_res = torch.norm(Ax - z_new, p=float('inf'))
            dual_res = torch.norm(
                self._spmv(self.P, x_new) + q + self._spmv(At, y_new),
                p=float('inf'),
            )
            self.last_primal_res = float(primal_res.item())
            self.last_dual_res = float(dual_res.item())

            if primal_res < tol and dual_res < tol:
                self.converged = True
                return x_new, k + 1

            x, z, y = x_new, z_new, y_new

        return x, max_iter


def solve_relu_qp(prob, max_iter=20000, device='cuda', rho=0.1, sigma=0.1):
    t0 = time.perf_counter()
    solver = ReLUQPSolver(prob["P"], prob["q"], prob["A"], prob["l"], prob["u"],
                          sigma=sigma, rho=rho, device=device)
    t_setup = time.perf_counter()
    x, iters = solver.solve(max_iter=max_iter, tol=1e-3)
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
