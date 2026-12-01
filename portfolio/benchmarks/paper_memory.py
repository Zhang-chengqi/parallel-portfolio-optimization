"""Linux application measurements for the learning report (MOSEK and GPU)."""
import argparse
import csv
import ctypes as ct
import json
import multiprocessing as mp
import os
import platform
import subprocess
import time
from pathlib import Path

from portfolio.benchmarks.paper_bench import make_problem, run_solver, sha, summarize_solution
from portfolio.benchmarks import full5_reference
from portfolio.solvers.cuosqp_solver import solve


class GPUProcess(ct.Structure):
    # NVML v1 ABI, available with the NVIDIA Linux display driver.
    _fields_ = [("pid", ct.c_uint), ("used_gpu_memory", ct.c_ulonglong)]


class DeviceMemory:
    def __init__(self, uuid):
        self.lib = ct.CDLL("libnvidia-ml.so.1")
        self.check(self.lib.nvmlInit_v2())
        self.handle = ct.c_void_p()
        self.check(self.lib.nvmlDeviceGetHandleByUUID(uuid.encode(), ct.byref(self.handle)))

    @staticmethod
    def check(code):
        if code:
            raise RuntimeError(f"NVML returned {code}")

    def sample(self, pids):
        count = ct.c_uint(16)
        while True:
            processes = (GPUProcess * count.value)()
            code = self.lib.nvmlDeviceGetComputeRunningProcesses(self.handle, ct.byref(count), processes)
            if code != 7:  # NVML_ERROR_INSUFFICIENT_SIZE
                break
        self.check(code)
        return sum(p.used_gpu_memory for p in processes[:count.value] if p.pid in pids)


def worker(family, size, seed, method, pipe):
    problem = make_problem(family, size, seed)
    if method == "MOSEK":
        __import__("mosek")  # Load the Python interface before the timer starts.
    pipe.send("ready")
    pipe.recv()
    start = time.perf_counter()
    if method == "GPU64":
        os.environ["CUOSQP_MAX_ITER"] = "20000"
        result = solve(problem["P"], problem["q"], problem["A"], problem["l"], problem["u"],
                       precision="double", eps=1e-6, return_x=True)
    else:
        result = run_solver(problem, method)
    elapsed = time.perf_counter() - start
    metrics, status = summarize_solution(problem, result)
    pipe.send(dict(status=status, wall_s=elapsed, setup_s=result.get("setup_s"),
                   solve_s=result.get("solve_s"), **metrics))


def sample(family, size, seed, method, device):
    ctx = mp.get_context("spawn")
    receiver, sender = ctx.Pipe()
    process = ctx.Process(target=worker, args=(family, size, seed, method, sender))
    process.start()
    sender.close()
    if receiver.recv() != "ready":
        raise RuntimeError("worker failed during problem construction")
    root = Path("/proc") / str(process.pid)
    children_path = root / "task" / str(process.pid) / "children"
    peak_kib = peak_device = samples = 0
    receiver.send("start")
    while not receiver.poll():
        children = [int(value) for value in children_path.read_text().split()]
        pids = [process.pid, *children]
        # PSS apportions shared pages between the Python adapter and its native child.
        kib = 0
        for pid in pids:
            try:
                lines = (root.parent / str(pid) / "smaps_rollup").read_text().splitlines()
            except (ProcessLookupError, FileNotFoundError):
                continue
            kib += next((int(l.split()[1]) for l in lines if l.startswith("Pss:")), 0)
        peak_kib = max(peak_kib, kib)
        peak_device = max(peak_device, device.sample(pids))
        samples += 1
        time.sleep(0.005)
    row = receiver.recv()
    process.join()
    receiver.close()
    if process.exitcode or (method.startswith("GPU") and not peak_device):
        raise RuntimeError(f"Incomplete memory measurement for {method}")
    return dict(family=family, size=size, seed=seed, method=method, samples=samples,
                host_pss_mib=peak_kib / 1024, device_mib=peak_device / 2**20, **row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--gpu-uuid", required=True, help="Physical GPU UUID reported by nvidia-smi")
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_uuid
    device = DeviceMemory(args.gpu_uuid)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="") as stream:
        import mosek
        gpu_info = subprocess.check_output(["nvidia-smi", "-i", args.gpu_uuid,
                                            "--query-gpu=name,driver_version,memory.total",
                                            "--format=csv,noheader"], text=True).strip()
        metadata = dict(python=platform.python_version(), kernel=platform.release(), gpu=gpu_info,
                        mosek=".".join(map(str, mosek.Env.getversion())), seed=42, repeats=3,
                        gpu_tolerances={"GPU": 1e-3, "GPU64": 1e-6},
                        sampling_sleep_s=0.005, runner_sha256=sha(__file__),
                        reference_adapter_sha256=sha(full5_reference.__file__))
        args.output.with_name("application_environment.json").write_text(json.dumps(metadata, indent=2) + "\n")
        writer = None
        for family, size in (("Portfolio", 40), ("Full5", 20), ("Full5", 100)):
            for repeat in range(3):
                methods = ["MOSEK", "GPU64"]
                if family == "Portfolio":
                    methods.append("GPU")
                if repeat % 2:
                    methods.reverse()
                for method in methods:
                    row = sample(family, size, 42, method, device)
                    row["repeat"] = repeat + 1
                    if writer is None:
                        writer = csv.DictWriter(stream, list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    stream.flush()
                    print(f"{family} {size} {method}: {row['status']}", flush=True)
    device.check(device.lib.nvmlShutdown())


if __name__ == "__main__":
    main()

