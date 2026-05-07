"""
GPU occupier: hold a configurable amount of VRAM and keep average SM
utilization at a target level on each visible GPU.

Usage examples:
    # 8 GPUs, 40 GiB VRAM each, ~85% avg utilization
    python gpu_occupy.py --mem 40 --util 85

    # Only occupy GPUs 0,3,5 with per-GPU settings
    python gpu_occupy.py --gpus 0,3,5 --mem 30,40,40 --util 85,90,80

The utilization target is achieved with a time-sliced duty cycle: within each
`--period` window the process runs matmul kernels for `util%` of the time and
sleeps for the rest. Over a window of a few seconds `nvidia-smi` will report
the average close to the target.
"""

import argparse
import os
import signal
import sys
import time
import multiprocessing as mp

import torch


def parse_per_gpu(value: str, n: int, name: str, cast):
    parts = [p.strip() for p in value.split(",") if p.strip()]
    if len(parts) == 1:
        return [cast(parts[0])] * n
    if len(parts) != n:
        raise ValueError(
            f"--{name} expects 1 value or exactly {n} comma-separated values, got {len(parts)}"
        )
    return [cast(p) for p in parts]


def allocate_memory(device: torch.device, target_gib: float):
    """Allocate a single large float32 tensor close to `target_gib` GiB."""
    if target_gib <= 0:
        return None
    bytes_total = int(target_gib * (1024 ** 3))
    numel = bytes_total // 4  # float32
    try:
        buf = torch.empty(numel, dtype=torch.float32, device=device)
    except RuntimeError as e:
        # Fall back to a slightly smaller allocation if we overshot free VRAM.
        free, _ = torch.cuda.mem_get_info(device)
        safe = int(free * 0.95) // 4
        if safe <= 0:
            raise
        buf = torch.empty(safe, dtype=torch.float32, device=device)
        print(
            f"[gpu{device.index}] requested {target_gib:.1f} GiB but only "
            f"{free / 1024**3:.1f} GiB free; allocated {safe * 4 / 1024**3:.1f} GiB",
            flush=True,
        )
    buf.zero_()
    return buf


def worker(gpu_id: int, mem_gib: float, util_pct: float,
           matrix: int, period: float, stop_event):
    """Run on a single GPU: hold VRAM + duty-cycle compute."""
    # Pin this process to one physical GPU so torch sees it as cuda:0.
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    # Re-import-safe: torch is already imported, but CUDA context for this
    # process is created lazily on first call, which will respect the env var.
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    util_pct = max(0.0, min(100.0, util_pct))
    busy_frac = util_pct / 100.0

    # Reserve VRAM first so the compute buffers fit in the remainder.
    hold = allocate_memory(device, mem_gib)  # noqa: F841 -- kept alive

    # Compute buffers. Size chosen so one matmul takes on the order of
    # `period * busy_frac` seconds on an A100; adjustable via --matrix.
    n = matrix
    a = torch.randn((n, n), dtype=torch.float32, device=device)
    b = torch.randn((n, n), dtype=torch.float32, device=device)
    c = torch.empty((n, n), dtype=torch.float32, device=device)

    # Warm up + calibrate: measure time per matmul so we can size the busy
    # burst inside each period accurately.
    torch.matmul(a, b, out=c)
    torch.cuda.synchronize(device)

    t0 = time.perf_counter()
    iters = 5
    for _ in range(iters):
        torch.matmul(a, b, out=c)
    torch.cuda.synchronize(device)
    per_iter = (time.perf_counter() - t0) / iters

    print(
        f"[gpu{gpu_id}] ready: mem~{mem_gib:.1f} GiB, target util={util_pct:.0f}%, "
        f"matrix={n}, matmul={per_iter*1000:.1f} ms/iter, period={period:.2f}s",
        flush=True,
    )

    # Duty-cycle loop: each `period` seconds, run matmuls for busy_frac of
    # the time, then sleep for the rest.
    while not stop_event.is_set():
        cycle_start = time.perf_counter()
        busy_deadline = cycle_start + period * busy_frac

        if busy_frac > 0:
            while time.perf_counter() < busy_deadline:
                torch.matmul(a, b, out=c)
            torch.cuda.synchronize(device)

        # Sleep the remainder of the period.
        remaining = (cycle_start + period) - time.perf_counter()
        if remaining > 0:
            # Break sleep into small chunks so Ctrl-C is responsive.
            end = cycle_start + period
            while time.perf_counter() < end and not stop_event.is_set():
                time.sleep(min(0.05, end - time.perf_counter()))

    print(f"[gpu{gpu_id}] stopping", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpus", default=None,
                    help="Comma-separated GPU ids (default: all visible GPUs)")
    ap.add_argument("--mem", default="40",
                    help="VRAM per GPU in GiB; single value or per-GPU list (default: 40)")
    ap.add_argument("--util", default="85",
                    help="Target utilization %% per GPU; single value or per-GPU list (default: 85)")
    ap.add_argument("--matrix", type=int, default=8192,
                    help="Matmul size N (NxN fp32). Larger = fewer kernel launches (default: 8192)")
    ap.add_argument("--period", type=float, default=1.0,
                    help="Duty-cycle period in seconds (default: 1.0)")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        sys.exit("CUDA is not available in this environment.")

    if args.gpus is None:
        gpu_ids = list(range(torch.cuda.device_count()))
    else:
        gpu_ids = [int(x) for x in args.gpus.split(",") if x.strip()]
    n = len(gpu_ids)
    if n == 0:
        sys.exit("No GPUs selected.")

    mems = parse_per_gpu(args.mem, n, "mem", float)
    utils = parse_per_gpu(args.util, n, "util", float)

    print(f"Launching on GPUs: {gpu_ids}", flush=True)
    for g, m, u in zip(gpu_ids, mems, utils):
        print(f"  gpu{g}: mem={m:.1f} GiB, util={u:.0f}%", flush=True)

    ctx = mp.get_context("spawn")
    stop_event = ctx.Event()
    procs = []
    for g, m, u in zip(gpu_ids, mems, utils):
        p = ctx.Process(target=worker, args=(g, m, u, args.matrix, args.period, stop_event),
                        daemon=False)
        p.start()
        procs.append(p)

    def shutdown(signum, frame):
        print(f"\nReceived signal {signum}, stopping workers...", flush=True)
        stop_event.set()

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    try:
        for p in procs:
            p.join()
    finally:
        stop_event.set()
        for p in procs:
            if p.is_alive():
                p.terminate()
        for p in procs:
            p.join(timeout=5)


if __name__ == "__main__":
    main()
