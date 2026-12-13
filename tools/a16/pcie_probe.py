#!/usr/bin/env python3
"""Measure the card-to-card links for a tensor split.  Python 3.6+, stdlib and the NVIDIA driver only: no root, no compiler.

    python3 pcie_probe.py | tee a16-pcie.txt

Run it while the server is idle (it may stay loaded).  It takes 80 MiB per card plus what the driver needs for a new
program (a few hundred MiB), and changes nothing.

  1. copy      one card sends to one other card: time and GB/s per size
  2. exchange  every card sends its block to all others, many times in a row, each step waiting for the one before.
               This is what a tensor split does after each piece of a layer.  "GPU only": all steps are queued first, so
               it has no host cost.  "with host": wall time with Python queueing the steps while they run; an engine in
               C++ should land between the two.
  "direct" = card to card through the PCIe switch; "by RAM" = through pinned host memory.
"""
import argparse
import ctypes as C
import os
import sys
import time

NOT_READY = 600
P, SZ, U, I, D = C.c_void_p, C.c_size_t, C.c_uint, C.c_int, C.c_uint64
SIG = {
    "cuInit": [U], "cuDeviceGetCount": [C.POINTER(I)], "cuDeviceGet": [C.POINTER(I), I],
    "cuDevicePrimaryCtxRetain": [C.POINTER(P), I], "cuDevicePrimaryCtxRelease_v2": [I], "cuCtxSetCurrent": [P],
    "cuMemAlloc_v2": [C.POINTER(D), SZ], "cuMemHostAlloc": [C.POINTER(P), SZ, U],
    "cuStreamCreate": [C.POINTER(P), U], "cuStreamSynchronize": [P], "cuStreamWaitEvent": [P, P, U],
    "cuEventCreate": [C.POINTER(P), U], "cuEventRecord": [P, P], "cuEventQuery": [P],
    "cuEventElapsedTime": [C.POINTER(C.c_float), P, P],
    "cuDeviceCanAccessPeer": [C.POINTER(I), I, I], "cuCtxEnablePeerAccess": [P, U],
    "cuMemcpyPeerAsync": [D, P, D, P, SZ, P], "cuMemcpyDtoHAsync_v2": [P, D, SZ, P],
    "cuMemcpyHtoDAsync_v2": [D, P, SZ, P], "cuMemsetD8Async": [D, C.c_ubyte, SZ, P],
}


class Cuda(object):
    def __init__(self):
        os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
        self.lib = C.CDLL("libcuda.so.1")
        for n, a in SIG.items():
            f = getattr(self.lib, n)
            f.argtypes, f.restype = a, I

    def __call__(self, name, *a):
        rc = getattr(self.lib, name)(*a)
        if rc:
            raise RuntimeError("%s failed with CUDA error %d" % (name, rc))

    def new(self, typ, name, *a):
        v = typ()
        self(name, C.byref(v), *a)
        return v.value


def median(xs):
    xs = sorted(xs)
    return xs[len(xs) // 2]


def size(n):
    return "%d KiB" % (n >> 10) if n < 1 << 20 else "%d MiB" % (n >> 20)


class Box(object):
    BIG = 16 << 20

    def __init__(self, cu):
        self.cu = cu
        cu("cuInit", 0)
        self.n = cu.new(I, "cuDeviceGetCount")
        self.dev = [cu.new(I, "cuDeviceGet", i) for i in range(self.n)]
        self.ctx, self.st, self.src, self.dst, self.host, self.ev, self.ev2 = [], [], [], [], [], [], []
        for d in self.dev:
            self.ctx.append(cu.new(P, "cuDevicePrimaryCtxRetain", d))
            cu("cuCtxSetCurrent", self.ctx[-1])
            self.st.append(cu.new(P, "cuStreamCreate", 0))
            self.src.append(cu.new(D, "cuMemAlloc_v2", self.BIG))
            self.dst.append([cu.new(D, "cuMemAlloc_v2", self.BIG) for _ in self.dev])     # one landing place per sender
            self.host.append(cu.new(P, "cuMemHostAlloc", self.BIG, 1))                    # 1 = usable from every card
            self.ev.append(cu.new(P, "cuEventCreate", 0))
            self.ev2.append(cu.new(P, "cuEventCreate", 0))
        self.on(0)
        self.t0, self.t1, self.gate = [cu.new(P, "cuEventCreate", 0) for _ in range(3)]
        self.p2p = self.n > 1
        for i in range(self.n):
            self.on(i)
            for j in range(self.n):
                if i != j:
                    if cu.new(I, "cuDeviceCanAccessPeer", self.dev[i], self.dev[j]):
                        cu("cuCtxEnablePeerAccess", self.ctx[j], 0)
                    else:
                        self.p2p = False

    def on(self, i):
        self.cu("cuCtxSetCurrent", self.ctx[i])

    def sync(self):
        for i in range(self.n):
            self.on(i)
            self.cu("cuStreamSynchronize", self.st[i])

    def close(self):
        for d in self.dev:
            self.cu("cuDevicePrimaryCtxRelease_v2", d)

    def push(self, i, j, n):
        self.cu("cuMemcpyPeerAsync", self.dst[j][i], self.ctx[j], self.src[i], self.ctx[i], n, self.st[i])

    def copy_us(self, i, j, n, direct, reps):
        """Median time of one copy, seen by the host that waits for it."""
        cu, out = self.cu, []
        for k in range(reps + 3):
            t = time.perf_counter()
            self.on(i)
            if direct:
                self.push(i, j, n)
                cu("cuStreamSynchronize", self.st[i])
            else:
                cu("cuMemcpyDtoHAsync_v2", self.host[i], self.src[i], n, self.st[i])
                cu("cuStreamSynchronize", self.st[i])
                self.on(j)
                cu("cuMemcpyHtoDAsync_v2", self.dst[j][i], self.host[i], n, self.st[j])
                cu("cuStreamSynchronize", self.st[j])
            if k >= 3:
                out.append((time.perf_counter() - t) * 1e6)
        return median(out)

    def others(self, i):
        return [j for j in range(self.n) if j != i]

    def queue(self, n, direct, steps):
        cu = self.cu
        for s in range(steps):
            for i in range(self.n):
                self.on(i)
                if s:
                    for j in self.others(i):        # the blocks of the step before have landed
                        cu("cuStreamWaitEvent", self.st[i], (self.ev if direct else self.ev2)[j], 0)
                cu("cuMemsetD8Async", self.src[i], s & 255, n, self.st[i])      # stands in for the card's own work
                if direct:
                    for j in self.others(i):
                        self.push(i, j, n)
                else:
                    cu("cuMemcpyDtoHAsync_v2", self.host[i], self.src[i], n, self.st[i])
                # ev is recorded below, after every card has passed its wait on the step before
            for i in range(self.n):
                self.on(i)
                cu("cuEventRecord", self.ev[i], self.st[i])
            if not direct:
                for i in range(self.n):
                    self.on(i)
                    for j in self.others(i):
                        cu("cuStreamWaitEvent", self.st[i], self.ev[j], 0)
                        cu("cuMemcpyHtoDAsync_v2", self.dst[i][j], self.host[j], n, self.st[i])
                for i in range(self.n):
                    self.on(i)
                    cu("cuEventRecord", self.ev2[i], self.st[i])

    def finish(self):
        """Card 0's end event, after every card is done."""
        cu = self.cu
        for i in range(1, self.n):
            self.on(i)
            cu("cuEventRecord", self.ev[i], self.st[i])
        self.on(0)
        for i in range(1, self.n):
            cu("cuStreamWaitEvent", self.st[0], self.ev[i], 0)
        cu("cuEventRecord", self.t1, self.st[0])

    def exchange_us(self, n, direct, steps, reps):
        """(GPU only, with host) microseconds per step; GPU only is None if the queue could not be filled in time."""
        cu, wall, gpu = self.cu, [], []
        for _ in range(reps + 1):
            self.sync()
            t = time.perf_counter()
            self.queue(n, direct, steps)
            self.sync()
            wall.append((time.perf_counter() - t) * 1e6 / steps)
        hold = 8
        while len(gpu) < reps and hold <= 256:
            self.on(0)
            for _ in range(hold):                   # keeps card 0 busy while the steps are queued behind it
                cu("cuMemcpyHtoDAsync_v2", self.dst[0][0], self.host[0], self.BIG, self.st[0])
            cu("cuEventRecord", self.gate, self.st[0])
            for i in range(1, self.n):
                self.on(i)
                cu("cuStreamWaitEvent", self.st[i], self.gate, 0)
            self.on(0)
            cu("cuEventRecord", self.t0, self.st[0])
            self.queue(n, direct, steps)
            self.finish()
            rc = cu.lib.cuEventQuery(self.t0)
            if rc not in (0, NOT_READY):
                raise RuntimeError("cuEventQuery failed with CUDA error %d" % rc)
            self.sync()
            if rc == NOT_READY:                     # all steps were queued before the first one began
                self.on(0)
                gpu.append(cu.new(C.c_float, "cuEventElapsedTime", self.t0, self.t1) * 1e3 / steps)
            else:
                hold *= 2
        return (median(gpu) if len(gpu) == reps else None), median(wall[1:])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=40, help="exchanges per run")
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--window-ms", type=float, default=36.5, help="today's decode window, for the estimate")
    ap.add_argument("--exchanges", type=int, default=80, help="exchanges per window, for the estimate (40 layers, 2 each)")
    a = ap.parse_args()
    try:
        b = Box(Cuda())
    except (OSError, AttributeError, RuntimeError) as e:
        sys.exit("cannot use the cards: %s" % e)
    print("cards: %d, direct copies: %s" % (b.n, "yes" if b.p2p else "no"))
    if b.n < 2:
        sys.exit("needs two or more cards")
    ways = [("direct", True)] * b.p2p + [("by RAM", False)]

    print("\n1. copy, one pair at a time (median; worst pair)\n\n| size | way | us | us, worst pair | GB/s |\n|---|---|---|---|---|")
    for n in (8 << 10, 32 << 10, 128 << 10, 1 << 20, 16 << 20):
        for name, direct in ways:
            v = [b.copy_us(i, j, n, direct, a.reps) for i in range(b.n) for j in b.others(i)]
            print("| %s | %s | %.1f | %.1f | %.2f |" % (size(n), name, median(v), max(v), n / median(v) / 1e3), flush=True)

    print("\n2. exchange, all cards to all cards\n\n| block per card | way | us per step, GPU only | us per step, with host |\n|---|---|---|---|")
    res = {}
    for n in (8 << 10, 24 << 10, 64 << 10, 256 << 10):
        for name, direct in ways:
            g, w = b.exchange_us(n, direct, a.steps, a.reps)
            res[(n, name)] = (g, w)
            print("| %s | %s | %s | %.1f |" % (size(n), name, "%.1f" % g if g else "-", w), flush=True)

    k, x = a.window_ms, a.exchanges
    print("\n3. upper limit for a tensor split: window %.1f ms, the work divides perfectly by %d, %d exchanges of 24 KiB\n" % (k, b.n, x))
    for name, _ in ways:
        for what, v in zip(("GPU only", "with host"), res[(24 << 10, name)]):
            if v:
                new = k / b.n + x * v / 1e3
                print("%s, %s: exchanges %.1f ms, window %.1f ms, speed x%.2f" % (name, what, x * v / 1e3, new, k / new))
    print("\nThis is a limit, not a forecast: work that does not divide, uneven experts and kernel starts all cost extra.")
    b.close()


if __name__ == "__main__":
    main()
