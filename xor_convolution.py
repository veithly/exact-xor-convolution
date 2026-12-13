"""Exact integer XOR convolution with dense and sparse paths."""

from operator import index


def _fwht(a):
    """In-place unnormalized Walsh-Hadamard on a power of two domain."""
    step = 1
    n = len(a)
    while step < n:
        for start in range(0, n, 2 * step):
            for i in range(start, start + step):
                x, y = a[i], a[i + step]
                a[i], a[i + step] = x + y, x - y
        step *= 2


def xor_convolution(a, b):
    """Return c[k] = sum(a[i]*b[j] for i XOR j == k), as exact integers.

    Inputs may be integer iterables of different lengths. The result spans
    the smallest power of two containing both input index sets; missing
    entries are zero. If either iterable is empty, return [].
    """
    av, bv = list(map(index, a)), list(map(index, b))
    if not av or not bv:
        return []
    bits = (max(len(av), len(bv)) - 1).bit_length()
    n = 1 << bits
    ap = [(i, x) for i, x in enumerate(av) if x]
    bp = [(i, x) for i, x in enumerate(bv) if x]
    if len(ap) * len(bp) <= n * max(bits, 1):
        c = [0] * n
        for i, x in ap:
            for j, y in bp:
                c[i ^ j] += x * y
        return c
    av.extend([0] * (n - len(av)))
    bv.extend([0] * (n - len(bv)))
    _fwht(av)
    _fwht(bv)
    for i in range(n):
        av[i] *= bv[i]
    _fwht(av)
    return [v >> bits for v in av]
