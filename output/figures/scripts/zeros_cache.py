"""
Cached non-trivial zeros of the Riemann zeta function for figure scripts.

The first 620 imaginary parts gamma_n of the non-trivial zeros rho_n =
1/2 + i gamma_n are loaded from disk (gammas_620.npy), or computed via
mpmath.zetazero and cached on first call.

mpmath.zetazero is slow (~0.05 s per zero), so the one-time computation
of 620 zeros takes ~30 seconds.  Subsequent calls are instantaneous.
"""
from __future__ import annotations
import os
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_CACHE_PATH = os.path.join(_HERE, "gammas_620.npy")


def load_gammas(n: int = 620) -> np.ndarray:
    """Return the first n imaginary parts gamma_k of the non-trivial zeros.

    Cached on disk for speed.  Raises if n > 620 (we only cache that many).
    """
    if n > 620:
        raise ValueError(f"Only 620 zeros are cached; requested {n}.")
    if os.path.exists(_CACHE_PATH):
        gammas = np.load(_CACHE_PATH)
        return gammas[:n]
    # First call: compute via mpmath and cache.
    try:
        from mpmath import zetazero
    except ImportError as exc:
        raise RuntimeError(
            "mpmath is required to compute zero table.  Install with "
            "`pip install mpmath`, or place a precomputed gammas_620.npy "
            "in the figures/scripts/ directory."
        ) from exc
    print(f"Computing first 620 non-trivial zeros via mpmath...")
    gammas = np.empty(620, dtype=float)
    for k in range(1, 621):
        gammas[k - 1] = float(zetazero(k).imag)
        if k % 50 == 0:
            print(f"  {k}/620  gamma={gammas[k-1]:.4f}")
    np.save(_CACHE_PATH, gammas)
    print(f"Saved cache to {_CACHE_PATH}")
    return gammas[:n]


def chebyshev_psi(x: float) -> float:
    """The Chebyshev function psi(x) = sum_{p^k <= x} log p, via sieve."""
    if x < 2:
        return 0.0
    limit = int(x)
    is_prime = bytearray(b"\x01") * (limit + 1)
    is_prime[0:2] = b"\x00\x00"
    for i in range(2, int(limit ** 0.5) + 1):
        if is_prime[i]:
            start = i * i
            is_prime[start: limit + 1: i] = b"\x00" * (
                (limit - start) // i + 1
            )
    primes = [i for i in range(limit + 1) if is_prime[i]]
    psi = 0.0
    for p in primes:
        pk = p
        while pk <= x:
            psi += np.log(p)
            pk *= p
    return psi


def smooth(x: float) -> float:
    """The smooth side: x - log(2 pi) - (1/2) log(1 - x^-2)."""
    s = x - np.log(2 * np.pi)
    if x > 1:
        s -= 0.5 * np.log(1 - x ** (-2))
    return s


def head_contributions(x: float, gammas: np.ndarray) -> np.ndarray:
    """Per-head conjugate-pair contributions h_n(x) (real, signed).

    h_n(x) = -2 sqrt(x) Re[ exp(i gamma_n log x) / (1/2 + i gamma_n) ]
    """
    log_x = np.log(x)
    sqrt_x = np.sqrt(x)
    f = np.exp(1j * gammas * log_x) / (0.5 + 1j * gammas)
    return -2.0 * sqrt_x * f.real


def complex_contributions(x: float, gammas: np.ndarray) -> np.ndarray:
    """Per-head complex contributions f_n(x) (before doubling/Re).

    f_n(x) = exp(i gamma_n log x) / (1/2 + i gamma_n)
    """
    log_x = np.log(x)
    return np.exp(1j * gammas * log_x) / (0.5 + 1j * gammas)
