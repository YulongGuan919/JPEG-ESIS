"""Ideal linear sharing for ``core_count >= t AND total_count >= k``.

Core rows are evaluations of the original degree-(k-1) polynomial. Ordinary
rows are public linear functionals of its last k-t coefficients. They are not
formal derivatives in characteristic two. Every public matrix is certified
before use; parameter combinations for which search fails are rejected.

Only the *public matrix* search uses a deterministic PRNG. Each call to share
uses fresh, independent cryptographic random masks. The access guarantee is
for the shared field symbol; public JPEG syntax is outside this guarantee.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import hashlib
from itertools import combinations
import json
from math import comb
import os
from pathlib import Path
import random
import secrets
import tempfile
import time

from .GenMinSu import GenSu


_VERSION = 1
_PLANS = {}
_VERIFIED_MATRICES = {}
_DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[1] / ".strict_access_cache"


class AccessConstructionError(ValueError):
    """No certified public matrix was found at the requested symbol width."""


class UnauthorizedSetError(ValueError):
    """The supplied shares do not determine the secret field symbol."""


class _Field:
    def __init__(self, width):
        self.width = width
        self.q = 1 << width
        self.modulus = GenSu(width)
        self.log = [-1] * self.q
        powers = []
        value = 1
        for exponent in range(self.q - 1):
            if self.log[value] != -1:
                raise ValueError("GenSu polynomial does not make x primitive")
            self.log[value] = exponent
            powers.append(value)
            value <<= 1
            if value & self.q:
                value ^= self.modulus
        if value != 1:
            raise ValueError("Invalid finite-field table")
        self.exp = powers + powers
        self.inverse = [0] + [self.exp[self.q - 1 - self.log[x]]
                              for x in range(1, self.q)]
        # Full small-field tables accelerate rank certification. Larger fields
        # retain O(2^width) log tables rather than allocating quadratic memory.
        self.table = None
        if width <= 8:
            self.table = [[self.mul(a, b) for b in range(self.q)]
                          for a in range(self.q)]

    def mul(self, a, b):
        return self.exp[self.log[a] + self.log[b]] if a and b else 0


@lru_cache(maxsize=16)
def _get_field(width):
    return _Field(width)


def _checked_profile(t, s, k, n, width):
    values = (t, s, k, n, width)
    if any(type(value) is not int for value in values):
        raise TypeError("t, s, k, n and width must be integers")
    if not (1 <= t <= min(s, k) and s <= n and k <= n <= 15):
        raise ValueError("Require 1 <= t <= min(s,k), s <= n, k <= n <= 15")
    if not (2 <= width <= 16):
        raise ValueError("Supported finite-field widths are 2..16")
    if n >= (1 << width):
        raise ValueError("Participant IDs 1..n must fit in the requested field")
    return values


def _vander(x, length, gf):
    row = [1]
    for _ in range(1, length):
        row.append(gf.mul(row[-1], x))
    return row


def _rank(rows, gf):
    if not rows:
        return 0
    a = [list(row) for row in rows]
    nr, nc = len(a), len(a[0])
    r = 0
    table, multiply = gf.table, gf.mul
    for column in range(nc):
        pivot_index = next((i for i in range(r, nr) if a[i][column]), None)
        if pivot_index is None:
            continue
        a[r], a[pivot_index] = a[pivot_index], a[r]
        pivot = a[r]
        scale = gf.inverse[pivot[column]]
        if table is not None:
            scale_row = table[scale]
            for j in range(column, nc):
                pivot[j] = scale_row[pivot[j]]
            for i in range(r + 1, nr):
                if a[i][column]:
                    row, factor_row = a[i], table[a[i][column]]
                    for j in range(column, nc):
                        row[j] ^= factor_row[pivot[j]]
        else:
            for j in range(column, nc):
                pivot[j] = multiply(scale, pivot[j])
            for i in range(r + 1, nr):
                if a[i][column]:
                    row, factor = a[i], a[i][column]
                    for j in range(column, nc):
                        row[j] ^= multiply(factor, pivot[j])
        r += 1
        if r == nr:
            break
    return r


def _validate_matrix_shape(matrix, t, s, k, n, gf):
    if not isinstance(matrix, (list, tuple)) or len(matrix) != n:
        raise ValueError("Public matrix must have n rows")
    for row in matrix:
        if not isinstance(row, (list, tuple)) or len(row) != k:
            raise ValueError("Each public-matrix row must have k elements")
        if any(type(value) is not int or not 0 <= value < gf.q for value in row):
            raise ValueError("Public-matrix elements must belong to the field")
    for i in range(s):
        if list(matrix[i]) != _vander(i + 1, k, gf):
            raise ValueError("Core rows must be f(1),...,f(s)")
    for row in matrix[s:]:
        if any(row[:t]):
            raise ValueError("Ordinary rows must hide the first t coefficients")
        if t < k and not any(row[t:]):
            raise ValueError("Ordinary tail vectors must be nonzero")


def _boundaries(t, s, k, n):
    checks = []
    for size in (k - 1, k):
        for ids in combinations(range(n), size):
            if sum(i < s for i in ids) >= t:
                checks.append((ids, size == k - 1))
    return checks


def audit_plan(matrix, t, s, k, n, width):
    """Certify all 2**n coalitions by equivalent boundary conditions.

    If c<t, the first t columns are Vandermonde evaluations at nonzero core
    IDs; adjoining e0 (evaluation at zero) increases rank. If c>=t, every
    unauthorized subset extends to one of size k-1, and every authorized
    subset contains one of size k with at least t core IDs. The checked full
    ranks therefore prove both access and perfect scalar secrecy everywhere.
    """
    _checked_profile(t, s, k, n, width)
    gf = _get_field(width)
    _validate_matrix_shape(matrix, t, s, k, n, gf)
    started = time.perf_counter()
    e0 = [1] + [0] * (k - 1)
    authorized_checks = unauthorized_checks = failures = 0
    first_failure = None
    for ids, add_secret in _boundaries(t, s, k, n):
        rows = [matrix[i] for i in ids]
        if add_secret:
            rows.append(e0)
            unauthorized_checks += 1
        else:
            authorized_checks += 1
        if _rank(rows, gf) != k:
            failures += 1
            if first_failure is None:
                first_failure = {"participant_ids": [i + 1 for i in ids],
                                 "expected_authorized": not add_secret}
    authorized_count = sum(
        comb(s, c) * comb(n - s, ordinary)
        for c in range(t, s + 1)
        for ordinary in range(n - s + 1)
        if c + ordinary >= k
    )
    return {
        "method": "all_boundary_ranks_and_vandermonde_projection_proof",
        "coalitions_covered": 1 << n,
        "authorized_coalitions": authorized_count,
        "unauthorized_coalitions": (1 << n) - authorized_count,
        "authorized_boundary_checks": authorized_checks,
        "unauthorized_boundary_checks": unauthorized_checks,
        "boundary_failures": failures,
        "first_failure": first_failure,
        "core_projection_verified": True,
        "audit_seconds": round(time.perf_counter() - started, 6),
    }


def _solve_recovery_weights(matrix, ids, gf):
    k, count = len(matrix[0]), len(ids)
    # Solve A^T lambda = e0. Free variables may be set to zero.
    a = [[matrix[participant - 1][column] for participant in ids]
         + [int(column == 0)] for column in range(k)]
    pivot_columns = []
    r = 0
    for column in range(count):
        pivot_index = next((i for i in range(r, k) if a[i][column]), None)
        if pivot_index is None:
            continue
        a[r], a[pivot_index] = a[pivot_index], a[r]
        pivot, factor = a[r], gf.inverse[a[r][column]]
        for j in range(column, count + 1):
            pivot[j] = gf.mul(factor, pivot[j])
        for i in range(k):
            if i != r and a[i][column]:
                row, factor = a[i], a[i][column]
                for j in range(column, count + 1):
                    row[j] ^= gf.mul(factor, pivot[j])
        pivot_columns.append(column)
        r += 1
        if r == k:
            break
    if any(not any(row[:count]) and row[count] for row in a):
        raise UnauthorizedSetError("These shares do not determine the secret")
    weights = [0] * count
    for row, column in enumerate(pivot_columns):
        weights[column] = a[row][count]
    return tuple(weights)


@dataclass
class AccessPlan:
    t: int
    s: int
    k: int
    n: int
    width: int
    matrix: tuple
    validation_summary: dict
    _weights: dict = field(default_factory=dict, repr=False)

    def _participant_ids(self, participant_ids):
        ids = tuple(participant_ids)
        if any(type(i) is not int or not 1 <= i <= self.n for i in ids):
            raise ValueError("Participant IDs must be integers in 1..n")
        if len(set(ids)) != len(ids):
            raise ValueError("Repeated participant IDs are not independent shares")
        return ids

    def _recovery_weights(self, ids):
        if ids not in self._weights:
            self._weights[ids] = _solve_recovery_weights(
                self.matrix, ids, _get_field(self.width))
        return self._weights[ids]

    def share(self, secret):
        gf = _get_field(self.width)
        if type(secret) is not int or not 0 <= secret < gf.q:
            raise ValueError("Secret must be one field symbol")
        coefficients = [secret] + [secrets.randbelow(gf.q) for _ in range(self.k - 1)]
        shares = []
        for row in self.matrix:
            value = 0
            for coefficient, weight in zip(coefficients, row):
                value ^= gf.mul(coefficient, weight)
            shares.append(value)
        return shares

    def recover(self, values, participant_ids):
        ids = self._participant_ids(participant_ids)
        values = tuple(values)
        if len(values) != len(ids):
            raise ValueError("Share values and participant IDs must have equal lengths")
        gf = _get_field(self.width)
        if any(type(value) is not int or not 0 <= value < gf.q for value in values):
            raise ValueError("Share values must belong to the field")
        if len(ids) < self.k or sum(i <= self.s for i in ids) < self.t:
            raise UnauthorizedSetError("Require at least t core and k total shares")
        ordered = sorted(zip(ids, values))
        weights = self._recovery_weights(tuple(i for i, _ in ordered))
        result = 0
        for (_, value), weight in zip(ordered, weights):
            result ^= gf.mul(value, weight)
        return result

    def can_recover_raw(self, participant_ids):
        """Test the actual row space, deliberately without threshold guards."""
        ids = tuple(sorted(self._participant_ids(participant_ids)))
        try:
            self._recovery_weights(ids)
            return True
        except UnauthorizedSetError:
            return False


def _make_plan(matrix, profile, summary):
    return AccessPlan(*profile, tuple(tuple(row) for row in matrix), summary)


def plan_from_matrix(t, s, k, n, width, matrix):
    """Rebuild a decoder plan from its saved, public, certified matrix.

    The scheme file may be untrusted: field elements, fixed core evaluations,
    ordinary zero prefixes, and both access boundaries are checked afresh.
    No matrix search or width change occurs during this operation.
    """
    profile = _checked_profile(t, s, k, n, width)
    _validate_matrix_shape(matrix, t, s, k, n, _get_field(width))
    cache_key = (profile, tuple(tuple(row) for row in matrix))
    if cache_key in _VERIFIED_MATRICES:
        return _VERIFIED_MATRICES[cache_key]
    summary = audit_plan(matrix, *profile)
    if summary["boundary_failures"]:
        raise AccessConstructionError("Saved public matrix fails access certification")
    summary.update({"source": "verified_supplied_matrix", "generation_seconds": 0.0,
                    "search_attempts": 0})
    plan = _make_plan(matrix, profile, summary)
    _VERIFIED_MATRICES[cache_key] = plan
    return plan


def get_plan(t, s, k, n, width, cache_dir=None, max_attempts=20000):
    """Return a certified plan, without silently enlarging the field width.

    Search and disk-cache validation happen once per profile/field per process.
    ``validation_summary['generation_seconds']`` excludes JPEG processing.
    """
    profile = _checked_profile(t, s, k, n, width)
    if type(max_attempts) is not int or max_attempts < 1:
        raise ValueError("max_attempts must be a positive integer")
    cache_root = Path(cache_dir) if cache_dir is not None else _DEFAULT_CACHE_DIR
    memory_key = (profile, str(cache_root.resolve()))
    if memory_key in _PLANS:
        return _PLANS[memory_key]
    gf = _get_field(width)
    cache_path = cache_root / ("strict_v%d_t%d_s%d_k%d_n%d_m%d.json" % ((_VERSION,) + profile))
    cache_problem = None
    if cache_path.exists():
        try:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            if (data.get("version") != _VERSION or data.get("profile") != list(profile)
                    or data.get("modulus") != gf.modulus):
                raise ValueError("Cache profile or field does not match")
            matrix = data["matrix"]
            summary = audit_plan(matrix, *profile)
            if summary["boundary_failures"]:
                raise ValueError("Cached matrix fails access certification")
            summary.update({"source": "verified_disk_cache", "generation_seconds": 0.0,
                            "search_attempts": 0, "cache_path": str(cache_path)})
            plan = _make_plan(matrix, profile, summary)
            _PLANS[memory_key] = plan
            return plan
        except (OSError, ValueError, TypeError, KeyError) as exc:
            cache_problem = str(exc)

    started = time.perf_counter()
    # Public matrix generation is reproducible and carries no secret entropy.
    seed = int.from_bytes(hashlib.sha256(("strict-v%d:" % _VERSION + ",".join(
        map(str, profile))).encode("ascii")).digest(), "big")
    rng = random.Random(seed)
    core = [_vander(i + 1, k, gf) for i in range(s)]
    checks = _boundaries(t, s, k, n)
    rng.shuffle(checks)
    e0 = [1] + [0] * (k - 1)
    matrix = None
    for attempt in range(1, max_attempts + 1):
        ordinary = []
        for _ in range(n - s):
            tail = [rng.randrange(gf.q) for _ in range(k - t)]
            while tail and not any(tail):
                tail = [rng.randrange(gf.q) for _ in range(k - t)]
            ordinary.append([0] * t + tail)
        candidate = core + ordinary
        for ids, add_secret in checks:
            rows = [candidate[i] for i in ids]
            if add_secret:
                rows.append(e0)
            if _rank(rows, gf) != k:
                break
        else:
            matrix = candidate
            break
    if matrix is None:
        raise AccessConstructionError(
            "No certified matrix after %d attempts for (t,s,k,n,M)=%s; "
            "no field-width expansion was applied. Search failure alone is "
            "not a mathematical impossibility proof." % (max_attempts, profile))
    generation_seconds = time.perf_counter() - started
    summary = audit_plan(matrix, *profile)
    if summary["boundary_failures"]:
        raise AssertionError("Internal error: generated matrix failed certification")
    summary.update({"source": "generated", "search_attempts": attempt,
                    "generation_seconds": round(generation_seconds, 6),
                    "cache_path": str(cache_path)})
    if cache_problem:
        summary["discarded_cache_reason"] = cache_problem
    cache_root.mkdir(parents=True, exist_ok=True)
    payload = {"version": _VERSION, "profile": list(profile), "modulus": gf.modulus,
               "matrix": matrix}
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=cache_root,
                                         prefix=cache_path.name + ".", suffix=".tmp",
                                         delete=False) as handle:
            temporary = handle.name
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        os.replace(temporary, cache_path)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)
    plan = _make_plan(matrix, profile, summary)
    _PLANS[memory_key] = plan
    return plan
