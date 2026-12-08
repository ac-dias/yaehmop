#!/usr/bin/env python3
"""YAeHMOP H and S -> WanTiBEXOS tight-binding file and basis file (lean version).

    python3 yaehmop2wtb.py RUN.bind [-o OUTDIR] [--efermi EV] [--rmatrix] [--params PARMS [PARMS_DOWN]]
                           [--formfactor --mesh NGX NGY NGZ [--ff-ecut 100] [--ff-spacing 0.1] [--yes]]

YAeHMOP: the fork https://github.com/ac-dias/yaehmop (branch master: --soc, two parameter
tables for spin-polarized runs, the H and S dumps).

Reads only the results of a YAeHMOP run made with 'Dump Hamil', 'Dump Overlap'
and a full Gamma-centred 'K points' mesh (outputs next to RUN.bind) and writes

  huckel-<TYPE>.dat    H(R) - E0 S(R) and S(R) in the non-orthogonal WanTiBEXOS
                       layout (as siesta2wtb.py, DFT= S), Fermi level 0
  basis_set-<TYPE>     index species x y z l m spin
  huckel-<TYPE>_r.dat  with --rmatrix: the position matrix <m,0|r|n,R> of the
                       Slater basis (Angstrom), in the layout of siesta2wtb.py
                       --rmatrix (Wannier90 seedname_r.dat; BSE_CENTER_FILE)
  huckel-<TYPE>_ff.bin with --formfactor: the form factors <m,0|exp(iQ.r)|n,R>
                       of the Slater basis (BSE_FF_FILE), for the vectors Q of
                       the BSE mesh --mesh and the G up to --ff-ecut eV

TYPE is NP (spinless), SOC (bind --soc, 2n x 2n spinors) or SP (RUN_up.bind.*
and RUN_down.bind.*), detected from the files. yaehmop2wtb-full.py does the
same plus more energy-zero choices, the input and k-path files for wtb.x and a
log.

H(R) = (1/N) sum_k exp[-2 pi i (k1 R1 + k2 R2 + k3 R3)] H(k), with k_i the
reduced coordinates of the K points and R_i integers, for |R_i| <= r_i (the
overlap radius of the Lattice section); exact when N_i >= 2 r_i + 1 and the k
points are written with 12 or more decimals.

Energy zero E0 (wtb.x needs the Fermi level inside the gap of a semiconductor):
the midgap of the mesh eigenvalues when there is a gap, otherwise the Fermi
level of the .out ('Average Properties'); the common Fermi level of
RUN.bind.spin for a spin polarized run with --common-fermi; or --efermi.

--rmatrix: X_ij(R) = <phi_i,0| r |phi_j,R>, absolute coordinates in the frame
of basis_set-*, spin diagonal. The orbitals are YAeHMOP's normalized Slater
functions, c1 r^(n-1) e^(-z1 r) [+ c2 r^(n-1) e^(-z2 r)] times real spherical
harmonics, integrated numerically (bipolar coordinates for two centres,
spherical for one) for the atom pairs with a non-zero overlap in YAeHMOP. The
same quadrature gives S, compared with YAeHMOP's (~1e-7 with --params). The
.out prints the exponents with 4 decimals (S then agrees to ~5e-5); --params
gives the parameter file of the run for the full precision (SP: the up and the
down file, since the two channels have their own orbitals, and the same for
SOC on two tables with different zetas, where it is required; not with charge
iteration, where the .out has the final exponents). ~10-40 s for a small cell.

--formfactor: F_mn(R; Q) = <phi_m,0| exp(iQ.r) |phi_n,R> of the same Slater
orbitals (and from the same exponents: .out or --params), as siesta2wtb.py
--formfactor (format and Q sets in the comment above FF_MAGIC): sums over a
real-space grid of spacing --ff-spacing, with each atom's orbitals cut where
|R(r)| r < 1e-7. F(R; 0) is the overlap, compared with YAeHMOP's S(R); the
grid has to resolve the compact components of d and f shells (lower
--ff-spacing if that difference is large).

Needs numpy.
"""
import argparse, itertools, re, sys
from math import factorial
from pathlib import Path
import struct
import os
import numpy as np

BOHR = 1 / 1.889644746             # Angstrom: the AUI of YAeHMOP's overlaps (R_overlap_mat.c),
                                   # not its BOHR = 0.52918 (bind.h)
ORBITALS = {"s": ["s"], "p": ["px", "py", "pz"],
            "d": ["dx2-y2", "dz2", "dxy", "dxz", "dyz"],
            "f": ["fz3", "fxz2", "fyz2", "fxyz", "fz(x2-y2)", "fx(x2-3y2)", "fy(3x2-y2)"]}
ORBITAL_LM = {"s": (0, 0), "px": (1, 1), "py": (1, -1), "pz": (1, 0),
              "dx2-y2": (2, 2), "dz2": (2, 0), "dxy": (2, -2), "dxz": (2, 1), "dyz": (2, -1),
              "fz3": (3, 0), "fxz2": (3, 1), "fyz2": (3, -1), "fxyz": (3, -2),
              "fz(x2-y2)": (3, 2), "fx(x2-3y2)": (3, 3), "fy(3x2-y2)": (3, -3)}


# ------------------------------------------------------------------ YAeHMOP files
def read_bind(path):
    """Atoms, lattice vectors [A], periodic dimension, overlap radius, k points."""
    lines = [l.split(";")[0].strip() for l in Path(path).read_text().splitlines()]
    lines = [l for l in lines if l]
    up = [l.upper() for l in lines]
    info = dict(kpoints=None, crystal=None, electrons=None, charge=0.0)
    i = 0
    while i < len(lines):
        u = up[i]
        if u.startswith("ELECTRONS") or u.startswith("CHARGE"):
            p = lines[i].split()
            v = float(p[1]) if len(p) > 1 else float(lines[i + 1].split()[0])
            info["electrons" if u.startswith("ELECTRONS") else "charge"] = v
            i += 1 if len(p) > 1 else 2
            continue
        if u.startswith("GEOMETRY"):
            info["frac"] = "CRYSTAL" in u
            n = int(lines[i + 1].split()[0])
            info["atoms"] = [(p[1], np.array(p[2:5], float))
                             for p in (l.split() for l in lines[i + 2:i + 2 + n])]
            i += 2 + n
        elif u == "LATTICE":
            dim = int(lines[i + 1].split()[0])
            info.update(dim=dim, overlaps=[int(x) for x in lines[i + 2].split()[:3]],
                        ends=[tuple(int(x) for x in lines[i + 3 + j].split()[:2]) for j in range(dim)])
            i += 3 + dim
        elif u.startswith("CRYSTAL SPEC"):
            info["crystal"] = [[float(x) for x in lines[i + j].split()[:3]] for j in (1, 2)]
            i += 3
        elif u.startswith("K POINTS") or u == "KPOINTS":
            n = int(lines[i + 1].split()[0])
            info["kpoints"] = np.array([l.split()[:3] for l in lines[i + 2:i + 2 + n]], float)
            i += 2 + n
        else:
            i += 1
    if "atoms" not in info or "dim" not in info:
        raise SystemExit(f"{path}: needs Geometry and Lattice sections")
    if info["kpoints"] is None:
        raise SystemExit(f"{path}: no 'K points' block (the H/S dumps are written on those k points)")
    atoms, dim = info["atoms"], info["dim"]
    if info["frac"]:
        (a, b, c), angles = info["crystal"]
        al, be, ga = np.radians(angles)
        cx, cy = c * np.cos(be), c * (np.cos(al) - np.cos(be) * np.cos(ga)) / np.sin(ga)
        cell = np.array([[a, 0, 0], [b * np.cos(ga), b * np.sin(ga), 0],
                         [cx, cy, np.sqrt(max(c * c - cx * cx - cy * cy, 0.0))]])
        atoms = [(s, f @ cell) for s, f in atoms]
    else:
        cell = np.zeros((3, 3))
        for j, (b, e) in enumerate(info["ends"]):
            cell[j] = atoms[e - 1][1] - atoms[b - 1][1]
        pos = np.array([p for _, p in atoms[:len(atoms) - dim]])
        for j in range(dim, 3):              # vacuum directions: orthogonal, 15 A of vacuum
            if j == 1:
                t = np.array([0.0, 0.0, 1.0])
                if abs(cell[0] @ t) > 0.9 * np.linalg.norm(cell[0]):
                    t = np.array([1.0, 0.0, 0.0])
                v = np.cross(cell[0], t)
            else:
                v = np.cross(cell[0], cell[1])
            v /= np.linalg.norm(v)
            cell[j] = v * max(20.0, (np.ptp(pos @ v) if len(pos) > 1 else 0.0) + 15.0)
    real = [(s, p) for s, p in atoms[:len(atoms) - dim] if not s.startswith("&")]
    if any(s.startswith("*") for s, _ in real):
        raise SystemExit("atoms with parameters given in the input ('*') are not supported")
    info.update(real=real, cell=cell)
    return info


def read_out(path):
    """Shells of each element (or atom, with charge iteration), Fermi level, SOC flag."""
    text = Path(path).read_text()
    shells, valence, cur = {}, {}, None
    for l in text.splitlines():
        m = re.match(r"ATOM:\s+(\S+)\s+Atomic number:.*# Valence Electrons:\s*(\d+)", l)
        if m:
            cur = m.group(1).upper()
            shells.setdefault(cur, {})
            valence[cur] = int(m.group(2))
            continue
        m = re.match(r"\s+(\d+)([SPDF])(?: DZ)?:\s+(.*)", l)
        if cur and m:
            v = [float(x) for x in m.group(3).split()]
            sh = m.group(2).lower()
            # s, p: Hii z1;  p DZ, d, f: Hii c1 z1 c2 z2  (coefficients already normalized)
            shells[cur][sh] = dict(n=int(m.group(1)), stos=[(1.0, v[1])] if len(v) == 2 else
                                   [(c, z) for c, z in ((v[1], v[2]), (v[3], v[4])) if c != 0.0])
            continue
        if cur and not l.startswith("\t"):
            cur = None
    fermi = re.findall(r"#Fermi_Energy:\s*(\S+)", text)
    # SP: electrons of this channel (with --common-fermi, from the common Fermi level)
    chan = (re.findall(r"#ELECTRONS_THIS_CHANNEL_COMMON_FERMI:\s*(\S+)", text)
            or re.findall(r"#ELECTRONS_THIS_CHANNEL:\s*(\S+)", text))
    return dict(shells=shells, valence=valence, fermi=float(fermi[-1]) if fermi else None,
                channel_electrons=float(chan[-1]) if chan else None,
                soc=bool(re.search(r"#SOC_STATES:", text)),
                # SOC on two parameter tables with different zetas: S = diag(S_up, S_down)
                soc_two_zetas=bool(re.search(r"#SOC_SPIN_ZETAS:\s*different", text)))


def read_params(path):
    """Slater functions from a YAeHMOP parameter file, normalized as bind does."""
    shells = {}
    for l in Path(path).read_text().splitlines():
        p = l.split(";")[0].split()
        if len(p) < 11 or p[0].upper() == "END":
            continue
        sym, nzeta, nq, ang = p[0].upper(), int(p[3]), int(p[4]), p[5].lower()
        hii, z1, z2, c1, c2 = (float(x) for x in p[6:11])
        if hii == 0.0:
            continue
        if nzeta == 2:
            s12 = (4 * z1 * z2 / (z1 + z2) ** 2) ** (nq + 0.5)
            norm = np.sqrt(c1 * c1 + c2 * c2 + 2 * s12 * c1 * c2)
            stos = [(c1 / norm, z1), (c2 / norm, z2)]
        else:
            stos = [(1.0 if ang in "sp" else c1, z1)]
        shells.setdefault(sym, {}).setdefault(ang, dict(n=nq, stos=stos))
    return shells


def read_dump(path):
    """H(k) or S(k): int nk, int n, then per k an n x n doubles array in which
    element (i,j), i<j, is m[i][j] - i m[j][i]."""
    raw = Path(path).read_bytes()
    nk, n = (int(x) for x in np.frombuffer(raw[:8], dtype=np.int32))
    m = np.frombuffer(raw[8:8 + 8 * nk * n * n], dtype=np.float64)
    if m.size != nk * n * n:
        raise SystemExit(f"{path}: shorter than its header says ({nk} k points, n = {n})")
    m = m.reshape(nk, n, n)
    iu = np.triu_indices(n, 1)
    out = np.zeros((nk, n, n), complex)
    out[:, np.arange(n), np.arange(n)] = m[:, np.arange(n), np.arange(n)]
    out[:, iu[0], iu[1]] = m[:, iu[0], iu[1]] - 1j * m[:, iu[1], iu[0]]
    out[:, iu[1], iu[0]] = np.conj(out[:, iu[0], iu[1]])
    return out


# ------------------------------------------------------------------ H(R), S(R)
def mesh_size(kpts, dim, ov):
    N = []
    for d in range(3):
        if d >= dim:
            N.append(1)
            continue
        vals = np.unique(np.round(np.mod(kpts[:, d] + 1e-9, 1.0), 6))
        if not np.allclose(vals, np.arange(len(vals)) / len(vals), atol=2e-6):
            raise SystemExit(f"the k points are not a uniform Gamma-centred mesh along direction {d + 1}")
        N.append(len(vals))
    if len(kpts) != np.prod(N):
        raise SystemExit(f"{len(kpts)} k points, but a {N[0]}x{N[1]}x{N[2]} mesh has {np.prod(N)}")
    if any(N[d] < 2 * ov[d] + 1 for d in range(dim)):
        raise SystemExit(f"the mesh {N} is too small for the overlap radius {ov}: "
                         f"use N_i >= 2 r_i + 1 (or yaehmop2wtb-full.py --allow-aliasing)")
    dev = max(np.abs(kpts[:, d] - np.round(kpts[:, d] * N[d]) / N[d]).max() for d in range(dim))
    if dev > 1e-9:
        print(f"WARNING: k points rounded by up to {dev:.1e}: write them with 12 or more decimals "
              "for an exact H(R)", file=sys.stderr)
    return N


def real_space(Hk, Sk, kpts, dim, ov, e0, cutoff):
    """[(R, H(R) - e0 S(R), S(R))] for the R vectors with some |H| or |S| > cutoff,
    and the largest error of H(k), S(k) rebuilt on the mesh."""
    rng = [range(-ov[d], ov[d] + 1) if d < dim else (0,) for d in range(3)]
    cells = []
    Hr, Sr = np.zeros_like(Hk), np.zeros_like(Sk)
    for R in itertools.product(*rng):
        R = np.array(R)
        ph = np.exp(-2j * np.pi * (kpts @ R))
        h = np.tensordot(ph, Hk, 1) / len(kpts)
        s = np.tensordot(ph, Sk, 1) / len(kpts)
        Hr += np.conj(ph)[:, None, None] * h
        Sr += np.conj(ph)[:, None, None] * s
        if max(np.abs(h).max(), np.abs(s).max()) > cutoff:
            cells.append((R, h - e0 * s, s.real))
    if max(np.abs(s.imag).max() for _, _, s in cells) > 1e-6:
        raise SystemExit("S(R) is not real")
    return cells, np.abs(Hr - Hk).max(), np.abs(Sr - Sk).max()


def mesh_gap(Hk, Sk, nocc):
    """(VBM, CBM) of the generalized eigenvalues on the mesh for nocc occupied states,
    or None (fractional or missing occupation). numpy only: Cholesky S = L L^+."""
    if nocc is None or abs(nocc - round(nocc)) > 1e-6 or not 1 <= round(nocc) < Hk.shape[1]:
        return None
    nocc = int(round(nocc))
    e = []
    for H, S in zip(Hk, Sk):
        try:
            Li = np.linalg.inv(np.linalg.cholesky(S))
        except np.linalg.LinAlgError:       # S(k) not positive definite (truncated lattice sums)
            print("note: S(k) is not positive definite on the mesh; energy zero from the .out",
                  file=sys.stderr)
            return None
        e.append(np.linalg.eigvalsh(Li @ H @ Li.conj().T))
    e = np.array(e)
    return e[:, nocc - 1].max(), e[:, nocc].min()


def energy_zero(efermi, fermi, Hk, Sk, nocc):
    """E0 and why: --efermi, else the midgap of the mesh eigenvalues when there is a
    gap (> 1 meV), else the Fermi level of the .out. In a gapped system YAeHMOP puts
    the Fermi level at the VBM, where wtb.x would count the occupied bands wrongly."""
    if efermi is not None:
        return efermi, "--efermi"
    gap = mesh_gap(Hk, Sk, nocc)
    if gap and gap[1] - gap[0] > 1e-3:
        return 0.5 * (gap[0] + gap[1]), f"midgap of the mesh (VBM {gap[0]:.6f}, CBM {gap[1]:.6f} eV)"
    if fermi is None:
        raise SystemExit("no gap on the mesh and no #Fermi_Energy in the .out: add "
                         "'Average Properties' to the input or give --efermi")
    return fermi, "Fermi level of the .out"


# ------------------------------------------------------------------ position matrix
def _ylm(orb, v, r):
    """Real spherical harmonics (the orbital names of YAeHMOP) at the points v (|v| = r)."""
    x, y, z = (v[:, i] / r for i in range(3))
    pi = np.pi
    return {"s": 0 * x + np.sqrt(1 / (4 * pi)),
            "px": np.sqrt(3 / (4 * pi)) * x, "py": np.sqrt(3 / (4 * pi)) * y,
            "pz": np.sqrt(3 / (4 * pi)) * z,
            "dx2-y2": np.sqrt(15 / (16 * pi)) * (x * x - y * y),
            "dz2": np.sqrt(5 / (16 * pi)) * (3 * z * z - 1),
            "dxy": np.sqrt(15 / (4 * pi)) * x * y, "dxz": np.sqrt(15 / (4 * pi)) * x * z,
            "dyz": np.sqrt(15 / (4 * pi)) * y * z,
            "fz3": np.sqrt(7 / (16 * pi)) * z * (5 * z * z - 3),
            "fxz2": np.sqrt(21 / (32 * pi)) * x * (5 * z * z - 1),
            "fyz2": np.sqrt(21 / (32 * pi)) * y * (5 * z * z - 1),
            "fxyz": np.sqrt(105 / (4 * pi)) * x * y * z,
            "fz(x2-y2)": np.sqrt(105 / (16 * pi)) * z * (x * x - y * y),
            "fx(x2-3y2)": np.sqrt(35 / (32 * pi)) * x * (x * x - 3 * y * y),
            "fy(3x2-y2)": np.sqrt(35 / (32 * pi)) * y * (3 * x * x - y * y)}[orb]


class Atom:
    """Slater orbitals of one atom (Angstrom units) and their extent."""

    def __init__(self, shells, tol=1e-7):
        self.orbs, self.radial, rc = [], [], 0.0
        for sh in "spdf":
            if sh not in shells:
                continue
            n = shells[sh]["n"]
            # (c, N, z) per Slater function, z in 1/A, N = (2z)^(n+1/2) / sqrt((2n)!)
            stos = [(c, (2 * z / BOHR) ** (n + 0.5) / np.sqrt(factorial(2 * n)), z / BOHR)
                    for c, z in shells[sh]["stos"]]
            for orb in ORBITALS[sh]:
                self.orbs.append(orb)
                self.radial.append((n, stos))
            r = np.linspace(0.01, 60.0, 6000)
            f = np.abs(sum(c * N * r ** (n - 1) * np.exp(-z * r) for c, N, z in stos)) * r
            rc = max(rc, r[np.nonzero(f > tol)[0][-1]] if np.any(f > tol) else 1.0)
        self.rc = rc

    def values(self, v):
        r = np.maximum(np.linalg.norm(v, axis=1), 1e-12)
        out = []
        for orb, (n, stos) in zip(self.orbs, self.radial):
            rad = sum(c * N * r ** (n - 1) * np.exp(-z * r) for c, N, z in stos)
            out.append(rad * _ylm(orb, v, r))
        return np.array(out)


def _gauss(lo, hi, h, n, cuts=()):
    """Gauss-Legendre on [lo, hi] in pieces split at the cuts (kinks of the
    integrand), graded near r = 0 (0.05, 0.1, 0.2, ... A, for the compact
    components of d and f shells) and of at most h elsewhere."""
    e = np.concatenate([0.05 * 2.0 ** np.arange(int(np.log2(h / 0.05)) + 1),
                        np.arange(h, hi + h, h), np.asarray(cuts, float)])
    e = np.unique(np.concatenate([[lo, hi], e[(e > lo + 1e-10) & (e < hi - 1e-10)]]))
    x, w = np.polynomial.legendre.leggauss(n)
    half = 0.5 * (e[1:] - e[:-1])[:, None]
    return (half * x + 0.5 * (e[1:] + e[:-1])[:, None]).ravel(), (half * w).ravel()


def _quadrature(A, B, Ra, Rb, h, n, nphi=12):
    """Points and weights over the region where both atoms' orbitals are non-zero:
    spherical about A for A = B, bipolar (r_a, r_b, phi) about the A-B axis
    otherwise (volume element r_a r_b / d)."""
    phi = 2 * np.pi * np.arange(nphi) / nphi
    d = np.linalg.norm(B - A)
    if d < 1e-8:
        r, wr = _gauss(0.0, min(Ra, Rb), h, n)
        ct, wt = np.polynomial.legendre.leggauss(10)
        st = np.sqrt(1 - ct ** 2)
        u = np.stack(np.broadcast_arrays(st[:, None] * np.cos(phi), st[:, None] * np.sin(phi),
                                         ct[:, None] + 0 * phi), -1).reshape(-1, 3)
        w = (wt[:, None] + 0 * phi).ravel() * 2 * np.pi / nphi
        return (A + r[:, None, None] * u[None]).reshape(-1, 3), (wr[:, None] * r[:, None] ** 2 * w).ravel()
    ez = (B - A) / d
    t = np.array([1.0, 0, 0]) if abs(ez[0]) < 0.9 else np.array([0, 1.0, 0])
    ex = t - ez * (t @ ez)
    ex /= np.linalg.norm(ex)
    circle = np.cos(phi)[:, None] * ex + np.sin(phi)[:, None] * np.cross(ez, ex)
    P, W = [], []
    # the r_b range [|r_a - d|, min(r_a + d, Rb)] has kinks at r_a = d and r_a = Rb - d
    ra, wa = _gauss(0.0, Ra, h, n, (d, Rb - d))
    for x, wx in zip(ra, wa):
        lo, hi = abs(x - d), min(x + d, Rb)
        if hi - lo < 1e-10:
            continue
        rb, wb = _gauss(lo, hi, h, n)
        z = (x * x - rb * rb + d * d) / (2 * d)
        rho = np.sqrt(np.clip(x * x - z * z, 0, None))
        P.append((A + z[:, None, None] * ez + rho[:, None, None] * circle).reshape(-1, 3))
        W.append(np.repeat(wx * x * rb * wb / d * 2 * np.pi / nphi, nphi))
    if not P:                               # the spheres barely touch: no common region
        return np.zeros((0, 3)), np.zeros(0)
    return np.concatenate(P), np.concatenate(W)


def position_matrix(real, sites, cell, Rs, Sref, h=2.0, n=10):
    """X[iR, i, j] = <phi_i,0| r |phi_j,R> and the overlap Sq of the same quadrature,
    for the atom pairs whose block of YAeHMOP's S(R) is non-zero."""
    first = np.cumsum([0] + [len(a.orbs) for a in sites])
    no = first[-1]
    X, Sq = np.zeros((len(Rs), no, no, 3)), np.zeros((len(Rs), no, no))
    for iR, R in enumerate(Rs):
        for a, (_, A) in enumerate(real):
            ia = slice(first[a], first[a + 1])
            for b, (_, B0) in enumerate(real):
                ib = slice(first[b], first[b + 1])
                if not np.any(Sref[iR][ia, ib]):
                    continue
                B = B0 + R @ cell
                if np.linalg.norm(B - A) >= sites[a].rc + sites[b].rc:
                    continue
                pts, w = _quadrature(A, B, sites[a].rc, sites[b].rc, h, n)
                fa = sites[a].values(pts - A) * w
                fb = sites[b].values(pts - B)
                Sq[iR, ia, ib] = fa @ fb.T
                for c in range(3):
                    X[iR, ia, ib, c] = (fa * pts[:, c]) @ fb.T
    return X, Sq


def rmatrix_file(path, real, cell, cells, no, kind, source, channel_shells, origin):
    """Writes the position matrix file for the R vectors of cells [(R, H, S)].
    channel_shells: the shells of the run (NP, SOC) or of the up and down
    channels (SP, or SOC on two tables with different zetas: two sets of
    orbitals; X and S are then computed per channel, against the S block of
    that channel).
    Returns the largest |S(quadrature) - S(YAeHMOP)|."""
    Rs = [tuple(int(x) for x in R) for R, _, _ in cells]
    Xs, dS = [], 0.0
    for c, sites in enumerate(channel_sites(real, channel_shells, no, origin)):
        blk = slice(c * no, (c + 1) * no)
        Sref = [np.real(S[blk, blk]) for _, _, S in cells]
        X, Sq = position_matrix(real, sites, cell, Rs, Sref)
        Xs.append(X)
        dS = max(dS, max(np.abs(Sq[i] - Sref[i]).max() for i in range(len(Rs))))
    if kind == "SOC" and len(Xs) == 1:
        Xs = Xs * 2                     # same orbitals for both spins
    write_rmatrix(path, Rs, Xs, source)
    return dS


def channel_shells(kind, outs, params):
    """Slater functions for --rmatrix: from --params (one file; two, up and down,
    for SP and for SOC on two tables with different zetas) or from the .out of
    each run; and a description of where from."""
    two = kind == "SP" or outs[0]["soc_two_zetas"]
    if params:
        if len(params) != (2 if two else 1):
            raise SystemExit("--params takes one parameter file (two, up and down, for SP and for "
                             "SOC on two tables with different zetas)")
        return [read_params(p) for p in params], " + ".join(params)
    if kind == "SOC" and two:
        raise SystemExit("SOC on two tables with different zetas: the .out does not list the "
                         "down functions in full; give --params UP DOWN")
    return [o["shells"] for o in outs], "the .out (4 decimals)"


# ------------------------------------------------------------------ form factors
# --formfactor: form factors of the Slater basis, copied verbatim from the
# confined-orbital part of wtb_formfactor.py (as in siesta2wtb.py; if the
# algorithm changes there, change it here too)
#
#   F_mn(R; Q) = <m,0| exp(iQ.r) |n,R> = int phi_m(r)^* exp(iQ.r) phi_n(r - R) d^3r,
#
# r measured from the origin of the lattice (the frame of basis_set-*), so that
# the Bloch states have the exact pair densities
# <c k|exp(iQ.r)|c' k'> = sum_mn c_m(k)^* c'_n(k') sum_R exp(ik'.R) F_mn(R; Q),
# Q = k - k' + G (F_mn(R; 0) is the overlap S_mn(R)). Two sets of Q: the direct
# term, every vector of the BSE mesh (--mesh) as its shortest images q - G (as
# bse_q_images of WanTiBEXOS), and the exchange term, the G != 0 with
# hbar^2 G^2/2m <= --ff-ecut. Sums over a real-space grid aligned with the
# lattice vectors (--ff-spacing), over the intersection of the boxes of the two
# atoms; the Slater functions are cut where |R(r)| r < 1e-7 (Atom.rc).
#
# File <name>-<TYPE>_ff.bin, little-endian stream (Fortran access='stream'):
#   character(8) 'WTBFF001'; integer(4) norb, nR, nQ, ndir, nexc, mesh(3);
#   real(8) ecut (eV); real(8) lat(3,3) (lat(:,i) = a_i, A); real(8)
#   tau(3,norb) orbital centres (A); integer(4) R(3,nR) (units of a_i); real(8)
#   Qc(3,nQ) (units of b_i: the ndir direct ones, then the nexc exchange ones);
#   complex(4) F(norb,norb,nR,nQ), F(m,n,iR,iQ) = <m,0|exp(iQ.r)|n,R>

FF_MAGIC = b"WTBFF001"
FF_LIMIT = 1.0e9                  # bytes: above it ask before writing
HB2M2 = 3.80998212                # hbar^2/2m_e, eV A^2
TOL_IMG = 1.0e-4                  # bse_q_images


def recip(lat):
    """rows b_i with a_i.b_j = 2 pi delta_ij"""
    return 2.0 * np.pi * np.linalg.inv(np.asarray(lat, dtype=float)).T


def direct_q(lat, mesh):
    """crystal coordinates of the shortest images q - G of every vector q of
    the mesh, all images of equal length (the choice of bse_q_images)"""
    B = recip(lat)
    mesh = np.asarray(mesh, dtype=int)
    cand = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)], float)
    out = []
    for idx in np.ndindex(*mesh):
        d = np.array(idx, float) / mesh
        g = np.rint(d) + cand
        qc = d[None, :] - g
        ql = np.linalg.norm(qc @ B, axis=1)
        out.extend(qc[ql <= ql.min() * (1.0 + TOL_IMG) + 1.0e-6])
    return np.array(out)


def exchange_g(lat, ecut):
    """crystal coordinates (integers) of the G != 0 with hbar^2 G^2/2m <= ecut,
    by length"""
    if ecut <= 0:
        return np.zeros((0, 3))
    B = recip(lat)
    gmax = np.sqrt(ecut / HB2M2)
    n = [int(np.ceil(gmax / np.linalg.norm(b))) + 1 for b in B]
    h = np.array(np.meshgrid(*[np.arange(-m, m + 1) for m in n], indexing="ij")).reshape(3, -1).T
    g2 = np.sum((h @ B) ** 2, axis=1)
    keep = (g2 > 1e-12) & (HB2M2 * g2 <= ecut * (1 + 1e-12))
    h, g2 = h[keep], g2[keep]
    return h[np.lexsort((h[:, 2], h[:, 1], h[:, 0], np.round(g2, 9)))].astype(float)


def lattice_vectors(lat, tau, radius, periodic=(True, True, True)):
    """R (units of a_i) for which some pair of orbitals m (cell 0), n (cell R)
    is closer than radius_m + radius_n, by length"""
    lat = np.asarray(lat, float)
    tau = np.asarray(tau, float)
    radius = np.asarray(radius, float)
    reach = 2.0 * radius.max() + (np.linalg.norm(np.ptp(tau, axis=0)) if len(tau) > 1 else 0.0)
    # a box of lattice vectors large enough for that reach
    recl = np.linalg.norm(recip(lat), axis=1) / (2.0 * np.pi)       # 1/(plane spacing)
    nmax = [int(np.ceil(reach * recl[i])) + 1 if periodic[i] else 0 for i in range(3)]
    R = np.array(np.meshgrid(*[np.arange(-m, m + 1) for m in nmax], indexing="ij")).reshape(3, -1).T
    # per species-free test: the shortest orbital distance for each R
    d = (R @ lat)[:, None, None, :] + tau[None, None, :, :] - tau[None, :, None, :]
    ok = (np.linalg.norm(d, axis=-1) < radius[None, :, None] + radius[None, None, :]).any(axis=(1, 2))
    R = R[ok]
    return R[np.lexsort((R[:, 2], R[:, 1], R[:, 0], np.abs(R).sum(axis=1)))]


def ff_file_size(norb, nR, nQ):
    header = 8 + 8 * 4 + 8 + 9 * 8 + 3 * 8 * norb + 3 * 4 * nR + 3 * 8 * nQ
    return header + 8 * norb * norb * nR * nQ


def confirm_size(path, norb, nR, nQ, yes, ndir=None, nexc=None, hint=""):
    """print the size the form-factor file will have; above FF_LIMIT ask (or stop)"""
    size = ff_file_size(norb, nR, nQ)
    parts = "" if ndir is None else " ({} direct, {} exchange)".format(ndir, nexc)
    print("form factors: {} will take {:.3f} GB: {} orbitals, {} lattice vectors, {} Q vectors{}".format(
        path, size / 1e9, norb, nR, nQ, parts), flush=True)
    if size <= FF_LIMIT or yes:
        return True
    msg = "{} would take {:.2f} GB, more than 1 GB".format(path, size / 1e9)
    if sys.stdin is not None and sys.stdin.isatty():
        ans = input(msg + ". Write it? [y/N] ")
        if ans.strip().lower() in ("y", "yes"):
            return True
        raise SystemExit("stopped before computing the form factors")
    raise SystemExit(msg + "; run again with --yes to write it anyway (or reduce --mesh or --ff-ecut"
                     + hint + ")")


class FFWriter:
    """the form-factor file: header, then F on a memory map filled pair by pair"""

    def __init__(self, path, lat, tau, R, Qc, ndir, mesh, ecut):
        norb, nR, nQ = len(tau), len(R), len(Qc)
        self.shape = (nQ, nR, norb, norb)            # C order: m fastest = F(m,n,iR,iQ)
        with open(path, "wb") as f:
            f.write(FF_MAGIC)
            np.array([norb, nR, nQ, ndir, nQ - ndir, *mesh], dtype="<i4").tofile(f)
            np.array([ecut], dtype="<f8").tofile(f)
            np.asarray(lat, dtype="<f8").tofile(f)
            np.asarray(tau, dtype="<f8").tofile(f)
            np.asarray(R, dtype="<i4").tofile(f)
            np.asarray(Qc, dtype="<f8").tofile(f)
            self.offset = f.tell()
            f.truncate(self.offset + 8 * int(np.prod(self.shape)))
        self.F = np.memmap(path, dtype="<c8", mode="r+", offset=self.offset, shape=self.shape)

    def close(self):
        self.F.flush()
        del self.F


def read_ff(path):
    """the arrays of a form-factor file; F as a read-only memory map (nQ, nR, n, m)"""
    with open(path, "rb") as f:
        if f.read(8) != FF_MAGIC:
            raise ValueError("{} is not a WanTiBEXOS form-factor file".format(path))
        norb, nR, nQ, ndir, nexc, m1, m2, m3 = np.fromfile(f, dtype="<i4", count=8)
        ecut = float(np.fromfile(f, dtype="<f8", count=1)[0])
        lat = np.fromfile(f, dtype="<f8", count=9).reshape(3, 3)
        tau = np.fromfile(f, dtype="<f8", count=3 * norb).reshape(norb, 3)
        R = np.fromfile(f, dtype="<i4", count=3 * nR).reshape(nR, 3)
        Qc = np.fromfile(f, dtype="<f8", count=3 * nQ).reshape(nQ, 3)
        off = f.tell()
    F = np.memmap(path, dtype="<c8", mode="r", offset=off, shape=(nQ, nR, norb, norb))
    return {"lat": lat, "tau": tau, "R": R, "Qc": Qc, "ndir": int(ndir), "nexc": int(nexc),
            "mesh": (int(m1), int(m2), int(m3)), "ecut": ecut, "F": F}


class Grid:
    """real-space grid of M_i points along each lattice vector a_i"""

    def __init__(self, lat, M):
        self.lat = np.asarray(lat, float)
        self.M = np.asarray(M, dtype=int)
        self.dV = abs(np.linalg.det(self.lat)) / float(np.prod(self.M))

    @classmethod
    def with_spacing(cls, lat, spacing, minimum=(1, 1, 1)):
        lat = np.asarray(lat, float)
        M = [max(int(np.ceil(np.linalg.norm(a) / spacing)), m) for a, m in zip(lat, minimum)]
        return cls(lat, M)

    def box(self, centre, radius):
        """the index box (lo, shape) of grid points of the sphere around centre"""
        B = recip(self.lat) / (2.0 * np.pi)                   # frac = r @ B.T
        fc = np.asarray(centre, float) @ B.T
        half = radius * np.linalg.norm(B, axis=1)             # half-width in fractions of a_i
        lo = np.floor((fc - half) * self.M).astype(int)
        hi = np.ceil((fc + half) * self.M).astype(int) + 1
        return lo, hi - lo

    def points(self, lo, shape):
        """Cartesian points of the box, shape (L1, L2, L3, 3)"""
        f = [(lo[i] + np.arange(shape[i])) / self.M[i] for i in range(3)]
        F = np.stack(np.meshgrid(*f, indexing="ij"), axis=-1)
        return F @ self.lat


class Transform:
    """sum_x rho(x) exp(2 pi i Qc.x) dV on the grid, for one set of Q, by one-
    dimensional sums in x3, x2 and x1 (x = n/M, crystal coordinates)"""

    def __init__(self, grid, Qc):
        self.g = grid
        self.Qc = np.asarray(Qc, float)
        self.u3, self.i3 = np.unique(np.round(self.Qc[:, 2], 12), return_inverse=True)
        self.u2, self.i2 = np.unique(np.round(self.Qc[:, 1], 12), return_inverse=True)

    def __call__(self, rho, lo):
        """rho (P, L1, L2, L3) on the box at grid index lo -> (P, nQ)"""
        if len(self.Qc) == 0:
            return np.zeros((rho.shape[0], 0), complex)
        M = self.g.M
        L = rho.shape[1:]
        x = [(lo[i] + np.arange(L[i])) / M[i] for i in range(3)]
        E3 = np.exp(2j * np.pi * np.outer(x[2], self.u3))
        T = np.tensordot(rho, E3, axes=([3], [0]))                       # (P, L1, L2, n3)
        E2 = np.exp(2j * np.pi * np.outer(x[1], self.u2))
        V = np.einsum("pabc,bd->padc", T, E2, optimize=True)             # (P, L1, n2, n3)
        E1 = np.exp(2j * np.pi * np.outer(x[0], self.Qc[:, 0]))          # (L1, nQ)
        return np.einsum("paq,aq->pq", V[:, :, self.i2, self.i3], E1, optimize=True) * self.g.dV


class Group:
    """the orbitals of one atom: centre, radius (the largest cutoff) and their
    values (n, L1, L2, L3) on the grid box at index lo, zero outside it"""

    def __init__(self, index, centre, radius, lo, values):
        self.index = list(index)
        self.centre = np.asarray(centre, float)
        self.radius = float(radius)
        self.lo = np.asarray(lo, dtype=int)
        self.values = values


def compute(writer, grid, groups, R, Qsets, offsets=(0,)):
    """F for every pair of atoms (m in A at cell 0, n in B at cell R) into the
    writer's map, integrated over the intersection of their boxes; Qsets:
    [(Qc block, first column)] covering the file's Q list; offsets: the same F
    is written at orbital indices + each offset (the spin blocks of a
    spin-diagonal basis)"""
    lat = grid.lat
    trans = [(Transform(grid, q), c0) for q, c0 in Qsets]
    Rc = np.asarray(R) @ lat
    npair = 0
    for iR, (Ri, rc) in enumerate(zip(R, Rc)):
        shift = np.asarray(Ri) * grid.M
        for A in groups:
            for Bg in groups:
                if np.linalg.norm(Bg.centre + rc - A.centre) >= A.radius + Bg.radius:
                    continue
                loB = Bg.lo + shift
                lo = np.maximum(A.lo, loB)
                hi = np.minimum(A.lo + np.array(A.values.shape[1:]), loB + np.array(Bg.values.shape[1:]))
                if np.any(hi <= lo):
                    continue
                sa = tuple(slice(lo[i] - A.lo[i], hi[i] - A.lo[i]) for i in range(3))
                sb = tuple(slice(lo[i] - loB[i], hi[i] - loB[i]) for i in range(3))
                wA, wB = A.values[(slice(None),) + sa], Bg.values[(slice(None),) + sb]
                for ia, m in enumerate(A.index):
                    rho = np.conj(wA[ia])[None] * wB                                  # (nB, box)
                    for tr, c0 in trans:
                        f = tr(rho, lo).T.astype(np.complex64)                        # (nq, nB)
                        for off in offsets:
                            writer.F[c0:c0 + f.shape[0], iR, [j + off for j in Bg.index], m + off] = f
                npair += 1
    return npair


def channel_sites(real, shells_list, no, origin):
    """the Atom (Slater orbitals) of each site, per channel of channel_shells"""
    out = []
    for shells in shells_list:
        sites = []
        for ia, (sym, _) in enumerate(real):
            sh = shells.get(f"{sym.upper()}({ia + 1})", shells.get(sym.upper()))
            if sh is None:
                raise SystemExit(f"element {sym} not in {origin}")
            sites.append(Atom(sh))
        if sum(len(s.orbs) for s in sites) != no:
            raise SystemExit(f"the orbitals of {origin} differ from the ones of the run")
        out.append(sites)
    return out


def formfactor_file(path, real, cell, dim, cells, no, kind, chan_sites, mesh, ecut, spacing, yes):
    """Writes <name>-<TYPE>_ff.bin (see the comment above FF_MAGIC). chan_sites:
    one list of Atom (NP, SOC: both spins) or two, up and down (SP, or SOC on two
    tables with different zetas), each channel on its own spin block. Returns
    the grid and the largest |F(R; 0) - S(YAeHMOP)| over the R of both."""
    nspin = 1 if kind == "NP" else 2
    first = np.cumsum([0] + [len(a.orbs) for a in chan_sites[0]])
    tau = np.array([p for ia, (_, p) in enumerate(real) for _ in range(first[ia + 1] - first[ia])])
    rad = np.array([max(s[ia].rc for s in chan_sites)
                    for ia in range(len(real)) for _ in range(first[ia + 1] - first[ia])])
    R = lattice_vectors(cell, tau, rad, periodic=[d < dim for d in range(3)])
    Qd, Qe = direct_q(cell, mesh), exchange_g(cell, ecut)
    confirm_size(path, nspin * no, len(R), len(Qd) + len(Qe), yes, len(Qd), len(Qe))
    grid = Grid.with_spacing(cell, spacing)
    writer = FFWriter(path, cell, np.vstack([tau] * nspin), R, np.vstack([Qd, Qe]), len(Qd), mesh, ecut)
    for c, sites in enumerate(chan_sites):
        groups = []
        for ia, ((_, A), site) in enumerate(zip(real, sites)):
            lo, shape = grid.box(A, site.rc)
            pts = grid.points(lo, shape).reshape(-1, 3) - A
            vals = site.values(pts).astype(np.float32).reshape((len(site.orbs),) + tuple(shape))
            groups.append(Group(range(first[ia], first[ia + 1]), A, site.rc, lo, vals))
        offsets = [c * no] if len(chan_sites) == 2 else [s * no for s in range(nspin)]
        compute(writer, grid, groups, R, [(Qd, 0), (Qe, len(Qd))], offsets=offsets)
    writer.close()
    # F(R; Q = 0) is the overlap: against YAeHMOP's S(R) on the R of both
    ff = read_ff(path)
    iq0 = int(np.argmin(np.abs(Qd).sum(axis=1)))
    Sy = {tuple(int(x) for x in Rv): S for Rv, _, S in cells}
    dS = 0.0
    for iR, Rv in enumerate(R):
        S = Sy.get(tuple(int(x) for x in Rv))
        if S is not None:
            dS = max(dS, float(np.abs(np.asarray(ff["F"][iq0, iR]).T - np.real(S)).max()))
    return grid, dS


# ------------------------------------------------------------------ output
# ------------------------------------------------------------------ tight-binding file: text or binary (--format)
# The binary layout WTBTB001 of wtb_tbfile.py (BinaryWriter copied verbatim from it, as in siesta2wtb.py; if the
# layout changes there, change it here too): the same H(R), S(R) as the text file, in single precision and only the
# non-zero elements; wtb.x reads it with PARAMS_FORMAT= "binary" (the text file with PARAMS_FORMAT= "text").
TB_MAGIC = b'WTBTB001'
TB_VERSION = 1


def _systype(text):
    return text.strip()[:4].ljust(4).encode('ascii')


class BinaryWriter(object):
    """f = BinaryWriter(fname, systype, scissor, fermi, lattice, rvec, nbasis); f.add(i, j, reH, imH, S) per lattice
    vector in the order of rvec (1-based index arrays and the values of the stored elements); f.close()"""

    def __init__(self, fname, systype, scissor, fermi, lattice, rvec, nbasis):
        rvec = np.asarray(rvec, dtype=np.float64).reshape(-1, 3)
        self.nvec, self.nbasis, self.added, self.stored = len(rvec), int(nbasis), 0, 0
        self.f = open(fname, 'wb')
        self.f.write(TB_MAGIC + struct.pack('<iiiff', TB_VERSION, self.nbasis, self.nvec, scissor, fermi) + _systype(systype))
        self.f.write(np.asarray(lattice, dtype='<f4').reshape(3, 3).tobytes())
        self.f.write(np.ascontiguousarray(rvec.T, dtype='<f4').tobytes())

    def add(self, i, j, reH, imH, S):
        n = len(i)
        self.f.write(struct.pack('<q', n))
        self.f.write(np.asarray(i, dtype='<i4').tobytes())
        self.f.write(np.asarray(j, dtype='<i4').tobytes())
        for a in (reH, imH, S):
            self.f.write(np.asarray(a, dtype='<f4').tobytes())
        self.added += 1
        self.stored += n

    def add_block(self, reH, imH, S):
        """one lattice vector as dense (N, N) arrays [row, column]: the elements where any of the three is non-zero"""
        reH, imH, S = (np.asarray(a, dtype=np.float32) for a in (reH, imH, S))
        col, row = np.nonzero(((reH != 0) | (imH != 0) | (S != 0)).T)         # sorted by column, then row
        self.add(row + 1, col + 1, reH[row, col], imH[row, col], S[row, col])

    def close(self):
        self.f.close()
        if self.added != self.nvec:
            raise RuntimeError('%d lattice vectors written, the header says %d' % (self.added, self.nvec))


def write_tb_binary(path, kind, lat, images, scissor=0.0, fermi=0.0):
    """the binary tight-binding file from images [(Cartesian translation (A), H (N, N) [row, column] eV, S (N, N))];
    returns a short description for the log"""
    images = list(images)
    nb = np.asarray(images[0][1]).shape[0]
    w = BinaryWriter(str(path), kind, float(scissor), float(fermi), lat, [t for t, _, _ in images], nb)
    for _, H, S in images:
        H = np.asarray(H)
        w.add_block(H.real, H.imag if np.iscomplexobj(H) else np.zeros_like(H, dtype=float), np.real(S))
    w.close()
    return "binary, {} of {} elements stored, {:.1f} MB".format(w.stored, len(images) * nb * nb,
                                                                 os.path.getsize(str(path)) / 1e6)


def tb_name(path, fmt):
    """the name of the tight-binding file: the text name, or the same with .bin for the binary layout"""
    if fmt != "binary":
        return path
    p = str(path)
    stem = p[:p.rfind(".")] if "." in os.path.basename(p) else p
    return type(path)(stem + ".bin") if not isinstance(path, str) else stem + ".bin"


FORMAT_HELP = ("layout of the tight-binding file: text (PARAMS_FORMAT= \"text\" in wtb.x) or binary WTBTB001, the same "
               "name with .bin (sparse, single precision; PARAMS_FORMAT= \"binary\"; the layout of siesta2wtb.py and "
               "wtb_tbfile.py) [text]")


def write_tb(path, kind, cell, nb, cells):
    """the layout of siesta2wtb.py --format text: the row index i runs fastest, as
    hamiltonian_nort_input_read of wtb.x reads it (it skips the i j columns; the other
    order hands it H(R)^T, which for SOC is H(k)^* instead of H(k))"""
    with open(path, "w") as f:
        f.write(f"{kind}\n0.000000\n0.000000\n")
        for v in cell:
            f.write(f"{v[0]:.8f}  {v[1]:.8f}  {v[2]:.8f}\n")
        f.write(f"{nb}\n{len(cells)}\n#rcell x   rcell y   rcell z   i   j   ReH   ImH   S\n")
        for R, H, S in cells:
            r = R @ cell
            for j in range(nb):
                for i in range(nb):
                    f.write(f"{r[0]:.8f}   {r[1]:.8f}   {r[2]:.8f}   {i + 1}   {j + 1}   "
                            f"{H[i, j].real:.10f}   {H[i, j].imag:.10f}   {S[i, j]:.10f}\n")


def write_basis(path, labels, spins):
    with open(path, "w") as f:
        f.write("#bindex aspecie ax ay az l m spin orbital\n")
        b = 0
        for spin in spins:
            for sym, p, orb in labels:
                b += 1
                l, m = ORBITAL_LM[orb]
                f.write(f"{b}   {sym}   {p[0]:.8f}   {p[1]:.8f}   {p[2]:.8f}   {l}   {m}   {spin}   {orb}\n")


def write_rmatrix(path, Rs, Xs, source):
    """seedname_r.dat layout (as siesta2wtb.py --rmatrix): integer R, then m n Re(x) Im(x)
    Re(y) Im(y) Re(z) Im(z), m (home-cell orbital) fastest. Xs: one X per spin block
    (r is spin diagonal; the up-down blocks are zero)."""
    nspin, no = len(Xs), Xs[0].shape[1]
    zero = np.zeros(3)
    with open(path, "w") as f:
        f.write(f"yaehmop2wtb.py: <m,0|r|n,R> (Angstrom) of the Slater basis of {source}\n")
        f.write(f"{nspin * no}\n{len(Rs)}\n")
        for iR, (r1, r2, r3) in enumerate(Rs):
            for s in range(nspin):
                for n_ in range(no):
                    for s2 in range(nspin):
                        for m in range(no):
                            x = Xs[s][iR, m, n_] if s2 == s else zero
                            f.write("%5d%5d%5d%5d%5d" % (r1, r2, r3, s2 * no + m + 1, s * no + n_ + 1)
                                    + "".join("%16.10f%16.10f" % (v, 0.0) for v in x) + "\n")


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="the .bind input of the YAeHMOP run (outputs next to it)")
    ap.add_argument("-o", "--outdir", default=".", help="output folder [.]")
    ap.add_argument("--name", default="huckel", help="prefix of the TB file [huckel]")
    ap.add_argument("--efermi", type=float, default=None,
                    help="energy zero in eV [midgap of the mesh if gapped, else the Fermi level of the .out]")
    ap.add_argument("--cutoff", type=float, default=1e-10,
                    help="drop R vectors with all |H|, |S| below this [1e-10]")
    ap.add_argument("--rmatrix", action="store_true",
                    help="also write <name>-<TYPE>_r.dat, the position matrix of the basis")
    ap.add_argument("--params", nargs="+", default=None, metavar="PARMS",
                    help="--rmatrix: the YAeHMOP parameter file of the run (SP: the up and the down "
                         "file), for the exponents in full precision [the .out]")
    ap.add_argument("--formfactor", action="store_true",
                    help="also write <name>-<TYPE>_ff.bin, the form factors <m,0|exp(iQ.r)|n,R> (BSE_FF_FILE)")
    ap.add_argument("--mesh", type=int, nargs=3, default=None, metavar=("NGX", "NGY", "NGZ"),
                    help="--formfactor: the k-point mesh of the BSE (required)")
    ap.add_argument("--ff-ecut", type=float, default=100.0,
                    help="--formfactor: exchange term up to hbar^2 G^2/2m <= this, eV [100]")
    ap.add_argument("--ff-spacing", type=float, default=0.1,
                    help="--formfactor: real-space grid spacing, A [0.1]")
    ap.add_argument("--yes", action="store_true",
                    help="--formfactor: write the file even when it exceeds 1 GB")
    ap.add_argument("--format", choices=("text", "binary"), default="text", help=FORMAT_HELP)
    a = ap.parse_args()
    if a.formfactor and a.mesh is None:
        ap.error("--formfactor needs --mesh NGX NGY NGZ, the k-point mesh of the BSE")

    run, outdir = Path(a.run), Path(a.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    info = read_bind(run)
    dim, ov, kpts, cell, real = info["dim"], info["overlaps"], info["kpoints"], info["cell"], info["real"]
    N = mesh_size(kpts, dim, ov)

    stem, ext = (run.stem, run.suffix) if run.suffix else (run.name, "")
    if Path(f"{run}.HAM").exists():
        runs = {"": run}
    else:
        runs = {t: run.with_name(f"{stem}_{t}{ext}") for t in ("up", "down")}
        if not all(Path(f"{r}.HAM").exists() for r in runs.values()):
            raise SystemExit(f"no {run}.HAM (nor _up/_down): run YAeHMOP with 'Dump Hamil' and 'Dump Overlap'")
    outs = {t: read_out(f"{r}.out") for t, r in runs.items()}
    out0 = next(iter(outs.values()))
    kind = "SP" if "up" in runs else "SOC" if out0["soc"] else "NP"

    labels = []
    for ia, (sym, p) in enumerate(real):
        sh = out0["shells"].get(f"{sym.upper()}({ia + 1})", out0["shells"].get(sym.upper()))
        if sh is None:
            raise SystemExit(f"element {sym} not found in the parameters of the .out")
        labels += [(sym, p, orb) for s in "spdf" if s in sh for orb in ORBITALS[s]]
    no = len(labels)
    nb = no if kind == "NP" else 2 * no

    ef_common = None
    if kind == "SP" and a.efermi is None and Path(f"{run}.spin").exists():
        v = re.findall(r"^#Fermi_Energy:\s*(\S+)", Path(f"{run}.spin").read_text(), re.M)
        ef_common = float(v[-1]) if v else None
    nelec = info["electrons"]
    if nelec is None:
        val = out0["valence"]
        nelec = sum(val.get(f"{s.upper()}({i + 1})", val.get(s.upper(), 0)) for i, (s, _) in enumerate(real)) \
            - info["charge"]
    print(f"{run}: {kind}, {no} orbitals{' x 2 spins' if kind != 'NP' else ''}, "
          f"mesh {N[0]}x{N[1]}x{N[2]}, overlap radius {ov}")
    blocks = {}
    for t, r in runs.items():
        Hk, Sk = read_dump(f"{r}.HAM"), read_dump(f"{r}.OV")
        if len(Hk) != len(kpts) or Hk.shape[1] != (2 * no if kind == "SOC" else no):
            raise SystemExit(f"{r}.HAM: {len(Hk)} k points of size {Hk.shape[1]}; expected "
                             f"{len(kpts)} of size {2 * no if kind == 'SOC' else no}")
        if ef_common is not None:
            e0, why = ef_common, f"common Fermi level of {run}.spin"
        else:
            nocc = (outs[t]["channel_electrons"] if kind == "SP"
                    else nelec if kind == "SOC" else nelec / 2)
            e0, why = energy_zero(a.efermi, outs[t]["fermi"], Hk, Sk, nocc)
        cells, eH, eS = real_space(Hk, Sk, kpts, dim, ov, e0, a.cutoff)
        if kind != "SOC" and max(np.abs(h.imag).max() for _, h, _ in cells) > 1e-6:
            raise SystemExit(f"{r}: H(R) is not real")
        blocks[t] = cells
        print(f"  {('channel ' + t + ': ') if t else ''}E0 = {e0:.6f} eV, {why}; file holds H - E0 S; "
              f"{len(cells)} R vectors; H(k), S(k) rebuilt to {eH:.1e} eV, {eS:.1e}")

    if kind == "SP":
        up, dn = ({tuple(R): (h, s) for R, h, s in blocks[t]} for t in ("up", "down"))
        Z = np.zeros((no, no))
        cells = [(np.array(R), np.block([[up.get(R, (Z, Z))[0], Z], [Z, dn.get(R, (Z, Z))[0]]]),
                  np.block([[up.get(R, (Z, Z))[1], Z], [Z, dn.get(R, (Z, Z))[1]]]))
                 for R in sorted(set(up) | set(dn), key=lambda R: (sum(map(abs, R)), R))]
    else:
        cells = blocks[""]
    tb = tb_name(outdir / f"{a.name}-{kind}.dat", a.format)
    if a.format == "binary":
        _layout = write_tb_binary(tb, kind, cell, [(np.asarray(R) @ cell, H, S) for R, H, S in cells])
    else:
        write_tb(tb, kind, cell, nb, cells)
        _layout = "text"
    write_basis(outdir / f"basis_set-{kind}", labels, (0,) if kind == "NP" else (1, -1))
    print(f"written: {tb} ({_layout}), {outdir / f'basis_set-{kind}'}")

    if a.rmatrix or a.formfactor:
        shells, origin = channel_shells(kind, list(outs.values()), a.params)
    if a.rmatrix:
        rfile = outdir / f"{a.name}-{kind}_r.dat"
        dS = rmatrix_file(rfile, real, cell, cells, no, kind, run.name, shells, origin)
        print(f"written: {rfile} (BSE_CENTER_FILE); exponents from {origin}; "
              f"max |S(quadrature) - S(YAeHMOP)| = {dS:.1e}")
    if a.formfactor:
        ffile = outdir / f"{a.name}-{kind}_ff.bin"
        grid, dS = formfactor_file(ffile, real, cell, dim, cells, no, kind,
                                   channel_sites(real, shells, no, origin),
                                   a.mesh, a.ff_ecut, a.ff_spacing, a.yes)
        print(f"written: {ffile} (BSE_FF_FILE; grid {grid.M[0]}x{grid.M[1]}x{grid.M[2]} per cell); "
              f"exponents from {origin}; max |F(R;0) - S(YAeHMOP)| = {dS:.1e}")


if __name__ == "__main__":
    main()
