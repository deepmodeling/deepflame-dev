#!/usr/bin/env python3
"""Use the TUM wedge mesh and generate the 16.98 bar time-zero state.

Run once in a fresh case. The gas-property and flux checks must pass
before any generated fields are installed. All quantities use SI units
except the mesh coordinates converted to millimetres below.
"""

import math
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import cantera as ct
import numpy as np

case = Path(__file__).resolve().parent
template = case / "0"


def initialise(work):
    dst = work / "fields"
    dst.mkdir()
    g = ct.Solution(str(case / "constant/methane-oxygen.yaml"))
    # Pressure in Pa. Use the frozen stoichiometric product mixture for the
    # choked chamber and nozzle. The injector mass rates refer to the full annulus.
    p = 1698000.0
    mdO = 0.045 / 72
    mdF = 0.017 / 72
    m = 0.062 / 72
    w = g.molecular_weights
    g.TPX = 3500, p, "CO2:1,H2O:2"
    Y = g.Y
    R = ct.gas_constant / g.mean_molecular_weight

    def root(fun, a, b):
        fa = fun(a)
        assert fa * fun(b) <= 0
        for _ in range(58):
            t = 0.5 * (a + b)
            if fa * fun(t) > 0:
                a = t
            else:
                b = t
        return 0.5 * (a + b)

    def sound():
        return math.sqrt(g.cp_mass / g.cv_mass * g.P / g.density)

    def read(f):
        return np.fromstring(
            f.read_text()
            .split("\n(\n")[1]
            .split("\n)")[0]
            .replace("(", " ")
            .replace(")", " "),
            sep=" ",
        )

    mesh = work / "constant/polyMesh"
    points = read(mesh / "points").reshape(-1, 3) * 1000
    xp, yp, zp = points.T
    rp = np.hypot(yp, zp)
    xp = xp.round(8)
    C = read(work / "0/C").reshape(-1, 3) * 1000
    x, r, _ = C.T
    if len(x) != 273171:
        raise ValueError("Expected the supplied 273171-cell TUM wedge mesh.")
    sel = np.where((zp <= 0) & (xp >= 0))[0]
    sel = sel[np.lexsort((rp[sel], xp[sel]))].reshape(-1, 272)
    X = xp[sel[:, 0]]
    edges = rp[sel]
    Rwall = edges[:, -1]
    assert np.max(np.ptp(edges / Rwall[:, None], axis=0)) < 1e-10
    b = np.where(x >= 0)[0]
    plane = np.searchsorted(X, x[b]) - 1
    idx = b[np.lexsort((r[b], plane))].reshape(-1, 271)
    assert np.all((X[:-1, None] < x[idx]) & (X[1:, None] > x[idx]))
    o = (x < 0) & (r < 2.25)
    f = (x < 0) & ~o
    N = len(x)
    tx = (X[1:] + X[:-1]) / 2
    dx = np.diff(X)
    fac = np.sin(np.pi / 36) / 2 * 1e-6
    Ac = fac * Rwall[0] ** 2
    At = fac * min(Rwall) ** 2

    # Solve for the chamber temperature that gives Mach one at the throat.
    def choke_error(Tc):
        global h0, s0, ts
        g.TPY = Tc, p, Y
        h0 = g.enthalpy_mass + 0.5 * (m / (Ac * g.density)) ** 2
        s0 = g.entropy_mass

        def sonic(Ts):
            g.TP = Ts, p
            return g.enthalpy_mass + 0.5 * sound() ** 2 - h0

        ts = root(sonic, 2400, Tc)
        g.TP = ts, p
        g.TP = ts, p * math.exp((g.entropy_mass - s0) / R)
        return g.density * sound() * At - m

    tc = root(choke_error, 3450, 3550)
    assert abs(choke_error(tc)) < 1.0e-14

    # Select the subsonic root upstream and the supersonic root downstream.
    def station(area, sup):
        def flux(t):
            g.TP = t, p
            g.TP = t, p * math.exp((g.entropy_mass - s0) / R)
            return (
                area * g.density * math.sqrt(max(2 * (h0 - g.enthalpy_mass), 0.0)) - m
            )

        if abs(area / At - 1) < 1e-9:
            t = ts
        elif sup:
            t = root(flux, 900, ts)
        else:
            t = root(flux, ts, tc + 20)
        assert abs(flux(t)) < 1e-12 and abs(g.entropy_mass - s0) < 1e-6
        u = math.sqrt(2 * (h0 - g.enthalpy_mass))
        return [t, g.P, g.density, u, u / sound(), area * g.density * u * 72000]

    print("Chamber, throat, exit")
    for area, sup in [(Ac, False), (At, False), (fac * Rwall[-1] ** 2, True)]:
        print(station(area, sup))
    P = np.full(N, p)
    Yi = np.zeros((5, N))
    G = np.zeros((N, 2))
    ht = np.zeros(N)
    vel = []
    for mask, rate, t, name in [(o, mdO, 278, "O2"), (f, mdF, 269, "CH4")]:
        g.TPX = t, p, name + ":1"
        aa = fac * (2**2 if name == "O2" else 3**2 - 2.5**2)
        u = rate / (aa * g.density)
        vel.append(u)
        Yi[:, mask] = g.Y[:, None]
        G[mask, 0] = u * g.density
        ht[mask] = g.enthalpy_mass + 0.5 * u * u
    print("O2 CH4 axial inlet m/s", vel)
    Yi[:, idx] = Y[:, None, None]
    ht[idx] = h0
    A = fac * ((Rwall[1:] + Rwall[:-1]) / 2) ** 2
    A[-1] = fac * Rwall[-1] ** 2
    q = edges[0]
    rc = (q[:-1] + q[1:]) / 2
    weights = np.diff(q * q)
    g.TPY = tc, p, Y
    throat = X[np.isclose(Rwall, Rwall.min(), rtol=1e-10, atol=1e-10)]
    for i in np.where(tx > 290)[0]:
        P[idx[i]] = station(A[i], tx[i] > throat[-1])[1]
    G[idx, 0] = m / A[:, None]
    G[idx, 1] = G[idx, 0] * (np.diff(Rwall) / dx)[:, None] * rc / q[-1]

    # The chamber cell velocity is uniform. Initialize conservative face flux
    # via a potential redistribution of the inlet mass flux over the cylinder.
    # Axisymmetric streamfunction: psi_xx + r*(psi_r/r)_r = 0.
    # Dirichlet data: two injection profiles at x=0, uniform flux at nozzle start.
    def inlet_stream(z):
        return mdO * np.clip(z / 4, 0, 1) + mdF * np.clip((z - 6.25) / 2.75, 0, 1)

    base = m * (q / q[-1]) ** 2
    psi = np.tile(base, (len(X), 1))
    nend = np.searchsorted(X, 290.0)
    assert X[nend] == 290.0
    a = 1 / (rc * np.diff(q))
    bmass = (rc[1:] - rc[:-1]) / q[1:-1]
    L = np.diag(a[1:] + a[:-1]) - np.diag(a[1:-1], 1) - np.diag(a[1:-1], -1)
    sq = np.sqrt(bmass)
    eig, E = np.linalg.eigh(L / sq[:, None] / sq[None, :])
    assert eig.min() > 0
    modes = E.T @ (sq * (inlet_stream(q * q) - base)[1:-1])
    lam = np.sqrt(eig)
    xi = X[:nend, None]
    psi[:nend, 1:-1] += (
        (
            np.exp(-xi * lam)
            * (-np.expm1(-2 * (X[nend] - xi) * lam))
            / (-np.expm1(-2 * X[nend] * lam))
            * modes
        )
        @ E.T
    ) / sq
    psi[0] = inlet_stream(q * q)
    psi[:, 0] = 0
    psi[:, -1] = m
    assert np.diff(psi, axis=1).min() > -1e-15
    print("Product mass fractions", dict(zip(g.species_names, Y)))
    # Vectorized NASA-7 enthalpy including formation terms; solve h+|G/rho|^2/2=h0.
    Rk = ct.gas_constant / w
    Rm = Rk @ Yi
    coef = np.array([s.thermo.coeffs for s in g.species()])
    assert np.all(coef[:, 0] == 1000)
    lo = (coef[:, 8:14].T * Rk) @ Yi
    hi = (coef[:, 1:7].T * Rk) @ Yi
    V = G * (Rm / P)[:, None]
    v2 = np.sum(V**2, axis=1)
    T = np.full(N, 1500.0)
    for it in range(10):
        a, b, c, d, e, l = np.where(T[None, :] > 1000, hi, lo)
        h = l + T * (a + T * (b / 2 + T * (c / 3 + T * (d / 4 + T * e / 5))))
        cp = a + T * (b + T * (c + T * (d + T * e)))
        err = h + v2 * T * T / 2 - ht
        T -= err / (cp + v2 * T)
    rho = P / (Rm * T)
    U = np.column_stack([V * T[:, None], np.zeros(N)])
    M = U[:, 0] / np.sqrt(cp / (cp - Rm) * Rm * T)
    print("T range, h error", T.min(), T.max(), max(abs(err)))
    assert max(abs(err)) < 1e-4 and T.min() > 250 and T.max() < 5000
    assert max(abs(T[o] - 278)) < 1e-6 and max(abs(T[f] - 269)) < 1e-6
    for i in np.linspace(0, N - 1, 401, dtype=int):
        g.TPY = T[i], P[i], Yi[:, i]
        assert (
            abs(g.enthalpy_mass + np.dot(U[i], U[i]) / 2 - ht[i]) < 0.001
            and abs(g.density / rho[i] - 1) < 1e-9
        )
    for loc in [0, 5, 25, 75, 150, 290, 303.5, 305, 310]:
        i = abs(tx - loc).argmin()
        j = idx[i]
        print(
            "station",
            tx[i],
            P[j[0]] / 1e5,
            "T",
            T[j].min(),
            T[j].max(),
            "Ux",
            U[j, 0].min(),
            U[j, 0].max(),
            "M",
            M[j].min(),
            M[j].max(),
        )
    print("max chamber Mach", M[idx[tx < 290]].max())
    assert (
        max(
            abs(
                np.sum(
                    rho[idx] * U[idx, 0] * A[:, None] * weights / sum(weights), axis=1
                )
                / m
                - 1
            )
        )
        < 1e-10
    )
    assert (
        min(M[idx[-1]]) > 1
        and max(abs(M[idx[(tx > 303.44) & (tx < 304.44)]] - 1).flatten()) < 1e-6
    )
    # A face's directed edge in the negative wedge plane gives the signed
    # streamfunction difference for positive owner-to-neighbour flux.
    stream = np.zeros(len(points))
    stream[sel] = psi
    up = (xp < 0) & (zp <= 0)
    z = rp[up] ** 2
    stream[up] = mdO * np.clip(z / 4, 0, 1) + mdF * np.clip((z - 6.25) / 2.75, 0, 1)
    stream[up] = np.where(
        z < 1e-12,
        0,
        np.where(
            abs(z - 4) < 1e-10,
            mdO,
            np.where(
                abs(z - 6.25) < 1e-10, mdO, np.where(abs(z - 9) < 1e-10, m, stream[up])
            ),
        ),
    )
    boundary = (mesh / "boundary").read_text()
    patches = {
        s: (int(j), int(n))
        for s, n, j in re.findall(
            r"(\w+)\s*\{[^}]*?nFaces\s+(\d+);\s*startFace\s+(\d+);", boundary
        )
    }
    owner = read(mesh / "owner").astype(int)
    nb = read(mesh / "neighbour").astype(int)
    nf = patches["wedgeMinus"][0]
    face = (mesh / "faces").read_text().split("\n(\n")[1].splitlines()[:nf]
    phi = np.zeros(len(owner))
    for i, line in enumerate(face):
        v = list(map(int, line[2:-1].split()))
        for j, a in enumerate(v):
            d = v[j - 1]
            if zp[a] <= 0 and zp[d] <= 0:
                phi[i] = stream[a] - stream[d]
                break
        else:
            raise ValueError((i, v))

    def patch(name):
        j, n = patches[name]
        return phi[j : j + n]

    for k in patches:
        if k not in ("goxInlet", "gch4Inlet", "outlet"):
            assert np.max(abs(patch(k)), initial=0) < 1e-14, k
            patch(k)[:] = 0
    for name, expected in [("goxInlet", -mdO), ("gch4Inlet", -mdF), ("outlet", m)]:
        print(name, len(patch(name)), 72000 * patch(name).sum())
        assert abs(patch(name).sum() / expected - 1) < 1e-10
        assert np.all(patch(name) * expected > 0)
    div = np.bincount(owner, phi) - np.bincount(nb, phi[: len(nb)], minlength=N)
    print("cell net mass kg/s max and absolute sum", max(abs(div)), sum(abs(div)))
    assert sum(abs(div)) < 1e-10
    # Check mass transport in each section, including the injector-to-chamber joins.
    ii = np.where(abs(x[owner[: len(nb)]] - x[nb]) > 0.015)[0]
    assert np.min(phi[ii] * np.sign(x[nb[ii]] - x[owner[ii]])) > -1e-15
    J = 1.5 * (0.05 * np.maximum(10, np.linalg.norm(U, axis=1))) ** 2
    D = np.full(N, 0.01354055)
    D[o] = 0.004
    D[f] = 0.001
    eps = 0.09**0.75 * J**1.5 / (0.07 * D)
    # Preserve the supplied boundary types and update the inlet values.
    fields = dict(
        U=U,
        p=P,
        T=T,
        k=J,
        epsilon=eps,
        nut=0.0,
        alphat=0.0,
        **dict(zip(g.species_names, Yi)),
    )

    def write(f, a):
        if np.isscalar(a):
            f.write("uniform %.17g;\n" % a)
            return
        assert np.isfinite(a).all()
        vector = a.ndim == 2
        f.write(
            "nonuniform List<%s>\n%d\n(\n" % ("vector" if vector else "scalar", len(a))
        )
        np.savetxt(f, a, fmt="(%.16g %.16g %.16g)" if vector else "%.16g")
        f.write(")\n;\n")

    for name, values in fields.items():
        s = (template / name).read_text()
        with (dst / name).open("w") as fp:
            fp.write(s.split("internalField")[0] + "internalField ")
            write(fp, values)
            bc = "boundaryField" + s.split("boundaryField")[1]
            for key, rate, u, mask in [
                ("goxInlet", mdO, vel[0], o),
                ("gch4Inlet", mdF, vel[1], f),
            ]:
                if name == "U":
                    bc, count = re.subn(
                        r"(" + key + r"\s*\{)[^}]+}",
                        lambda m: m[1]
                        + "\n        type flowRateInletVelocity;\n        massFlowRate constant %.17g;\n        rho rho;\n        value uniform (%.16g 0 0);\n    }"
                        % (rate, u),
                        bc,
                    )
                    assert count == 1
                if name in ("k", "epsilon"):
                    bc, count = re.subn(
                        r"(" + key + r"\s*\{[^}]*?value\s+uniform\s+)[^;]+;",
                        lambda m: m[1] + "%.16g;" % values[mask][0],
                        bc,
                    )
                    assert count == 1
            fp.write(bc)
    with (dst / "phi").open("w") as fp:
        fp.write(
            'FoamFile\n{\n version 2.0;\n format ascii;\n class surfaceScalarField;\n location "0";\n object phi;\n}\ndimensions [1 0 -1 0 0 0 0];\ninternalField '
        )
        write(fp, phi[: len(nb)])
        fp.write("boundaryField\n{\n")
        for name in patches:
            kind = (
                "wedge"
                if name.startswith("wedge")
                else "empty" if name == "axis" else "calculated"
            )
            fp.write(
                "    " + name + "\n    {\n        type " + kind + ";\n        value "
            )
            write(
                fp, patch(name) if name in ["goxInlet", "gch4Inlet", "outlet"] else 0.0
            )
            fp.write("    }\n")
        fp.write("}\n")

    assert np.all(P[x < 290] == p)
    assert np.max(abs(T[idx[tx < 290]] - tc)) < 1e-6
    assert np.max(abs(Yi.sum(axis=0) - 1)) < 1e-12

    for field in dst.iterdir():
        field.replace(template / field.name)

    print("TUM time-zero fields and conservative phi are ready.")


def main():
    if not __debug__:
        raise SystemExit("Enable Python assertions for the initialization checks.")
    mesh = case / "constant/polyMesh"
    if (template / "phi").exists() or any(case.glob("processor[0-9]*")):
        raise SystemExit("A flux field or decomposition already exists. Use a fresh TUM case.")
    use_bundled_mesh = mesh.is_dir()
    with tempfile.TemporaryDirectory(prefix=".initialise-", dir=case) as tmp:
        work = Path(tmp)
        (work / "constant").mkdir()
        (work / "0").mkdir()
        shutil.copytree(case / "system", work / "system")
        # Match the original mesh and cell-centre precision without changing
        # the precision of field output during the solver run.
        control = work / "system/controlDict"
        text, count = re.subn(
            r"(?m)^writePrecision\s+\d+;", "writePrecision 13;", control.read_text()
        )
        if count != 1:
            raise ValueError("Missing writePrecision in system/controlDict")
        control.write_text(text)
        if use_bundled_mesh:
            print("Using the supplied constant/polyMesh.", flush=True)
            shutil.copytree(mesh, work / "constant/polyMesh")
        else:
            subprocess.run(["blockMesh"], cwd=work, check=True)
        subprocess.run(
            ["postProcess", "-func", "writeCellCentres", "-time", "0"],
            cwd=work,
            check=True,
        )
        initialise(work)
        if not use_bundled_mesh:
            (work / "constant/polyMesh").rename(mesh)


if __name__ == "__main__":
    main()
