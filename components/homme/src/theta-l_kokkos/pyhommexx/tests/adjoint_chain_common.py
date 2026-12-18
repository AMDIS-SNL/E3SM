"""Shared setup for the pyhommexx adjoint-chain tests.

Each test runs in its own process (pyhommexx can be initialized only once per process),
in the current working directory, where it writes its namelist.
"""

import argparse
import pathlib
import sys

import numpy as np

# The namelist of the tests: a small mesh, in the configuration the adjoint supports
# (ttype10, limiter 9, Eulerian transport, rsplit>0, constant HV, no sponge; nu_p is set
# to 0 via set_params, since the namelist checks require nu_p>0).
NAMELIST = """&ctl_nl
vthreads          = 1
NThreads          = 1
partmethod        = 4
topology          = "cube"
test_case         = "jw_baroclinic"
u_perturb         = 1
rotate_grid       = 0
ne                = 2
qsize             = {qsize}
moisture          = "{moisture}"
nmax              = 1
statefreq         = 9999
disable_diagnostics = .true.
restartfreq       = 43200
restartfile       = "./R0001"
runtype           = 0
mesh_file         = '/dev/null'
tstep             = {tstep}
rsplit            = {rsplit}
qsplit            = {qsplit}
integration       = "explicit"
smooth            = 0
nu                = 7e15
nu_div            = 7e15
nu_p              = 7e15
nu_q              = 7e15
nu_s              = -1
nu_top            = 0
se_ftype          = 0
limiter_option    = 9
vert_remap_q_alg  = 10
hypervis_scaling  = 0
hypervis_order    = 2
hypervis_subcycle = 1
hypervis_subcycle_tom = 0
theta_hydrostatic_mode = .false.
theta_advect_form = 1
tstep_type        = 10
/
&vert_nl
vfile_mid = '{vcoord_dir}/sabm-{nlev}.ascii'
vfile_int = '{vcoord_dir}/sabi-{nlev}.ascii'
/
&analysis_nl
output_type = 'none'
/
"""


def parse_args(description, extra=None):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--pyhommexx-dir", required=True, help="Folder with the pyhommexx module")
    p.add_argument("--chain-dir", required=True, help="Folder with the pyhommexx_chain package")
    p.add_argument("--vcoord-dir", required=True, help="Folder with the sab[mi]-<nlev>.ascii files")
    p.add_argument("--nlev", type=int, required=True, help="PYHOMMEXX_NLEV of the build")
    p.add_argument("--moist", action="store_true", help="Run with moisture (use_moisture)")
    p.add_argument("--seed", type=int, default=0, help="Random seed (0: pick one)")
    p.add_argument("--num-calls", type=int, default=2, help="M, the number of calls of the chain")
    p.add_argument("--ftype", type=int, default=0, choices=(-1, 0, 2),
                   help="Forcing type (set via set_params; -1: no forcing)")
    if extra is not None:
        extra(p)
    return p.parse_args()


def init_model(args, dtypes=("real",), set_params=None):
    """Write the namelist, init pyhommexx and the model, and enable the adjoint.

    Returns (ph, params, rng, seed)."""
    sys.path.insert(0, args.pyhommexx_dir)
    sys.path.insert(0, args.chain_dir)
    from mpi4py import MPI  # noqa: F401  (must be imported before pyhommexx)
    import pyhommexx as ph

    seed = args.seed if args.seed != 0 else int(np.random.default_rng().integers(1, 2**31))
    print(f"seed: {seed}", flush=True)
    rng = np.random.default_rng(seed)

    nml = pathlib.Path("namelist.nl")
    nml.write_text(NAMELIST.format(qsize=3, moisture="moist" if args.moist else "dry",
                                   tstep=300, rsplit=2, qsplit=2,
                                   vcoord_dir=args.vcoord_dir, nlev=args.nlev))

    ph.init_session(do_print_to_screen=False)
    for d in dtypes:
        ph.enable_scalar_type(d)
    ph.read_params(str(nml))
    p = {"alloc_sphere_coords": True, "nu_p": 0.0, "ftype": args.ftype}
    if set_params is not None:
        p.update(set_params)
    ph.set_params(p)
    ph.model_init()
    ph.enable_adjoint()
    params = ph.get_params()
    params["tstep"] = 300.0
    return ph, params, rng, seed


class SmoothFields:
    """Random fields that are smooth functions of (lat, lon, level).

    Directions of differentiation must be continuous across elements (the copies of a
    shared GLL node must have the same value): see the pyhommexx README."""

    def __init__(self, ph, rng):
        n = ph.get_nelemd()
        npts = ph.get_params()["np"]
        self.lat = np.zeros((n, npts, npts))
        self.lon = np.zeros((n, npts, npts))
        ph.get_dyn_latlon(self.lat, self.lon)
        self.rng = rng

    def scalar(self, nlev):
        """Shape (nelem, np, np, nlev), values in about [-1, 1]."""
        r = self.rng
        lat, lon = self.lat[..., None], self.lon[..., None]
        z = (np.arange(nlev) + 0.5) / nlev
        f = np.zeros(self.lat.shape + (nlev,))
        for _ in range(4):
            a = r.uniform(-1, 1)
            m = r.integers(0, 3)
            f += a * (np.cos(lat) ** m) * np.cos(m * lon + r.uniform(0, 2 * np.pi)) \
                * np.sin(np.pi * (r.uniform(0.5, 2.5) * z + r.uniform(0, 1)))
        return f / 2

    def stack(self, k, nlev):
        """Shape (nelem, k, np, np, nlev)."""
        return np.stack([self.scalar(nlev) for _ in range(k)], axis=1)


class Objective:
    """J = sum of smooth weights times: u, v, w, theta = vtheta_dp/dp (a nonlinear diagnostic),
    qdp and qv. J touches dynamics, tracers and a diagnostic, and its gradient is coded here
    (seeds()), so it can be checked without torch."""

    def __init__(self, fields, out):
        nlev = out["u"].shape[-1]
        nlevp = out["w"].shape[-1]
        qsize = out["qdp"].shape[1]
        # Scale each term by the typical size of its field, so that they all matter
        def wt(f, x):
            return f / max(np.abs(x).mean(), 1e-30) / x.size
        self.a = {
            "u": wt(fields.scalar(nlev), out["u"]),
            "v": wt(fields.scalar(nlev), out["v"]),
            "w": wt(fields.scalar(nlevp), out["w"]),
            "theta": wt(fields.scalar(nlev), out["vtheta_dp"] / out["dp"]),
            "qdp": wt(fields.stack(qsize, nlev), out["qdp"]),
            "qv": wt(fields.scalar(nlev), out["qv"]),
        }

    def value(self, out):
        a = self.a
        theta = out["vtheta_dp"] / out["dp"]
        return float(sum(np.sum(a[n] * out[n]) for n in ("u", "v", "w", "qdp", "qv"))
                     + np.sum(a["theta"] * theta))

    def seeds(self, out):
        a = self.a
        s = {n: a[n].copy() for n in ("u", "v", "w", "qdp", "qv")}
        s["vtheta_dp"] = a["theta"] / out["dp"]
        s["dp"] = -a["theta"] * out["vtheta_dp"] / out["dp"] ** 2
        return s


def set_tame_tracers(ph, fields):
    """Replace the test case's tracers by smooth positive ones (moisture-like, Q ~ 0.4-1.2%),
    with Q = qdp/dp as at the start of a call.

    The jw_baroclinic tracers are exactly 0 in large regions, where the tracers limiter
    (0 floor, min/max ties) makes the chain non-differentiable almost everywhere along a
    perturbation of qdp: finite differences then don't converge to anything."""
    params = ph.get_params()
    nelem, npts, nlev, qsize = ph.get_nelemd(), params["np"], params["nlev"], params["qsize"]
    dp = np.zeros((nelem, npts, npts, nlev))
    ph.get_state_var(dp, "dp", "real", 0)
    Q = 0.008 * (1 + 0.5 * fields.stack(qsize, nlev))
    qdp = Q * dp[:, None]
    for slot in (0, 1):
        ph.set_qdp(qdp, "real", slot)
    ph.set_state_var(np.ascontiguousarray(Q[:, 0]), "qv", "real", 0)


def fd_check(name, J_of_h, adj_dd, scale, hs=(1e-4, 3e-5, 1e-5), tol=1e-6):
    """Check the directional derivative adj_dd = <dJ/dx, d> against finite differences.

    The chain is only piecewise smooth (limiters, DIRK Newton tolerance), so a kink may lie
    within some FD steps. So take the best of central, forward and backward differences over
    several steps. The error is measured against scale = sum_i |g_i d_i| rather than
    |sum_i g_i d_i|, which can cancel. Returns True if the check passes."""
    J0 = J_of_h(0.0)
    best = np.inf
    for h in hs:
        Jp = J_of_h(h)
        Jm = J_of_h(-h)
        for fd in ((Jp - Jm) / (2 * h), (Jp - J0) / h, (J0 - Jm) / h):
            best = min(best, abs(fd - adj_dd))
    ok = best <= tol * scale
    print(f"  FD {name}: adjoint {adj_dd:.12e}, best |FD-adj|/scale {best / scale:.3e}"
          f" (scale {scale:.3e}) -> {'PASS' if ok else 'FAIL'}", flush=True)
    return ok


def abs_dot(gs, ds):
    return float(sum(np.sum(np.abs(g * d)) for g, d in zip(gs, ds)))


def dot(gs, ds):
    return float(sum(np.sum(g * d) for g, d in zip(gs, ds)))
