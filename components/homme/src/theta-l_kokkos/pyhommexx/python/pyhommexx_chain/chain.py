"""M chained prim_run_subcycle_c calls driven by one forcing F, and their adjoint.

The forcing F = (fm, ft, fq) is the output of a NN, called once every M calls of
prim_run_subcycle_c (pyhommexx.forward). Call m runs with the forcing w_m * F, for a
generic schedule w_1..w_M (e.g., [1,0,...,0] applies F all at once, [1/M,...,1/M] spreads
it evenly). By linearity,

    dJ/dF = sum_m w_m * dJ/d(forcing applied in call m)

so HOMME only needs the adjoint of one call (pyhommexx.prim_run_subcycle_adj), which
returns dJ/d(forcing applied in that call); the weighting and the sum are done here.

The forward run keeps one in-memory checkpoint per call (taken right before it), and the
reverse sweep runs the calls' adjoints from the last to the first, on the real (double)
objects. tangent() is the forward-mode counterpart (Jacobian-vector product), on the dpfad
objects, e.g. for dot-product tests of the adjoint.
"""

import numpy as np

# The forcing fields, in the order used by HommeChainFunction (torch_function.py)
FORCING_NAMES = ("fm", "ft", "fq")

# What the chain returns (the state after the M calls), and takes seeds for.
# Dynamics: at the current time level (n0). qdp: the slot the next call reads.
# qv: Q of the first tracer (the only Q the model reads, in moist runs).
STATE_NAMES = ("u", "v", "w", "vtheta_dp", "phi", "dp")
OUTPUT_NAMES = STATE_NAMES + ("qdp", "qv")


class ForcingChain:
    """Driver of M chained pyhommexx.forward(dt) calls, with forcing w_m * F in call m.

    Requires pyhommexx.enable_adjoint() (after model_init) for the adjoint, and the
    configuration Homme::prim_run_subcycle_adj supports (see its docs). The forcing is only
    applied if the model's ftype is 0 or 2 (with ftype=-1, dJ/dF is 0).

    Usage:
        chain = ForcingChain(pyhommexx, dt, weights)
        out = chain.forward(F)            # F, out: dicts of numpy arrays
        dJdF, dJdx0 = chain.backward(seeds)
        out, dout = chain.tangent(F, dF, dx0)   # needs the dpfad scalar type
    """

    def __init__(self, ph, dt, weights):
        self.ph = ph
        self.dt = float(dt)
        self.weights = [float(w) for w in weights]
        if len(self.weights) < 1:
            raise ValueError("ForcingChain: the schedule needs at least one weight")

        params = ph.get_params()
        nelem = ph.get_nelemd()
        npts = params["np"]
        nlev = params["nlev"]
        nlevp = nlev + 1
        self.qsize = params["qsize"]
        if self.qsize < 1:
            raise ValueError("ForcingChain: the adjoint requires qsize>0")

        self.forcing_shapes = {
            "fm": (nelem, 3, npts, npts, nlev),
            "ft": (nelem, npts, npts, nlev),
            "fq": (nelem, self.qsize, npts, npts, nlev),
        }
        self.output_shapes = {
            "u": (nelem, npts, npts, nlev),
            "v": (nelem, npts, npts, nlev),
            "w": (nelem, npts, npts, nlevp),
            "vtheta_dp": (nelem, npts, npts, nlev),
            "phi": (nelem, npts, npts, nlevp),
            "dp": (nelem, npts, npts, nlev),
            "qdp": (nelem, self.qsize, npts, npts, nlev),
            "qv": (nelem, npts, npts, nlev),
        }
        self._F = None

    @property
    def num_calls(self):
        return len(self.weights)

    # ------------------------------------------------------------------ forward
    def forward(self, F, take_checkpoints=True):
        """Run the M calls from the current live state, call m with forcing w_m*F.

        F is a dict with the keys fm, ft, fq (shapes as in pyhommexx.get_forcing). With
        take_checkpoints=True (needed by backward), checkpoint m is taken right before call m,
        and checkpoint M at the end (backward restores it, so that the model can continue from
        the end of the chain). Returns the state after the M calls (see get_outputs).
        """
        F = self._check_forcing(F)
        ph = self.ph
        for m, w in enumerate(self.weights):
            self._set_forcing(F, w)
            if take_checkpoints:
                ph.prim_run_subcycle_checkpoint_take(m)
            ph.forward(self.dt)
        if take_checkpoints:
            ph.prim_run_subcycle_checkpoint_take(self.num_calls)
            self._F = F
        return self.get_outputs()

    def get_outputs(self):
        """The live state, as a dict with the keys of OUTPUT_NAMES (fresh numpy arrays)."""
        ph = self.ph
        out = {}
        for n in STATE_NAMES:
            out[n] = np.zeros(self.output_shapes[n])
            ph.get_state_var(out[n], n, "real", 0)
        slot, _ = ph.get_prim_run_subcycle_qdp_slots()
        out["qdp"] = np.zeros(self.output_shapes["qdp"])
        ph.get_qdp(out["qdp"], "real", slot)
        out["qv"] = np.zeros(self.output_shapes["qv"])
        ph.get_state_var(out["qv"], "qv", "real", 0)
        return out

    # ----------------------------------------------------------------- backward
    def backward(self, seeds):
        """Reverse sweep of the last forward(F) run.

        seeds: dict with dJ/d(output) for any subset of OUTPUT_NAMES (missing = 0).
        Returns (dJdF, dJdx0):
          dJdF : dict fm, ft, fq with dJ/dF = sum_m w_m * dJ/d(forcing of call m)
          dJdx0: dict with dJ/d(state at the start of the chain), for STATE_NAMES, ps, qdp
                 (at the slot the first call read) and Q (all qsize tracers)
        On exit, the live state is the one at the end of the chain (checkpoint M), and the
        forcing arrays hold w_{M-1}*F, as after forward.
        """
        if self._F is None:
            raise RuntimeError("ForcingChain.backward: call forward(F) (with checkpoints) first")
        ph = self.ph

        # Seeds: dJ/d(state after the last call)
        ph.zero_adj_state()
        ph.zero_adj_qdp()
        ph.zero_adj_Q()
        for n, g in seeds.items():
            if g is None:
                continue
            if n not in OUTPUT_NAMES:
                raise ValueError(f"ForcingChain.backward: unknown seed '{n}'")
            g = np.ascontiguousarray(g, dtype=np.float64)
            if g.shape != self.output_shapes[n]:
                raise ValueError(f"ForcingChain.backward: seed '{n}' has shape {g.shape},"
                                 f" expected {self.output_shapes[n]}")
            if n in STATE_NAMES:
                ph.set_adj_state_var(g, n)
            elif n == "qdp":
                ph.set_adj_qdp(g)
            else:
                # qv is Q of the first tracer
                aq = np.zeros(self.forcing_shapes["fq"])
                aq[:, 0] = g
                ph.set_adj_Q(aq)

        dJdF = {n: np.zeros(s) for n, s in self.forcing_shapes.items()}
        tmp = {n: np.zeros(s) for n, s in self.forcing_shapes.items()}
        for m in reversed(range(self.num_calls)):
            w = self.weights[m]
            # The adjoint of call m needs the forcing it used. Its forcing adjoints are
            # accumulated by HOMME, so zero them to get those of this call alone.
            self._set_forcing(self._F, w)
            ph.zero_forcing_adj()
            ph.prim_run_subcycle_adj(self.dt, m)
            if w != 0.0:
                for n in FORCING_NAMES:
                    ph.get_forcing_adj(tmp[n], n)
                    dJdF[n] += w * tmp[n]

        dJdx0 = {}
        for n in STATE_NAMES + ("ps",):
            shape = self.output_shapes["dp"][:3] if n == "ps" else self.output_shapes[n]
            dJdx0[n] = np.zeros(shape)
            ph.get_adj_state_var(dJdx0[n], n)
        dJdx0["qdp"] = np.zeros(self.forcing_shapes["fq"])
        ph.get_adj_qdp(dJdx0["qdp"])
        dJdx0["Q"] = np.zeros(self.forcing_shapes["fq"])
        ph.get_adj_Q(dJdx0["Q"])

        # Leave the model at the end of the chain
        ph.prim_run_subcycle_checkpoint_restore(self.num_calls)
        self._set_forcing(self._F, self.weights[-1])
        return dJdF, dJdx0

    # ------------------------------------------------------------------ tangent
    def tangent(self, F, dF, dx0=None):
        """Forward-mode derivative of the chain from the current live state, along dF and dx0.

        Runs the M calls on the dpfad objects (pyhommexx.forward(dt,'dpfad')), starting from a copy
        of the real state, with forcing w_m*F and its derivative w_m*dF in call m. dx0: optional
        dict of derivatives of the initial state, with keys among STATE_NAMES, 'ps', 'qdp' (at the
        slot the first call reads) and 'qv' (Q of the first tracer). Returns (out, dout): the
        outputs (dict as in get_outputs, from the dpfad values) and their derivatives.
        Requires enable_scalar_type('dpfad') before model_init. Like forward, it leaves the model
        at the end of the chain (the real state is overwritten with the dpfad values).
        No checkpoints are taken.
        """
        ph = self.ph
        F = self._check_forcing(F)
        dF = self._check_forcing(dF)
        nder = ph.get_params()["dp_sfad_size"]

        def with_der(a):
            d = np.zeros(a.shape + (nder,))
            d[..., 0] = a
            return d

        # Initial values (derivatives reset to 0), and derivatives
        ph.copy_state("real", "dpfad")
        slot_in, _ = ph.get_prim_run_subcycle_qdp_slots()
        for n, d in (dx0 or {}).items():
            d = np.ascontiguousarray(d, dtype=np.float64)
            if n == "qdp":
                ph.set_qdp_dp_sens(with_der(d), slot_in)
            elif n in STATE_NAMES or n in ("ps", "qv"):
                ph.set_state_var_dp_sens(with_der(d), n, 0)
            else:
                raise ValueError(f"ForcingChain.tangent: unknown initial-state derivative '{n}'")

        for w in self.weights:
            for n in FORCING_NAMES:
                ph.set_forcing(np.ascontiguousarray(w * F[n]), n, "dpfad")
                ph.set_forcing_dp_sens(with_der(w * dF[n]), n)
            ph.forward(self.dt, "dpfad")

        out, dout = {}, {}
        for n in STATE_NAMES + ("qv",):
            shape = self.output_shapes[n]
            out[n] = np.zeros(shape)
            ph.get_state_var(out[n], n, "dpfad", 0)
            d = np.zeros(shape + (nder,))
            ph.get_state_var_dp_sens(d, n, 0)
            dout[n] = d[..., 0]
        slot, _ = ph.get_prim_run_subcycle_qdp_slots()
        out["qdp"] = np.zeros(self.output_shapes["qdp"])
        ph.get_qdp(out["qdp"], "dpfad", slot)
        d = np.zeros(self.output_shapes["qdp"] + (nder,))
        ph.get_qdp_dp_sens(d, slot)
        dout["qdp"] = d[..., 0]

        # The time levels have moved to the end of the chain: bring the real state there too
        ph.copy_state("dpfad", "real")
        return out, dout

    # ------------------------------------------------------------------ helpers
    def _check_forcing(self, F):
        out = {}
        for n in FORCING_NAMES:
            if n not in F:
                raise ValueError(f"ForcingChain: missing forcing '{n}'")
            a = np.array(F[n], dtype=np.float64, copy=True, order="C")
            if a.shape != self.forcing_shapes[n]:
                raise ValueError(f"ForcingChain: forcing '{n}' has shape {a.shape},"
                                 f" expected {self.forcing_shapes[n]}")
            out[n] = a
        return out

    def _set_forcing(self, F, w):
        for n in FORCING_NAMES:
            self.ph.set_forcing(np.ascontiguousarray(w * F[n]), n, "real")
