#!/usr/bin/env python3
"""Dot-product test of the adjoint of M chained pyhommexx.forward calls, against the tangent.

The tangent (ForcingChain.tangent) runs the chain on the dpfad objects, i.e., the forward code
itself (prim_run_subcycle_eulerian<DpFadType>, created at model init), and gives the exact
derivative d(out) of the outputs along directions dF of the forcing and dx0 of the initial
state. The adjoint (ForcingChain.backward) with seeds lambda gives dJ/dF and dJ/dx0 for
J = <lambda, out>. They must satisfy, to round-off,

    <lambda, d(out)> = <dJ/dF, dF> + <dJ/dx0, dx0>

for both schedules, (i) all at once and (ii) an even split. Also checks that the dpfad run
reproduces the values of the real one.
"""

import sys

import numpy as np

import adjoint_chain_common as common


def main():
    args = common.parse_args(__doc__)
    ph, params, rng, seed = common.init_model(args, dtypes=("real", "dpfad"))
    from pyhommexx_chain import ForcingChain, OUTPUT_NAMES

    M = args.num_calls
    dt = params["tstep"]
    nlev = params["nlev"]
    fields = common.SmoothFields(ph, rng)
    common.set_tame_tracers(ph, fields)

    probe = ForcingChain(ph, dt, [1.0] * M)
    qsize = probe.forcing_shapes["fq"][1]
    shapes = probe.output_shapes

    def forcing(fq_scale):
        return {"fm": 1e-4 * fields.stack(3, nlev),
                "ft": 1e-4 * fields.scalar(nlev),
                "fq": fq_scale * (1 + fields.stack(qsize, nlev))}
    F = forcing(1e-9)
    dF = forcing(1e-9)

    x0 = probe.get_outputs()
    ps_shape = shapes["dp"][:3]
    dx0 = {"vtheta_dp": x0["vtheta_dp"] * fields.scalar(nlev),
           "u": 5.0 * fields.scalar(nlev),
           "v": 5.0 * fields.scalar(nlev),
           "dp": 1e-2 * x0["dp"] * fields.scalar(nlev),
           "w": 1e-2 * fields.scalar(nlev + 1),
           "phi": 1e-3 * x0["phi"] * fields.scalar(nlev + 1),
           "ps": 1e2 * fields.scalar(1).reshape(ps_shape),
           "qdp": x0["qdp"] * fields.stack(qsize, nlev),
           "qv": x0["qv"] * fields.scalar(nlev)}

    # Seeds: smooth weights, scaled by the typical size of each output (v and w are 0 initially:
    # use 1 m/s)
    lam = {}
    for n in OUTPUT_NAMES:
        if n == "qdp":
            f = fields.stack(qsize, nlev)
        else:
            f = fields.scalar(shapes[n][-1])
        size = np.abs(x0[n]).mean()
        lam[n] = f / (size if size > 0 else 1.0)

    # The adjoint's dJ/dx0 has Q (all tracers); the tangent's direction is on tracer 0's
    def adj_terms(dJdF, dJdx0):
        g, d = [], []
        for n in ("fm", "ft", "fq"):
            g.append(dJdF[n]); d.append(dF[n])
        for n, dn in dx0.items():
            g.append(dJdx0["Q"][:, 0] if n == "qv" else dJdx0[n]); d.append(dn)
        return g, d

    ok = True
    ph.prim_run_subcycle_checkpoint_take(M + 1)  # the initial state, to start every run from
    for name, weights in (("all-at-once", [1.0] + [0.0] * (M - 1)),
                          ("even split", [1.0 / M] * M)):
        print(f"=== schedule {name}: {weights}", flush=True)
        chain = ForcingChain(ph, dt, weights)

        ph.prim_run_subcycle_checkpoint_restore(M + 1)
        out = chain.forward(F)
        dJdF, dJdx0 = chain.backward(lam)

        ph.prim_run_subcycle_checkpoint_restore(M + 1)
        out_t, dout = chain.tangent(F, dF, dx0)

        diff = max(np.abs(out_t[n] - out[n]).max() / max(np.abs(out[n]).max(), 1e-300) for n in out)
        good = diff < 1e-12
        print(f"  dpfad vs real values: max rel diff {diff:.3e} -> {'PASS' if good else 'FAIL'}")
        ok &= good

        # The model is left at the end of the chain (the dpfad values, copied to real)
        after = chain.get_outputs()
        good = all(np.array_equal(after[n], out_t[n]) for n in out_t)
        print(f"  live real state at the end of the chain after tangent: {'PASS' if good else 'FAIL'}")
        ok &= good

        lhs = common.dot([lam[n] for n in OUTPUT_NAMES], [dout[n] for n in OUTPUT_NAMES])
        g, d = adj_terms(dJdF, dJdx0)
        rhs = common.dot(g, d)
        scale = max(common.abs_dot(g, d),
                    common.abs_dot([lam[n] for n in OUTPUT_NAMES], [dout[n] for n in OUTPUT_NAMES]))
        err = abs(lhs - rhs) / scale
        good = err < 1e-11
        print(f"  <lambda,d(out)> = {lhs:.15e}, <dJ/d(F,x0),d(F,x0)> = {rhs:.15e},"
              f" rel diff {err:.3e} -> {'PASS' if good else 'FAIL'}", flush=True)
        ok &= good

        # The forcing part alone (the main output of the chain's adjoint)
        ph.prim_run_subcycle_checkpoint_restore(M + 1)
        _, dout_F = chain.tangent(F, dF)
        lhs = common.dot([lam[n] for n in OUTPUT_NAMES], [dout_F[n] for n in OUTPUT_NAMES])
        g = [dJdF[n] for n in ("fm", "ft", "fq")]
        d = [dF[n] for n in ("fm", "ft", "fq")]
        rhs = common.dot(g, d)
        err = abs(lhs - rhs) / max(common.abs_dot(g, d), 1e-300)
        good = err < 1e-11
        print(f"  forcing only: rel diff {err:.3e} -> {'PASS' if good else 'FAIL'}", flush=True)
        ok &= good

    ph.finalize()
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
