#!/usr/bin/env python3
"""Finite-difference tests of the adjoint of M chained pyhommexx.forward calls (ForcingChain).

For both forcing schedules required by the plan, (i) all at once [1,0,..,0] and (ii) an even
split [1/M,..,1/M], with an objective J touching dynamics, tracers and a diagnostic:
  - dJ/d(initial state, qdp) from the reverse sweep vs finite differences. This exercises the
    chaining of the calls' adjoints (time levels, qdp slots, ordering, sign).
  - dJ/dF: zero, since pyhommexx runs with ftype=-1 (no forcing).
  - after backward, the live state is the one at the end of the chain.
"""

import sys

import numpy as np

import adjoint_chain_common as common


def main():
    args = common.parse_args(__doc__)
    ph, params, rng, seed = common.init_model(args)
    from pyhommexx_chain import ForcingChain

    M = args.num_calls
    dt = params["tstep"]
    nlev = params["nlev"]
    fields = common.SmoothFields(ph, rng)
    common.set_tame_tracers(ph, fields)

    # A smooth forcing (not applied with ftype=-1, but the chain sets it anyway)
    probe = ForcingChain(ph, dt, [1.0] * M)
    shp = probe.forcing_shapes
    F = {"fm": 1e-4 * fields.stack(3, nlev),
         "ft": 1e-5 * fields.scalar(nlev),
         "fq": 1e-9 * (1 + fields.stack(shp["fq"][1], nlev))}

    ok = True
    for name, weights in (("all-at-once", [1.0] + [0.0] * (M - 1)),
                          ("even split", [1.0 / M] * M)):
        print(f"=== schedule {name}: {weights}", flush=True)
        chain = ForcingChain(ph, dt, weights)

        # The chain always starts from the same state: the model's initial one, which
        # checkpoint 0 holds after the first forward
        if ph.get_num_prim_run_subcycle_checkpoints() > 0:
            ph.prim_run_subcycle_checkpoint_restore(0)
        x0 = probe.get_outputs()
        slot0, _ = ph.get_prim_run_subcycle_qdp_slots()

        out = chain.forward(F)
        J = common.Objective(fields, out)
        dJdF, dJdx0 = chain.backward(J.seeds(out))

        # The model is left at the end of the chain
        after = chain.get_outputs()
        same = all(np.array_equal(after[n], out[n]) for n in out)
        print(f"  live state at the end of the chain after backward: {'PASS' if same else 'FAIL'}")
        ok &= same

        # No forcing is applied with ftype=-1
        zero = all(not np.any(dJdF[n]) for n in dJdF)
        print(f"  dJ/dF == 0 (ftype=-1): {'PASS' if zero else 'FAIL'}")
        ok &= zero

        # FD along a smooth relative perturbation of the initial vtheta_dp, u and qdp
        d_vth = x0["vtheta_dp"] * fields.scalar(nlev)
        d_u = 5.0 * fields.scalar(nlev)
        d_qdp = x0["qdp"] * fields.stack(x0["qdp"].shape[1], nlev)

        def J_of_h(h):
            ph.prim_run_subcycle_checkpoint_restore(0)
            ph.set_state_var(x0["vtheta_dp"] + h * d_vth, "vtheta_dp", "real", 0)
            ph.set_state_var(x0["u"] + h * d_u, "u", "real", 0)
            ph.set_qdp(x0["qdp"] + h * d_qdp, "real", slot0)
            return J.value(chain.forward(F, take_checkpoints=False))

        g = (dJdx0["vtheta_dp"], dJdx0["u"], dJdx0["qdp"])
        d = (d_vth, d_u, d_qdp)
        ok &= common.fd_check("dJ/dx0", J_of_h, common.dot(g, d), common.abs_dot(g, d))

        # Seeds on Q only reach the initial state through the dynamics/qdp, never Q itself
        # (Q is recomputed by every call); except for the moist forcing, off here
        q0 = not np.any(dJdx0["Q"])
        print(f"  dJ/dQ0 == 0: {'PASS' if q0 else 'FAIL'}")
        ok &= q0

    ph.finalize()
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
