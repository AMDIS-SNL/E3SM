#!/usr/bin/env python3
"""Finite-difference tests of the adjoint of M chained pyhommexx.forward calls (ForcingChain).

For both forcing schedules required by the plan, (i) all at once [1,0,..,0] and (ii) an even
split [1/M,..,1/M], with an objective J touching dynamics, tracers and a diagnostic:
  - dJ/d(initial state, qdp) from the reverse sweep vs finite differences. This exercises the
    chaining of the calls' adjoints (time levels, qdp slots, ordering, sign).
  - dJ/dF from the reverse sweep vs finite differences, along fm, ft and fq separately (with
    --ftype 0 or 2, set via set_params); or dJ/dF == 0 with --ftype -1 (no forcing).
  - dJ/d(initial Q): nonzero only for tracer 0, and only if the moist forcing is on (it reads Q).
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

    forcing_on = args.ftype in (0, 2)
    assert ph.get_params()["ftype"] == args.ftype

    # A smooth forcing (with |dt_remap*fq| ~ 1e-4 of qdp, far from the qdp>=0 clip), and
    # directions. J responds weakly to fq: the fq direction and its FD steps are larger, so that
    # the change of J is well above the noise of the nonlinear solves (~1e-13 relative).
    probe = ForcingChain(ph, dt, [1.0] * M)
    qsize = probe.forcing_shapes["fq"][1]
    def forcing(fq_scale):
        return {"fm": 1e-4 * fields.stack(3, nlev),
                "ft": 1e-4 * fields.scalar(nlev),
                "fq": fq_scale * (1 + fields.stack(qsize, nlev))}
    F = forcing(1e-9)
    dF = forcing(1e-6)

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

        if forcing_on:
            # FD along each forcing field (separately: their contributions can cancel)
            for n in ("fm", "ft", "fq"):
                def J_of_h(h, n=n):
                    ph.prim_run_subcycle_checkpoint_restore(0)
                    Fh = dict(F)
                    Fh[n] = F[n] + h * dF[n]
                    return J.value(chain.forward(Fh, take_checkpoints=False))
                hs = (1e-1, 3e-2, 1e-2) if n == "fq" else (1e-4, 3e-5, 1e-5)
                ok &= common.fd_check(f"dJ/d{n}", J_of_h, common.dot([dJdF[n]], [dF[n]]),
                                      common.abs_dot([dJdF[n]], [dF[n]]), hs=hs)
        else:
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
        # Smaller steps than for F: on some seeds, h=1e-5 is still in the nonlinear range
        ok &= common.fd_check("dJ/dx0", J_of_h, common.dot(g, d), common.abs_dot(g, d),
                              hs=(1e-4, 1e-5, 1e-6))

        # Q is recomputed by every call (update_q), and only the moist forcing reads it
        # (tracer 0's): so only then can dJ/d(initial Q) be nonzero, for tracer 0 only
        if forcing_on and args.moist:
            q0 = np.any(dJdx0["Q"][:, 0]) and not np.any(dJdx0["Q"][:, 1:])
            print(f"  dJ/dQ0 nonzero for tracer 0 only: {'PASS' if q0 else 'FAIL'}")
        else:
            q0 = not np.any(dJdx0["Q"])
            print(f"  dJ/dQ0 == 0: {'PASS' if q0 else 'FAIL'}")
        ok &= q0

    ph.finalize()
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
