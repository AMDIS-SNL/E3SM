#!/usr/bin/env python3
"""Test of the torch.autograd.Function wrapper of ForcingChain (homme_chain).

A minimal "NN" with 3 weights theta produces F = (theta_0*P_fm, theta_1*P_ft, theta_2*P_fq) for
smooth patterns P. The chain runs with F, J is computed in torch from its outputs (the same
objective as test_adjoint_chain.py: dynamics, tracers and theta = vtheta_dp/dp), and
J.backward() runs the HOMME reverse sweep. Checks:
  - the gradients torch gets for fm, ft, fq are those of ForcingChain.backward with the seeds
    of the objective (computed by hand in numpy);
  - dJ/dtheta vs finite differences in theta.
Exits with code 77 (skipped, for ctest) if torch is not installed.
"""

import sys

import numpy as np

import adjoint_chain_common as common

SKIP = 77


def main():
    try:
        import torch
    except ImportError:
        print("torch not found: skipping")
        return SKIP

    args = common.parse_args(__doc__)
    ph, params, rng, seed = common.init_model(args)
    from pyhommexx_chain import ForcingChain, homme_chain

    torch.manual_seed(seed)
    M = args.num_calls
    dt = params["tstep"]
    nlev = params["nlev"]
    fields = common.SmoothFields(ph, rng)
    common.set_tame_tracers(ph, fields)
    chain = ForcingChain(ph, dt, [1.0 / M] * M)
    qsize = chain.forcing_shapes["fq"][1]

    P = {"fm": torch.from_numpy(1e-4 * fields.stack(3, nlev)),
         "ft": torch.from_numpy(1e-4 * fields.scalar(nlev)),
         "fq": torch.from_numpy(1e-9 * (1 + fields.stack(qsize, nlev)))}

    def nn(theta):
        return theta[0] * P["fm"], theta[1] * P["ft"], theta[2] * P["fq"]

    theta0 = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float64)

    # The model's initial state, to start every run from
    ph.prim_run_subcycle_checkpoint_take(M + 1)

    def restart():
        ph.prim_run_subcycle_checkpoint_restore(M + 1)

    # The objective, in torch (weights from the numpy one)
    restart()
    with torch.no_grad():
        out0 = chain.forward({n: t.numpy() for n, t in zip(("fm", "ft", "fq"), nn(theta0))},
                             take_checkpoints=False)
    Jnp = common.Objective(fields, out0)
    a = {n: torch.from_numpy(w) for n, w in Jnp.a.items()}

    def J_torch(out):
        theta_diag = out["vtheta_dp"] / out["dp"]
        return sum(torch.sum(a[n] * out[n]) for n in ("u", "v", "w", "qdp", "qv")) \
            + torch.sum(a["theta"] * theta_diag)

    # Forward and backward through torch
    restart()
    theta = theta0.clone().requires_grad_(True)
    fm, ft, fq = nn(theta)
    for t in (fm, ft, fq):
        t.retain_grad()
    out = homme_chain(chain, fm, ft, fq)
    J = J_torch(out)
    J.backward()
    print(f"J = {J.item():.12e}, dJ/dtheta = {theta.grad.numpy()}")

    ok = True

    # Same as the numpy driver, with the hand-coded seeds
    restart()
    F = {n: t.detach().numpy() for n, t in zip(("fm", "ft", "fq"), (fm, ft, fq))}
    out_np = chain.forward(F)
    dJdF, _ = chain.backward(Jnp.seeds(out_np))
    for n, t in zip(("fm", "ft", "fq"), (fm, ft, fq)):
        g = t.grad.numpy()
        err = np.abs(g - dJdF[n]).max() / max(np.abs(dJdF[n]).max(), 1e-300)
        good = err < 1e-12
        print(f"  torch vs numpy dJ/d{n}: max rel diff {err:.3e} -> {'PASS' if good else 'FAIL'}")
        ok &= good

    # dJ/dtheta vs FD, one weight at a time (fq: larger steps, see test_adjoint_chain.py)
    def J_of(th):
        restart()
        with torch.no_grad():
            Fh = {n: t.numpy() for n, t in zip(("fm", "ft", "fq"), nn(th))}
        return Jnp.value(chain.forward(Fh, take_checkpoints=False))

    for i, name in enumerate(("fm", "ft", "fq")):
        e = torch.zeros(3, dtype=torch.float64)
        e[i] = 1.0
        hs = (1e2, 3e1, 1e1) if name == "fq" else (1e-3, 3e-4, 1e-4)
        g = theta.grad[i].item()
        # dJ/dtheta_i = <dJ/dF, P>: the cancellation-aware scale is sum |dJ/dF * P|
        scale = common.abs_dot([dJdF[name]], [P[name].numpy()])
        ok &= common.fd_check(f"dJ/dtheta_{i} ({name})", lambda h: J_of(theta0 + h * e), g,
                              scale, hs=hs)

    ph.finalize()
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
