"""torch.autograd.Function wrapper of ForcingChain.

HOMME produces dJ/dF; PyTorch takes it from there (dJ/dTheta = NN.backward(dJ/dF)).
Typical use, with a NN that outputs F = (fm, ft, fq):

    fm, ft, fq = nn(inputs)
    out = homme_chain(chain, fm, ft, fq)     # dict of tensors, keys OUTPUT_NAMES
    J = objective(out)                       # any torch code: state, tracers, diagnostics
    J.backward()                             # runs the HOMME reverse sweep

The tensors are copied to/from numpy (float64, on the host).
"""

import numpy as np
import torch

from .chain import FORCING_NAMES, OUTPUT_NAMES


class HommeChainFunction(torch.autograd.Function):
    """forward(chain, fm, ft, fq) -> the state after the chain, as a tuple in OUTPUT_NAMES order.

    backward runs ForcingChain.backward with the incoming gradients as seeds, and returns
    dJ/dfm, dJ/dft, dJ/dfq. The chain object is not differentiated.
    """

    @staticmethod
    def forward(ctx, chain, fm, ft, fq):
        F = {n: t.detach().to("cpu", torch.float64).numpy()
             for n, t in zip(FORCING_NAMES, (fm, ft, fq))}
        out = chain.forward(F)
        ctx.chain = chain
        ctx.devices = tuple((t.device, t.dtype) for t in (fm, ft, fq))
        return tuple(torch.from_numpy(out[n]) for n in OUTPUT_NAMES)

    @staticmethod
    def backward(ctx, *grads):
        seeds = {n: g.detach().to("cpu", torch.float64).numpy()
                 for n, g in zip(OUTPUT_NAMES, grads) if g is not None}
        dJdF, _ = ctx.chain.backward(seeds)
        res = tuple(torch.from_numpy(np.ascontiguousarray(dJdF[n])).to(dev, dt)
                    for n, (dev, dt) in zip(FORCING_NAMES, ctx.devices))
        return (None,) + res


def homme_chain(chain, fm, ft, fq):
    """Differentiable run of the chain: returns a dict {name: tensor} for OUTPUT_NAMES."""
    outs = HommeChainFunction.apply(chain, fm, ft, fq)
    return dict(zip(OUTPUT_NAMES, outs))
