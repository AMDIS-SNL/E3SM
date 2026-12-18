"""Python driver of chained pyhommexx.forward calls with NN forcing, and its adjoint.

- ForcingChain (numpy): M calls with forcing w_m*F, and the reverse sweep giving dJ/dF.
- homme_chain / HommeChainFunction (torch, optional): the torch.autograd.Function wrapper.
  Importing them requires torch.
"""

from .chain import FORCING_NAMES, OUTPUT_NAMES, STATE_NAMES, ForcingChain

__all__ = ["FORCING_NAMES", "OUTPUT_NAMES", "STATE_NAMES", "ForcingChain"]

try:
    from .torch_function import HommeChainFunction, homme_chain  # noqa: F401
    __all__ += ["HommeChainFunction", "homme_chain"]
except ImportError:
    pass
