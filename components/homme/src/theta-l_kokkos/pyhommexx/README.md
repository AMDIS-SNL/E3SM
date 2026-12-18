# Pyhommexx: nanobind-based library to allow calling hommexx from python

In order to build this library, you need nanobind and mpi4py, which can
easily be installed via pip. To build the library, add the following
lines to your cmake configuration script:

  -D CMAKE_C_FLAGS:STRING="-fPIC"                           \
  -D CMAKE_CXX_FLAGS:STRING="-fPIC"                         \
  -D CMAKE_Fortran_FLAGS:STRING="-fPIC"                     \
  -D HOMME_BUILD_PYHOMMEXX:BOOL=ON                          \
  -D PYHOMMEXX_NLEV:STRING=128                              \
  -D PYHOMMEXX_QSIZE:STRING=10                              \

where you can change the value of PYHOMMEXX_NLEV and PYHOMMEXX_QSIZE
to match your desided configuration. Notice that the -fPIC flag is
needed if you are not already building ALL homme libraries as shared.
That's because nanobind ONLY builds a shared library, and in order to
link a static lib to a shared lib, the static lib MUST be built with
the -fPIC flag (for compilers other than GNU, this flag may be different).

Once built, in your python code simply do

import sys
sys.append('/path/to/homme/binary/dir/src/theta-l_kokkos/pyhommexx')
import pyhommexx

and you can later access functions from pyhommexx.

## Forward/adjoint dynamics step

`prim_advance_exp(dt)` and `prim_advance_adj(dt)` are available. The adjoint
currently supports only `time_step_type=10` (ttype10_imex), no `prescribed_wind`,
and requires `-D HOMMEXX_ENABLE_FAD_TYPES:BOOL=ON`. Usage:

    pyhommexx.enable_adjoint()            # after model_init: enables taping, allocs adj state
    pyhommexx.prim_advance_exp(dt)        # n0 -> np1 (no time level rotation); taped
    pyhommexx.set_adj_state_var(seed,'dp')  # seed = dJ/dstate(np1), for each field
    pyhommexx.prim_advance_adj(dt)        # in place: adj state now holds dJ/dstate(n0)
    pyhommexx.get_adj_state_var(out,'dp')

Only the LAST `prim_advance_exp` call is taped, so call `prim_advance_adj`
right after the fwd step it differentiates. Use `update_dynamics_levels()` to
rotate time levels between fwd steps.

## Choosing the scalar type: `dtype`

Python has no templates, so functions that can run on different scalar types take a runtime
`dtype` string (`'real'` or `'dpfad'`) and dispatch to the matching instantiation of the templated
C++ implementation (see `dispatch_dtype` in `impl/pyhommexx_utils.hpp`). The scalar type must have
been enabled with `pyhommexx.enable_scalar_type(dtype)` before `model_init()`. `dpfad` needs
`-D HOMMEXX_ENABLE_FAD_TYPES:BOOL=ON`.

pyhommexx cannot be built with `-D HOMMEXX_ENABLE_FWD_SENS:BOOL=ON` (configuration fails with an error):
that mode aliases `ScalarValue` to a Fad type for the Fortran-driven runs, while here we turn on
`HOMMEXX_ENABLE_FAD_TYPES` and select the scalar type of each call at runtime.

The C++ side does not depend on what `ScalarValue` is: `prim_step<ST>`, `prim_advance_exp<ST>` and
`prim_advec_tracers_remap<ST>` grab the `ST`-typed objects from the Context.
For `ST!=ScalarValue` only `time_step_type=10`, Eulerian tracers transport (`transport_alg=0`),
and no diagnostics are supported. If the adjoint is enabled, its taping of the forward run
is skipped for the calls with a type other than `real`.

## Forward sensitivities and adjoint of `prim_step`

    pyhommexx.enable_scalar_type('real'); pyhommexx.enable_scalar_type('dpfad')
    ... read_params, model_init ...
    pyhommexx.enable_adjoint()                 # also sets up the tracers adjoint, if qsize>0 and transport_alg=0
    slot_in, slot_out = pyhommexx.get_prim_step_qdp_slots()   # BEFORE prim_step
    pyhommexx.set_qdp(qdp0, 'real', slot_in)   # qdp: (nelem,qsize,np,np,nlev)
    pyhommexx.prim_step_checkpoint_take()      # start of the prim_step to differentiate

    # Forward: tangent of the Fad run
    pyhommexx.copy_state('real','dpfad')
    pyhommexx.perturb_state_var('u',delta,1.0,'dpfad')   # seeds d/dp of u0*(1+p*delta)
    pyhommexx.set_qdp_dp_sens(dqdp0,slot_in)
    pyhommexx.prim_step(dt,'dpfad')
    pyhommexx.get_state_var_dp_sens(out,'u')   # d(u at np1)/dp
    pyhommexx.get_qdp_dp_sens(out_q,slot_out)

    # Adjoint, in place, from the Real checkpoint
    pyhommexx.set_adj_state_var(seed,'u'); pyhommexx.set_adj_qdp(seed_q)
    pyhommexx.prim_step_adj(dt)
    pyhommexx.get_adj_state_var(out,'u'); pyhommexx.get_adj_qdp(out_q)

`prim_step_adj` works on the Real-typed objects, so `'real'` must be enabled (it is, unless disabled).
It recomputes the forward run from the checkpoint and restores the live Real state and time levels to the
beginning of the `prim_step` on exit. Note that `prim_step('real')` is NOT needed before it.

### Directions must be continuous across elements

The model's fields are continuous across elements (they are DSS'd): the copies of a GLL node shared by
neighboring elements hold the same value. The directions of the forward run (`delta`, `dqdp0` above), i.e., the
directions you differentiate along, must be continuous too, e.g., smooth functions of (lat, lon, level), or random
fields to which a DSS was applied. Independent random values on each node of each element are not valid directions.

Why it matters: the tracers limiter clips to min/max bounds computed over the node values of an element and its
neighbors, where the copies of a shared node tie exactly. The forward run (`dpfad`) takes the tangent of one of the
tied values, the adjoint routes the gradient to a single winner (the element itself, else the first matching
neighbor; the previous bound, else the first matching point of the column), and a finite difference averages. When the
copies carry the same tangent, all of these agree (to ~1e-12 between `dpfad` and the adjoint, for smooth directions, with
the limiter clipping about a third of the points). When they do not, they can differ by a few percent
(`pyhomme/test_prim_step_adjoint.py` in the pyhommexx repo did, with independent random directions).

The adjoint seeds (covectors, `set_adj_state_var`, `set_adj_qdp`) can be anything.

## Adjoint of chained `forward` calls, and dJ/dF for a NN forcing

A NN outputs the forcing `F = (fm, ft, fq)` once every M calls of `forward(dt)` (one
`prim_run_subcycle_c` call each), and call m runs with `w_m * F`, for a schedule `w_1..w_M`. By
linearity, `dJ/dF = sum_m w_m * dJ/d(forcing of call m)`, so HOMME provides the adjoint of one call,
and the M-loop, the schedule and the sum are done in Python (`python/pyhommexx_chain`).

The forcing is applied only with `ftype` 0 or 2. pyhommexx otherwise runs with `ftype=-1`, whatever
the test case: `read_params` sets the C++ parameters before `model_init` lets the test case set
`test_with_forcing`. So turn it on with `pyhommexx.set_params({'ftype': 0})` (at any time; in the
standalone build, 0 and 2 both apply the forcing once per `forward` call, with `dt_remap`).

C++ bindings (they need `enable_adjoint()`, `qsize>0`, `transport_alg=0`, and the configuration
`Homme::prim_run_subcycle_adj` supports: ttype10, `limiter_option=9`, `nu_p=0`, `hypervis_scaling=0`,
`nu_top<=0`, `rsplit>0`, a single rank):

    pyhommexx.prim_run_subcycle_checkpoint_take(m)   # right before the m-th forward(dt) of the chain
    pyhommexx.forward(dt)
    ...
    # seeds: dJ/d(state after the last call)
    pyhommexx.set_adj_state_var(seed,'u'); pyhommexx.set_adj_qdp(seed_q); pyhommexx.set_adj_Q(seed_Q)
    for m in reversed(range(M)):
        pyhommexx.set_forcing(...)                   # the forcing call m used
        pyhommexx.zero_forcing_adj()
        pyhommexx.prim_run_subcycle_adj(dt,m)        # in place: adjoints now at the start of call m
        pyhommexx.get_forcing_adj(out,'fm')          # dJ/d(forcing of call m); also 'ft', 'fq'

The checkpoints (state, ps, qdp, Q and time levels) are kept in memory, one per call index, until
`clear_prim_run_subcycle_checkpoints()`; `prim_run_subcycle_checkpoint_restore(m)` puts one back.
The adjoint state has one more field than the dynamics state, `ps` (the remap outputs ps, and the
moist forcing reads it). The adjoint Q matters only for tracer 0 in moist runs (the forcing reads it).
`get_prim_run_subcycle_qdp_slots()` returns the qdp slot the next `forward` reads and the one it
writes (the latter is the one the following call reads).

Python driver (numpy; add `python/` to `sys.path`):

    from pyhommexx_chain import ForcingChain
    chain = ForcingChain(pyhommexx, dt, weights)     # e.g. [1,0,..,0] or [1/M,..,1/M]
    out = chain.forward({'fm':fm,'ft':ft,'fq':fq})  # state after the chain: u,v,w,vtheta_dp,phi,dp,qdp,qv
    dJdF, dJdx0 = chain.backward(seeds)              # seeds: dJ/d(out), any subset of the keys

`backward` leaves the model at the end of the chain.

`chain.tangent(F, dF, dx0)` is the forward-mode counterpart: it runs the chain on the `dpfad` objects
(`forward(dt,'dpfad')`, i.e., `prim_run_subcycle_eulerian<DpFadType>`) and returns the outputs and their
derivatives along `dF` and the initial-state directions `dx0` (keys: state names, `ps`, `qdp`, `qv`). It
needs `enable_scalar_type('dpfad')` before `model_init`, which then also creates the `dpfad` vertical
remap and shares the reference states (used by the hyperviscosity) with the `dpfad` state. The derivative
seeds use `set_state_var_dp_sens`, `set_qdp_dp_sens` and `set_forcing_dp_sens`; `get_state_var_dp_sens`
takes a time slice (`tl`, np1 by default; a `forward` call leaves its result at n0). With torch installed, `homme_chain(chain,fm,ft,fq)`
(a `torch.autograd.Function`) returns the outputs as tensors, so that `J.backward()` runs the reverse
sweep and puts `dJ/dF` in the gradients of `fm, ft, fq` (and from there into the NN's weights).

Tests, run by ctest (label `pyhommexx`) if numpy and mpi4py are found: `tests/test_adjoint_chain.py`
(finite-difference checks of dJ/dF and dJ/d(initial state), dry and moist, both schedules), and
`tests/test_adjoint_chain_torch.py` (the `autograd.Function`, with a minimal NN; skipped without torch),
and `tests/test_adjoint_chain_tangent.py` (dot-product test of the adjoint against `chain.tangent`).
Finite-difference checks need smooth perturbations (see above) and tracers away from 0: the
tracers limiter makes the chain non-differentiable where tracers vanish, as in the `jw_baroclinic`
initial condition (the tests replace its tracers with smooth positive ones).
