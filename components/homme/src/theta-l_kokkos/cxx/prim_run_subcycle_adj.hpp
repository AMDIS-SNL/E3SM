#ifndef HOMMEXX_PRIM_RUN_SUBCYCLE_ADJ_HPP
#define HOMMEXX_PRIM_RUN_SUBCYCLE_ADJ_HPP

#include "ElementsForcing.hpp"
#include "StateSnapshot.hpp"
#include "TimeLevel.hpp"
#include "Types.hpp"
#include "prim_advec_tracers_remap_adj.hpp"

namespace Homme {

// Adjoint of ONE call of prim_run_subcycle_c (share/cxx/prim_driver.cpp), in the
// configuration in scope for the adjoint: Eulerian tracer transport (transport_alg=0),
// vertically Lagrangian dynamics (rsplit>0), and the standalone (non-CAM/SCREAM) forcing,
// with ftype 0 or 2 (forcing applied, always with adjustment=false) or -1 (no forcing).
// The call runs (see prim_run_subcycle_eulerian in prim_driver.hpp):
//
//   update_tracers_levels
//   tracers_forcing(n0,n0_qdp) + states_forcing(n0)       [if ftype is 0 or 2]
//   rsplit x prim_step (leapfrog update of the dynamics levels in between)
//   update_tracers_levels
//   vertical_remap(np1,np1_qdp)
//   update_q(np1_qdp,np1)
//   leapfrog update of the dynamics levels (so the output is at tl.n0 on exit)
//
// and its adjoint runs the reverse of the blocks:
//
//   update_q_adj -> vertical_remap_adj -> prim_step_adj x rsplit (reversed)
//   -> states_forcing_adj -> tracers_forcing_adj
//
// Each block needs the live fwd state at the point where it starts, so the fwd run
// is first replayed from the checkpoint of the call's entry (PrimRunSubcycleCheckpoint
// below), with the production code (prim_run_subcycle_eulerian<Real>, see
// prim_driver.hpp), capturing a PrimStepCheckpoint at the start of each prim_step
// and a snapshot of the state the remap starts from. The live Elements/Tracers/TimeLevel
// in the Context are clobbered, and restored to the checkpoint on exit (also on error).
// The forcing arrays (fm, ft in ElementsForcing, fq in Tracers) must hold what the
// fwd run used; fvtheta/fphi are recomputed by the replay (as in the fwd run).

// Everything needed to replay a call of prim_run_subcycle_c from its beginning, for the
// Real-typed objects in the Context. It is a superset of a PrimStepCheckpoint: it also
// holds ps_v (read by the moist forcing) and Q (Q of tracer 0 is read by the moist
// forcing, and comes from the update_q of the previous call).
struct PrimRunSubcycleCheckpoint {
  PrimRunSubcycleCheckpoint (const int num_elems, const int qsize);

  // Capture the live state, as the start of the prim_run_subcycle_c call about to be run
  void take ();

  // Overwrite the live state (and TimeLevel) with the captured one
  void restore () const;

  // The TimeLevel the call sees after its first update_tracers_levels, i.e., the one
  // the forcing and the first prim_step see. In particular, entry_time_level().n0_qdp is the
  // slot the call reads its tracers from.
  TimeLevel entry_time_level () const;

  TimeLevel           tl = {};   // TimeLevel at the call entry
  StateSnapshot       state;     // Dynamics state and ps_v, at tl.n0
  TracersQdpAdjView   qdp;       // Tracers, at entry_time_level().n0_qdp
  TracersQdpAdjView   Q;         // Mixing ratios
  int                 qsize;
};

// Computes the adjoint of ONE call of prim_run_subcycle_c(dt), starting from the
// checkpoint of the state at its entry.
//
//   in : adj_state  = dJ/d(dynamics state and ps_v after the call); adj_state.ps_v
//                     must be allocated (the remap outputs ps_v)
//        adj_qdp    = dJ/d(qdp after the call), first qsize tracers
//        adj_Q      = dJ/d(Q after the call), first qsize tracers
//   out: adj_state  = dJ/d(dynamics state and ps_v at the call entry)
//        adj_qdp    = dJ/d(qdp at the call entry)
//        adj_Q      = dJ/d(Q at the call entry) (nonzero only for tracer 0, moist runs)
//        dJ_dforcing.m_fm and .m_ft += dJ/dfm, dJ/dft
//        dJ_dfq                     += dJ/dfq, first qsize tracers
// The state/qdp/Q adjoints are overwritten in place. The forcing adjoints are accumulated,
// so that the caller can zero them once and accumulate across calls. fvtheta and fphi
// are not inputs of the call (the forcing computes them from ft and fq), so
// dJ_dforcing.m_fvtheta/m_fphi are not touched.
//
// "After the call" is the state prim_run_subcycle_c leaves at tl.n0 (and the qdp in
// the slot the remap wrote, np1_qdp of the call's last update_tracers_levels).
//
// Assumes (checked, before anything is modified): ScalarValue=Real, transport_alg=0,
// rsplit>0 with dt_remap_factor=rsplit*dt_tracer_factor, ttype10_imex, limiter_option=9,
// nu_p=0, hypervis_scaling=0, nu_top<=0, no 3D turbulence, no prescribed wind, qsize>0
// (matching the checkpoint's), ftype in {-1,0,2}, a standalone build, and a checkpoint
// taken with nstep a multiple of dt_tracer_factor (as in a run). The Context must hold
// everything the fwd code (prim_run_subcycle_eulerian<Real>) and the adjoint blocks
// need (see prim_step_adj.hpp, vertical_remap_adj.hpp and tracers_forcing_adj.hpp).
void prim_run_subcycle_adj (const Real dt,
                            const PrimRunSubcycleCheckpoint& ckpt,
                            StateSnapshot& adj_state,
                            TracersQdpAdjView& adj_qdp,
                            TracersQdpAdjView& adj_Q,
                            ElementsForcingST<Real>& dJ_dforcing,
                            TracersQdpAdjView& dJ_dfq);

} // namespace Homme

#endif // HOMMEXX_PRIM_RUN_SUBCYCLE_ADJ_HPP
