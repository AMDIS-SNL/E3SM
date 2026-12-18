/********************************************************************************
 * HOMMEXX 1.0: Copyright of Sandia Corporation
 * This software is released under the BSD license
 * See the file 'COPYRIGHT' in the HOMMEXX/src/share/cxx directory
 *******************************************************************************/

#ifndef HOMMEXX_TRACERS_FORCING_ADJ_HPP
#define HOMMEXX_TRACERS_FORCING_ADJ_HPP

#include "ElementsForcing.hpp"
#include "StateSnapshot.hpp"
#include "prim_advec_tracers_remap_adj.hpp"
#include "Types.hpp"

namespace Homme {

// Adjoint of ForcingFunctor::tracers_forcing(dt,np1,np1_qdp,adjustment=false,use_moisture),
// the first half of apply_cam_forcing in the standalone (non-CAM/SCREAM) build. Reverse it
// after ForcingFunctor::states_forcing_adj, which deposits the dJ/dfvtheta and dJ/dfphi
// this routine consumes.
//
// What the fwd reads and writes (per column, adjustment=false):
//   reads : dp3d, ps_v, vtheta_dp, phinh_i (at np1), qdp(np1_qdp) and fq of the first qsize
//           tracers, Q of tracer 0 (moist only), and ft
//   writes: qdp(np1_qdp) and Q of the first qsize tracers, fvtheta and fphi, and, if
//           use_moisture, ps_v and dp3d (at np1). v, w_i, vtheta_dp and phinh_i are not
//           modified.
//
// Implementation: the fwd is replayed on Dx-Fad copies (DxFadTypeForcing) of the Context's
// live (Real) data, holding only the first tracer, using the templated fwd code
// (ForcingFunctorST<DxFadTypeForcing>). This gives the full column Jacobian of the coupled
// part (dp3d, ps_v, vtheta_dp, phinh_i, qdp/Q/fq of tracer 0, ft). The update of tracers
// 1..qsize-1 (qdp += clipped dt*fq; Q = qdp/dp3d_new) is differentiated BY HAND, to keep
// the Fad size independent of qsize: if the fwd tracer update (TagTracers in
// ForcingFunctor.hpp, or ForcingFunctorST::clip_fqdt) ever changes, that code must be
// updated too. The only coupling of those tracers to the rest is through dp3d_new (in Q).
//
// The clip of the tracer increment (ForcingFunctorST::clip_fqdt) is differentiated on the
// branch that is active (a subgradient at the kinks): where the clip is inactive, the
// gradient flows to qdp and fq as for qdp += dt*fq; where it sets the increment to 0, it
// flows to qdp only; where it sets qdp to 0, nothing flows back to qdp or fq.
//
//   in : adj_state   = dJ/d(state(np1) after tracers_forcing). adj_state.ps_v must be allocated.
//        adj_qdp     = dJ/d(qdp(np1_qdp) after), first qsize tracers
//        adj_Q       = dJ/d(Q after), first qsize tracers. In the Eulerian chain this Q is
//                      overwritten by update_q before anything reads it, so this is usually 0,
//                      but it is supported for generality.
//        dJ_dforcing.m_fvtheta, m_fphi = dJ/d(fvtheta, fphi computed by tracers_forcing),
//                      as deposited by states_forcing_adj
//   out: adj_state   = dJ/d(state(np1) before). v and w_i pass through unchanged.
//        adj_qdp     = dJ/d(qdp(np1_qdp) before)
//        adj_Q       = dJ/d(Q before): only tracer 0 can be nonzero, and only if use_moisture
//                      (it feeds the previous call's update_q_adj)
//        dJ_dforcing.m_ft += dJ/dft;  m_fvtheta, m_fphi are set to 0 (consumed: the fwd
//                      overwrites them); m_fm is not touched
//        dJ_dfq     += dJ/dfq, first qsize tracers
// Like states_forcing_adj, the forcing adjoints are accumulated (+=), so the caller zeroes
// them once and accumulates across calls.
//
// Preconditions (checked where possible): ScalarValue=Real; adjustment=false (the standalone
// build always calls tracers_forcing with adjustment=false, for both ftypes); qsize>=1 if
// use_moisture. The Context must hold the Real Elements, Tracers, HybridVCoord and
// SimulationParams with the data as tracers_forcing sees them on entry; they are not modified.
// The Dx-Fad ElementsState/ElementsForcing/Tracers are created in the Context (or reused).
void tracers_forcing_adj (const Real dt, const int np1, const int np1_qdp,
                          const bool adjustment, const bool use_moisture,
                          StateSnapshot& adj_state,
                          TracersQdpAdjView& adj_qdp,
                          TracersQdpAdjView& adj_Q,
                          ElementsForcingST<Real>& dJ_dforcing,
                          TracersQdpAdjView& dJ_dfq);

} // namespace Homme

#endif // HOMMEXX_TRACERS_FORCING_ADJ_HPP
