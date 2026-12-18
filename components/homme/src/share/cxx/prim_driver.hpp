/********************************************************************************
 * HOMMEXX 1.0: Copyright of Sandia Corporation
 * This software is released under the BSD license
 * See the file 'COPYRIGHT' in the HOMMEXX/src/share/cxx directory
 *******************************************************************************/

#ifndef HOMMEXX_PRIM_DRIVER_HPP
#define HOMMEXX_PRIM_DRIVER_HPP

#include "Types.hpp"

namespace Homme
{

// Optional callbacks for prim_run_subcycle_eulerian, called at the points where the
// adjoint (prim_run_subcycle_adj) needs to capture the live state while it replays the
// fwd run. The default implementations do nothing.
struct PrimRunSubcycleObserver {
  virtual ~PrimRunSubcycleObserver () = default;

  // Right before the r-th prim_step (r=0,...,rsplit-1): the live state and TimeLevel
  // are those prim_step starts from.
  virtual void before_prim_step (const int /* r */) {}

  // Right before vertical_remap: the live state and TimeLevel (np1, np1_qdp)
  // are those the remap starts from.
  virtual void before_remap () {}
};

// The Eulerian-transport branch of prim_run_subcycle_c (prim_driver.cpp), i.e., the
// one taken when !(transport_alg>0 and dt_remap_factor<dt_tracer_factor):
//   update_tracers_levels -> forcing -> rsplit x prim_step -> update_tracers_levels
//   -> vertical_remap -> update_q
// It does NOT include what prim_run_subcycle_c does around it: the diagnostics at the
// start/end of the call, and the final update of the dynamics time levels.
//
// It works on the objects of scalar type ST in the Context, regardless of what
// ScalarValue is (explicitly instantiated for Real, and DpFadType if Fad types are
// enabled). prim_run_subcycle_c uses ST=ScalarValue. For ST!=ScalarValue:
//  - only the theta-l model, and the standalone (non-CAM/SCREAM) forcing, are supported;
//  - compute_diagnostics must be false (Diagnostics is not templated on ST);
//  - the Context must hold a VerticalRemapManagerST<ST> (model init only creates the
//    ScalarValue one), besides the restrictions of prim_step<ST>.
template<typename ST = ScalarValue>
void prim_run_subcycle_eulerian (const Real dt, const bool compute_diagnostics,
                                 PrimRunSubcycleObserver* observer = nullptr);

// Time step of the forcing and of the vertical remap, for a given dynamics time step
Real prim_run_subcycle_dt_remap (const Real dt);

} // namespace Homme

#endif // HOMMEXX_PRIM_DRIVER_HPP
