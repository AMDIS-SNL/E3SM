/********************************************************************************
 * HOMMEXX 1.0: Copyright of Sandia Corporation
 * This software is released under the BSD license
 * See the file 'COPYRIGHT' in the HOMMEXX/src/share/cxx directory
 *******************************************************************************/

#include "Context.hpp"
#include "CamForcing.hpp"
#include "ForcingFunctor.hpp"
#include "SimulationParams.hpp"
#include "TimeLevel.hpp"
#include "profiling.hpp"

#include "utilities/MathUtils.hpp"

namespace Homme {

template<typename ST>
static void apply_cam_forcing_tracers(const Real dt, ForcingFunctorST<ST>& ff,
                                      const TimeLevel& tl,
                                      const SimulationParams& p) {
  GPTLstart("ApplyCAMForcing_tracers");

  bool adjustment = false;

  if ( p.ftype == ForcingAlg::FORCING_0) adjustment = false;

//standalone homme and ftype2
#if !defined(CAM) && !defined(SCREAM)
  if ( p.ftype == ForcingAlg::FORCING_2) adjustment = false;
#endif
//CAM or SCREAM and ftype2
#if defined(CAM) || defined(SCREAM)
  if ( p.ftype == ForcingAlg::FORCING_2) adjustment = true;
#endif

  ff.tracers_forcing(dt, tl.n0, tl.n0_qdp, adjustment, p.use_moisture);

  GPTLstop("ApplyCAMForcing_tracers"); 
}

template<typename ST>
static void apply_cam_forcing_dynamics(const Real dt, ForcingFunctorST<ST>& ff,
                                       const TimeLevel& tl) {
  GPTLstart("ApplyCAMForcing_dynamics");
  ff.states_forcing(dt, tl.n0);
  GPTLstop("ApplyCAMForcing_dynamics");
}

template<typename ST>
void apply_cam_forcing(const Real dt) {
  const auto& p  = Context::singleton().get<SimulationParams>();
  const auto& tl = Context::singleton().get<TimeLevel>();
  auto& ff = Context::singleton().get<ForcingFunctorST<ST>>();
  apply_cam_forcing_tracers(dt, ff, tl, p);
  apply_cam_forcing_dynamics(dt, ff, tl);
}

void apply_cam_forcing(const Real dt) {
  apply_cam_forcing<ScalarValue>(dt);
}

void apply_cam_forcing_tracers(const Real dt) {
  const auto& p  = Context::singleton().get<SimulationParams>();
  const auto& tl = Context::singleton().get<TimeLevel>();
  auto& ff = Context::singleton().get<ForcingFunctor>();
  apply_cam_forcing_tracers(dt, ff, tl, p);
}

void apply_cam_forcing_dynamics(const Real dt) {
  const auto& tl = Context::singleton().get<TimeLevel>();
  auto& ff = Context::singleton().get<ForcingFunctor>();
  apply_cam_forcing_dynamics(dt, ff, tl);
}

template void apply_cam_forcing<Real> (const Real);
#ifdef HOMMEXX_ENABLE_FAD_TYPES
template void apply_cam_forcing<DpFadType> (const Real);
#endif

} // namespace Homme
