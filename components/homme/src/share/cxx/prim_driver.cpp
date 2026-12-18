/********************************************************************************
 * HOMMEXX 1.0: Copyright of Sandia Corporation
 * This software is released under the BSD license
 * See the file 'COPYRIGHT' in the HOMMEXX/src/share/cxx directory
 *******************************************************************************/


#include "Context.hpp"
#include "prim_driver.hpp"
#include "prim_step.hpp"
#include "Diagnostics.hpp"
#include "Elements.hpp"
#include "Tracers.hpp"
#include "HybridVCoord.hpp"
#include "SimulationParams.hpp"
#include "TimeLevel.hpp"
#include "ErrorDefs.hpp"
#include "CamForcing.hpp"
#include "profiling.hpp"
#include "update_q.hpp"
#include "VerticalRemapManager.hpp"

#include <type_traits>

namespace Homme
{

extern "C" {

void initialize_dp3d_from_ps_c () {
  // Initialize dp3d from ps
  GPTLstart("tl-sc dp3d-from-ps");

  auto& context = Context::singleton();
  auto& tl = context.get<TimeLevel>();

  Elements& elements = context.get<Elements>();
  HybridVCoord& hvcoord = context.get<HybridVCoord>();
  const auto hybrid_ai_delta = hvcoord.hybrid_ai_delta;
  const auto hybrid_bi_delta = hvcoord.hybrid_bi_delta;
  const auto ps0 = hvcoord.ps0;
  const auto ps_v = elements.m_state.m_ps_v;
  {
    const auto dp3d = elements.m_state.m_dp3d;
    const auto tln0 = tl.n0;
    Kokkos::parallel_for(Kokkos::RangePolicy<ExecSpace> (0,elements.num_elems()*NP*NP*NUM_LEV),
                         KOKKOS_LAMBDA(const int idx) {
      const int ie   = ((idx / NUM_LEV) / NP) / NP;
      const int igp  = ((idx / NUM_LEV) / NP) % NP;
      const int jgp  =  (idx / NUM_LEV) % NP;
      const int ilev =   idx % NUM_LEV;

      dp3d(ie,tln0,igp,jgp,ilev) = hybrid_ai_delta[ilev]*ps0
                                 + hybrid_bi_delta[ilev]*ps_v(ie,tln0,igp,jgp);
    });
  }
  Kokkos::fence();
  GPTLstop("tl-sc dp3d-from-ps");
}

void prim_run_subcycle_c (const Real& dt, int& nstep, int& nm1, int& n0, int& np1, 
                          const int& next_output_step, const int& nsplit_iteration)
{
  GPTLstart("tl-sc prim_run_subcycle_c");

  auto& context = Context::singleton();

  // Get simulation params
  SimulationParams& params = context.get<SimulationParams>();
  params.nsplit_iteration = nsplit_iteration;
  assert(params.params_set);

  const bool independent_time_steps = (params.transport_alg > 0 &&
                                       params.dt_remap_factor < params.dt_tracer_factor);

  // Get time info and compute nstep at the end of this routine
  TimeLevel& tl = context.get<TimeLevel>();
  int nstep_end;
  if (params.dt_remap_factor == 0) {
    // dt_remap_factor = 0 means use eulerian code, not vert. lagrange
    nstep_end = tl.nstep + params.dt_tracer_factor;
  } else {
    nstep_end = tl.nstep + (std::max(params.dt_remap_factor, params.dt_tracer_factor));
  }

  // Check if we need to compute diagnostics or energy.
  const bool compute_diagnostics =
    ( ! params.disable_diagnostics &&
      ( // periodic display to stdout
        nstep_end % params.state_frequency == 0 ||
        // first two time steps
        tl.nstep <= tl.nstep0 + (nstep_end - tl.nstep) ));

  if (compute_diagnostics) {
    Diagnostics& diags = context.get<Diagnostics>();
    diags.run_diagnostics(true,2);
  }

  if ( ! independent_time_steps) {
    prim_run_subcycle_eulerian<ScalarValue>(dt,compute_diagnostics);
  } else { // independent_time_steps
    prim_step_flexible(dt, compute_diagnostics);
  }

  if (compute_diagnostics) {
    Diagnostics& diags = context.get<Diagnostics>();
    diags.run_diagnostics(false,1);
  }

  // Update dynamics time levels
  tl.update_dynamics_levels(UpdateType::LEAPFROG);

  // Update the timelevel info to pass back to fortran
  nstep = tl.nstep;
  nm1   = tl.nm1;
  n0    = tl.n0;
  np1   = tl.np1;

  GPTLstop("tl-sc prim_run_subcycle_c");
}

} // extern "C"

Real prim_run_subcycle_dt_remap (const Real dt)
{
  const auto& params = Context::singleton().get<SimulationParams>();
  // dt_remap_factor = 0 means use eulerian code, not vert. lagrange
  return params.dt_remap_factor == 0 ? dt*params.dt_tracer_factor
                                     : dt*params.dt_remap_factor;
}

template<typename ST>
void prim_run_subcycle_eulerian (const Real dt, const bool compute_diagnostics,
                                 PrimRunSubcycleObserver* observer)
{
  constexpr bool is_sv = std::is_same_v<ST,ScalarValue>;

  auto& context = Context::singleton();
  SimulationParams& params = context.get<SimulationParams>();
  TimeLevel& tl = context.get<TimeLevel>();

  EKAT_REQUIRE_MSG (is_sv or not compute_diagnostics,
      "[prim_run_subcycle_eulerian] Error! Diagnostics are only available for ST=ScalarValue.\n");

  const Real dt_remap = prim_run_subcycle_dt_remap(dt);

  tl.update_tracers_levels(params.dt_tracer_factor);

  // Apply forcing.
#if defined(CAM) || defined(SCREAM)
  if constexpr (is_sv) {
    // CAM and SCREAM support only ftype 0 and 2.
    if (params.ftype == ForcingAlg::FORCING_0){
      apply_cam_forcing_tracers(dt_remap);
    }
    if (params.ftype == ForcingAlg::FORCING_2 && params.nsplit_iteration == 1 ){
      apply_cam_forcing_tracers(dt_remap*params.nsplit);
    }

    apply_cam_forcing_dynamics(dt_remap);
  } else {
    EKAT_ERROR_MSG ("[prim_run_subcycle_eulerian] Error! In CAM/SCREAM builds, only ST=ScalarValue is supported.\n");
  }
#else
  // standalone homme, support ftype0 and ftype2
  // ftype0  = ftype2 if dt_remap>=dt_tracer, but
  // ftype0 != ftype2 for dt_remap<dt_tracer
  if (params.ftype == ForcingAlg::FORCING_0 || 
      params.ftype == ForcingAlg::FORCING_2) {
    if constexpr (is_sv) {
      apply_cam_forcing(dt_remap);
    } else {
#ifdef MODEL_THETA_L
      apply_cam_forcing<ST>(dt_remap);
#else
      EKAT_ERROR_MSG ("[prim_run_subcycle_eulerian] Error! Only ST=ScalarValue is supported for this model.\n");
#endif
    }
  }
#endif

  if (compute_diagnostics) {
    Diagnostics& diags = context.get<Diagnostics>();
    diags.run_diagnostics(true,0);
  }

  // Loop over rsplit vertically lagrangian timesteps
  GPTLstart("tl-sc prim_step-loop");
  if (observer) observer->before_prim_step(0);
  prim_step<ST>(dt,compute_diagnostics);
  for (int r=1; r<params.rsplit; ++r) {
    tl.update_dynamics_levels(UpdateType::LEAPFROG);
    if (observer) observer->before_prim_step(r);
    prim_step<ST>(dt,false);
  }
  GPTLstop("tl-sc prim_step-loop");

  tl.update_tracers_levels(params.dt_tracer_factor);

  if (compute_diagnostics) {
    Diagnostics& diags = context.get<Diagnostics>();
    diags.run_diagnostics(false,3);
  }

  ////////////////////////////////////////////////////////////////////////
  // apply vertical remap
  // always for tracers
  // if rsplit>0:  also remap dynamics and compute reference level ps_v
  ////////////////////////////////////////////////////////////////////////
  if (observer) observer->before_remap();
  GPTLstart("tl-sc vertical_remap");
  if constexpr (is_sv) {
    vertical_remap(dt_remap);
  } else {
    EKAT_REQUIRE_MSG (context.has<VerticalRemapManagerST<ST>>(),
        "[prim_run_subcycle_eulerian] Error! For ST!=ScalarValue, the Context must hold a VerticalRemapManagerST<ST>.\n");
    context.get<VerticalRemapManagerST<ST>>().run_remap(tl.np1, tl.np1_qdp, dt_remap);
  }
  GPTLstop("tl-sc vertical_remap");

  ////////////////////////////////////////////////////////////////////////
  // time step is complete.  update some diagnostic variables:
  // Q    (mixing ratio)
  ////////////////////////////////////////////////////////////////////////
  update_q_impl(context.get<ElementsST<ST>>().m_state, context.get<TracersST<ST>>(),
                context.get<HybridVCoord>(), tl.np1_qdp, tl.np1, params.qsize);
}

template void prim_run_subcycle_eulerian<Real> (const Real, const bool, PrimRunSubcycleObserver*);
#ifdef HOMMEXX_ENABLE_FAD_TYPES
template void prim_run_subcycle_eulerian<DpFadType> (const Real, const bool, PrimRunSubcycleObserver*);
#endif

void update_q (const int np1_qdp, const int np1)
{
  auto& context = Context::singleton();

  // Get simulation params
  SimulationParams& params = context.get<SimulationParams>();
  assert(params.params_set);

  update_q_impl(context.get<Elements>().m_state, context.get<Tracers>(),
                context.get<HybridVCoord>(), np1_qdp, np1, params.qsize);
}

} // namespace Homme
