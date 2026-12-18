#include "prim_run_subcycle_adj.hpp"

#include "prim_driver.hpp"
#include "prim_step_adj.hpp"
#include "tracers_forcing_adj.hpp"
#include "vertical_remap_adj.hpp"

#include "Context.hpp"
#include "Elements.hpp"
#include "ElementsForcing.hpp"
#include "ForcingFunctor.hpp"
#include "SimulationParams.hpp"
#include "TimeLevel.hpp"
#include "Tracers.hpp"
#include "mpi/Connectivity.hpp"

#include "profiling.hpp"

#include <ekat_pack_kokkos.hpp>

#include <string>
#include <type_traits>
#include <vector>

namespace Homme
{

namespace {

// Q (all tracers, Tracers layout) <-> Q of the first qsize tracers (single-slot layout)
void copy_Q (const TracersQdpAdjView& dst, const decltype(TracersST<Real>::Q)& src,
             const int nelem, const int qsize)
{
  Kokkos::MDRangePolicy<ExecSpace,Kokkos::Rank<5>> pol({0,0,0,0,0},{nelem,qsize,NP,NP,NUM_LEV});
  Kokkos::parallel_for(pol, KOKKOS_LAMBDA (const int ie, const int iq, const int i, const int j, const int k) {
    dst(ie,iq,i,j,k) = src(ie,iq,i,j,k);
  });
  Kokkos::fence();
}

void copy_Q (const decltype(TracersST<Real>::Q)& dst, const TracersQdpAdjView& src,
             const int nelem, const int qsize)
{
  Kokkos::MDRangePolicy<ExecSpace,Kokkos::Rank<5>> pol({0,0,0,0,0},{nelem,qsize,NP,NP,NUM_LEV});
  Kokkos::parallel_for(pol, KOKKOS_LAMBDA (const int ie, const int iq, const int i, const int j, const int k) {
    dst(ie,iq,i,j,k) = src(ie,iq,i,j,k);
  });
  Kokkos::fence();
}

// y += x, over the full span (padding included: both are zero there, or garbage
// that nobody reads)
template<typename ViewT>
void add_view (const ViewT& y, const ViewT& x)
{
  const auto ys = Kokkos::View<Real*,ExecSpace,Kokkos::MemoryUnmanaged>(
      reinterpret_cast<Real*>(y.data()),y.span()*sizeof(typename ViewT::value_type)/sizeof(Real));
  const auto xs = Kokkos::View<const Real*,ExecSpace,Kokkos::MemoryUnmanaged>(
      reinterpret_cast<const Real*>(x.data()),ys.extent(0));
  Kokkos::parallel_for(Kokkos::RangePolicy<ExecSpace>(0,ys.extent(0)), KOKKOS_LAMBDA (const int i) {
    ys(i) += xs(i);
  });
  Kokkos::fence();
}

// dst := src, for the dynamics state only (not ps_v)
void copy_dyn (const StateSnapshot& dst, const StateSnapshot& src)
{
  Kokkos::deep_copy(dst.v,src.v);
  Kokkos::deep_copy(dst.vtheta_dp,src.vtheta_dp);
  Kokkos::deep_copy(dst.dp3d,src.dp3d);
  Kokkos::deep_copy(dst.w_i,src.w_i);
  Kokkos::deep_copy(dst.phinh_i,src.phinh_i);
}

// Captures what the adjoint blocks need, while prim_run_subcycle_eulerian<Real> replays
// the fwd run: a PrimStepCheckpoint at the start of each prim_step, and the state the
// remap starts from (dynamics state and ps_v at tl.np1, qdp at tl.np1_qdp).
struct ReplayObserver : public PrimRunSubcycleObserver {
  ReplayObserver (const int nelem, const int qsize, const int rsplit)
   : pre_remap_state(nelem,true)
   , pre_remap_qdp("prim_run_subcycle_adj pre-remap qdp",nelem)
   , m_qsize(qsize)
  {
    steps.reserve(rsplit);
    for (int r=0; r<rsplit; ++r) {
      steps.emplace_back(nelem,qsize);
    }
  }

  void before_prim_step (const int r) override {
    steps[r].take();
  }

  void before_remap () override {
    auto& c = Context::singleton();
    auto& elements = c.get<ElementsST<Real>>();
    auto& tracers  = c.get<TracersST<Real>>();
    pre_remap_tl = c.get<TimeLevel>();
    elements.m_state.take_snapshot(pre_remap_state,pre_remap_tl.np1,true);
    Kokkos::deep_copy(pre_remap_qdp,Real(0));
    copy_qdp_from_slot(pre_remap_qdp,tracers.qdp,pre_remap_tl.np1_qdp,elements.num_elems(),m_qsize);
  }

  // Puts the live state back to where the remap starts from
  void restore_pre_remap () const {
    auto& c = Context::singleton();
    auto& elements = c.get<ElementsST<Real>>();
    auto& tracers  = c.get<TracersST<Real>>();
    c.get<TimeLevel>() = pre_remap_tl;
    elements.m_state.import_snapshot(pre_remap_state,pre_remap_tl.np1,true);
    copy_qdp_to_slot(tracers.qdp,pre_remap_tl.np1_qdp,pre_remap_qdp,elements.num_elems(),m_qsize);
  }

  std::vector<PrimStepCheckpoint> steps;
  TimeLevel         pre_remap_tl = {};
  StateSnapshot     pre_remap_state;
  TracersQdpAdjView pre_remap_qdp;
  int               m_qsize;
};

// Puts things back as they were when prim_run_subcycle_adj started, even if it throws:
// params.store_fwd_state, and the live state (restored to the checkpoint).
struct PrimRunSubcycleAdjGuard {
  PrimRunSubcycleAdjGuard (SimulationParams& p, const PrimRunSubcycleCheckpoint& c)
   : params(p), ckpt(c), store_fwd_state(p.store_fwd_state) {}
  ~PrimRunSubcycleAdjGuard () {
    params.store_fwd_state = store_fwd_state;
    try {
      ckpt.restore();
    } catch (...) {
      // Destructors must not throw; we're likely already unwinding from an error
    }
  }

  SimulationParams& params;
  const PrimRunSubcycleCheckpoint& ckpt;
  const bool store_fwd_state;
};

} // anonymous namespace

PrimRunSubcycleCheckpoint::PrimRunSubcycleCheckpoint (const int num_elems, const int qsize_in)
 : state (num_elems,true)
 , qdp   ("PrimRunSubcycleCheckpoint qdp", num_elems)
 , Q     ("PrimRunSubcycleCheckpoint Q", num_elems)
 , qsize (qsize_in)
{
  EKAT_REQUIRE_MSG (qsize>=0 and qsize<=QSIZE_D,
      "[PrimRunSubcycleCheckpoint] Error! Invalid number of tracers.\n");
}

TimeLevel PrimRunSubcycleCheckpoint::entry_time_level () const
{
  const auto& params = Context::singleton().get<SimulationParams>();
  TimeLevel tl_entry = tl;
  tl_entry.update_tracers_levels(params.dt_tracer_factor);
  return tl_entry;
}

void PrimRunSubcycleCheckpoint::take ()
{
  auto& c = Context::singleton();
  auto& elements = c.get<ElementsST<Real>>();
  auto& tracers  = c.get<TracersST<Real>>();
  const int nelem = elements.num_elems();

  EKAT_REQUIRE_MSG (qsize<=tracers.num_tracers(),
      "[PrimRunSubcycleCheckpoint::take] Error! The checkpoint has more tracers than Tracers.\n");

  tl = c.get<TimeLevel>();
  const int qdp_slot = entry_time_level().n0_qdp;

  elements.m_state.take_snapshot(state,tl.n0,true);
  Kokkos::deep_copy(qdp,Real(0));
  Kokkos::deep_copy(Q,Real(0));
  copy_qdp_from_slot(qdp,tracers.qdp,qdp_slot,nelem,qsize);
  copy_Q(Q,tracers.Q,nelem,qsize);
}

void PrimRunSubcycleCheckpoint::restore () const
{
  auto& c = Context::singleton();
  auto& elements = c.get<ElementsST<Real>>();
  auto& tracers  = c.get<TracersST<Real>>();
  const int nelem = elements.num_elems();

  c.get<TimeLevel>() = tl;
  const int qdp_slot = entry_time_level().n0_qdp;

  elements.m_state.import_snapshot(state,tl.n0,true);
  copy_qdp_to_slot(tracers.qdp,qdp_slot,qdp,nelem,qsize);
  copy_Q(tracers.Q,Q,nelem,qsize);
}

void prim_run_subcycle_adj (const Real dt,
                            const PrimRunSubcycleCheckpoint& ckpt,
                            StateSnapshot& adj_state,
                            TracersQdpAdjView& adj_qdp,
                            TracersQdpAdjView& adj_Q,
                            ElementsForcingST<Real>& dJ_dforcing,
                            TracersQdpAdjView& dJ_dfq)
{
  GPTLstart("prim_run_subcycle_adj");

  auto& c = Context::singleton();
  auto& params   = c.get<SimulationParams>();
  auto& elements = c.get<ElementsST<Real>>();

  // ===================== 0. Checks (before anything is modified) ===================== //
  // The fwd remap (vertical_remap) works on the ScalarValue-typed objects
#if defined(CAM) || defined(SCREAM)
  EKAT_ERROR_MSG ("[prim_run_subcycle_adj] Error! Only the standalone build is supported "
                  "(CAM/SCREAM apply the forcing differently).\n");
#endif
  EKAT_REQUIRE_MSG ((std::is_same_v<ScalarValue,Real>),
      "[prim_run_subcycle_adj] Error! The fwd state must have Real scalar type.\n");
  EKAT_REQUIRE_MSG (params.transport_alg==0,
      "[prim_run_subcycle_adj] Error! Only Eulerian tracer transport (transport_alg=0) is supported.\n");
  EKAT_REQUIRE_MSG (params.rsplit>0 and params.dt_tracer_factor>=1 and
                    params.dt_remap_factor==params.rsplit*params.dt_tracer_factor,
      "[prim_run_subcycle_adj] Error! Only vertically Lagrangian dynamics (rsplit>0), with\n"
      "  dt_remap_factor = rsplit*dt_tracer_factor, is supported.\n"
      " - rsplit: " + std::to_string(params.rsplit) + "\n"
      " - dt_remap_factor: " + std::to_string(params.dt_remap_factor) + "\n"
      " - dt_tracer_factor: " + std::to_string(params.dt_tracer_factor) + "\n");
  EKAT_REQUIRE_MSG (params.time_step_type==TimeStepType::ttype10_imex,
      "[prim_run_subcycle_adj] Error! Only ttype10_imex has an adjoint.\n");
  EKAT_REQUIRE_MSG (params.limiter_option==9,
      "[prim_run_subcycle_adj] Error! Only limiter_option=9 (limiter_clip_and_sum) has an adjoint.\n");
  EKAT_REQUIRE_MSG (params.nu_p==0,
      "[prim_run_subcycle_adj] Error! nu_p>0 is not supported.\n");
  EKAT_REQUIRE_MSG (params.hypervis_scaling==0 and params.nu_top<=0 and not params.do_3d_turbulence,
      "[prim_run_subcycle_adj] Error! The HV adjoint only supports constant viscosity\n"
      "  (hypervis_scaling=0), no sponge layer (nu_top<=0), and no 3D turbulence.\n");
  EKAT_REQUIRE_MSG (not params.prescribed_wind,
      "[prim_run_subcycle_adj] Error! 'prescribed_wind' is not supported.\n");
  EKAT_REQUIRE_MSG (params.qsize>0 and params.qsize==ckpt.qsize,
      "[prim_run_subcycle_adj] Error! Invalid number of tracers (must be >0 and match the checkpoint's).\n");
  EKAT_REQUIRE_MSG (params.ftype==ForcingAlg::FORCING_OFF or
                    params.ftype==ForcingAlg::FORCING_0 or
                    params.ftype==ForcingAlg::FORCING_2,
      "[prim_run_subcycle_adj] Error! Only ftype -1, 0 and 2 are supported.\n");
  // With nstep a multiple of dt_tracer_factor at entry (as in a run, where each call advances
  // nstep by rsplit*dt_tracer_factor), the forcing and the first prim_step use the same qdp slot,
  // and each prim_step reads the slot the previous one wrote.
  EKAT_REQUIRE_MSG (ckpt.tl.nstep % params.dt_tracer_factor == 0,
      "[prim_run_subcycle_adj] Error! The checkpoint must be taken with nstep a multiple of dt_tracer_factor.\n"
      " - nstep: " + std::to_string(ckpt.tl.nstep) + "\n"
      " - dt_tracer_factor: " + std::to_string(params.dt_tracer_factor) + "\n");
  EKAT_REQUIRE_MSG (c.get<Connectivity>().get_comm().size()==1,
      "[prim_run_subcycle_adj] Error! Only single-rank runs are supported (see euler_step_adj).\n");
  EKAT_REQUIRE_MSG (adj_state.ps_v.data()!=nullptr,
      "[prim_run_subcycle_adj] Error! adj_state.ps_v must be allocated.\n");

  const int nelem    = elements.num_elems();
  const int rsplit   = params.rsplit;
  const Real dt_remap = prim_run_subcycle_dt_remap(dt);
  const bool forcing = params.ftype==ForcingAlg::FORCING_0 or
                       params.ftype==ForcingAlg::FORCING_2;

  // Restores the flag and the live state on exit (also if we throw)
  PrimRunSubcycleAdjGuard guard(params,ckpt);

  // ===================== 1. Fwd replay ===================== //
  // The production code, from the checkpoint, capturing the state at the start of each
  // prim_step and of the remap. No fwd state taping (prim_step_adj does its own replays).
  ckpt.restore();
  params.store_fwd_state = false;
  ReplayObserver obs(nelem,params.qsize,rsplit);
  prim_run_subcycle_eulerian<Real>(dt,false,&obs);

  // The live state is now the one after update_q (before the final leapfrog update,
  // which only relabels the time levels).
  const TimeLevel tl_end = c.get<TimeLevel>();

  // ===================== 2. update_q ===================== //
  // update_q overwrites Q, so the Q seed is consumed here. Nothing in between the forcing
  // and update_q reads Q (prim_step and the remap don't), so the seed on Q right after
  // the forcing is zero.
  GPTLstart("prim_run_subcycle_adj-update_q");
  update_q_adj(tl_end.np1_qdp,tl_end.np1,adj_Q,adj_qdp,adj_state.ps_v);
  Kokkos::deep_copy(adj_Q,Real(0));
  GPTLstop("prim_run_subcycle_adj-update_q");

  // ===================== 3. Vertical remap ===================== //
  GPTLstart("prim_run_subcycle_adj-remap");
  obs.restore_pre_remap();
  vertical_remap_adj(dt_remap,adj_state,adj_qdp);
  GPTLstop("prim_run_subcycle_adj-remap");

  // ===================== 4. prim_step x rsplit ===================== //
  // Each one restores the live state to its checkpoint (the start of that prim_step) on exit.
  // Snapshots and qdp seeds are slot-free, so the output of one is the input of the next.
  // prim_step_adj works on the dynamics state only (no ps_v). That's all there is to do:
  // vertical_remap_adj consumed the ps_v seed (the remap recomputes ps_v without reading it),
  // and prim_step neither reads nor writes ps_v, so the ps_v adjoint stays 0 until the forcing.
  GPTLstart("prim_run_subcycle_adj-prim_steps");
  StateSnapshot adj_dyn(nelem,false);
  copy_dyn(adj_dyn,adj_state);
  for (int r=rsplit-1; r>=0; --r) {
    prim_step_adj(dt,obs.steps[r],adj_dyn,adj_qdp);
  }
  copy_dyn(adj_state,adj_dyn);
  GPTLstop("prim_run_subcycle_adj-prim_steps");

  // ===================== 5. Forcing ===================== //
  if (forcing) {
    GPTLstart("prim_run_subcycle_adj-forcing");
    // The live state must be the one the forcing starts from (the call's entry), at the
    // time levels it used (after the first update_tracers_levels).
    ckpt.restore();
    const TimeLevel tl_f = ckpt.entry_time_level();
    c.get<TimeLevel>() = tl_f;

    // fvtheta/fphi are intermediates (tracers_forcing produces them, states_forcing
    // consumes them), so their adjoints go to a scratch accumulator, which
    // tracers_forcing_adj zeroes when it consumes them. Only dJ/dfm and dJ/dft are
    // added to the caller's accumulator.
    ElementsForcingST<Real> dJ_df;
    dJ_df.init(nelem);
    dJ_df.zero();

    // states_forcing is affine in the state, and its adjoint reads only the geometry
    // (the w surface b.c.), so the live state not being the one after tracers_forcing
    // doesn't matter for it. tracers_forcing_adj does need the entry state.
    auto& ff = c.get<ForcingFunctorST<Real>>();
    ff.states_forcing_adj(dt_remap,tl_f.n0,adj_state,dJ_df);
    tracers_forcing_adj(dt_remap,tl_f.n0,tl_f.n0_qdp,false,params.use_moisture,
                        adj_state,adj_qdp,adj_Q,dJ_df,dJ_dfq);

    add_view(dJ_dforcing.m_fm,dJ_df.m_fm);
    add_view(dJ_dforcing.m_ft,dJ_df.m_ft);
    GPTLstop("prim_run_subcycle_adj-forcing");
  }

  // Note: the guard puts the live state back to the call's entry
  GPTLstop("prim_run_subcycle_adj");
}

} // namespace Homme
