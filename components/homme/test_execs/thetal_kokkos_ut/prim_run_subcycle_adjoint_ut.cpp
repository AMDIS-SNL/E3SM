#include <catch2/catch.hpp>

#include "Types.hpp"
#include "thetal_ut_session.hpp"
#include "thetal_ut_utils.hpp"
#include "Context.hpp"
#include "CaarFunctor.hpp"
#include "CaarFunctorImpl.hpp"
#include "DirkFunctor.hpp"
#include "ElementsDerivedState.hpp"
#include "ElementsForcing.hpp"
#include "EulerStepFunctor.hpp"
#include "ForcingFunctor.hpp"
#include "FunctorsBuffersManager.hpp"
#include "HybridVCoord.hpp"
#include "HyperviscosityFunctor.hpp"
#include "LimiterFunctor.hpp"
#include "PhysicalConstants.hpp"
#include "SimulationParams.hpp"
#include "TimeLevel.hpp"
#include "Tracers.hpp"
#include "VerticalRemapManager.hpp"
#include "prim_driver.hpp"
#include "prim_run_subcycle_adj.hpp"
#include "mpi/Connectivity.hpp"
#include "mpi/MpiBuffersManager.hpp"

#include "utilities/TestUtils.hpp"

#include <ekat_comm.hpp>
#include <ekat_pack_kokkos.hpp>

#include <cmath>
#include <iomanip>
#include <random>
#include <string>

#ifdef HOMMEXX_ENABLE_FAD_TYPES

namespace Homme
{

// Defined in prim_driver.cpp
extern "C" void prim_run_subcycle_c (const Real& dt, int& nstep, int& nm1, int& n0, int& np1,
                                     const int& next_output_step, const int& nsplit_iteration);

namespace {

constexpr int NPL = NUM_PHYSICAL_LEV;

// The dot product over the whole (physical) dynamics state, and ps_v
double dot_state (const StateSnapshot& x, const StateSnapshot& y) {
  return dot(ekat::scalarize(x.v),        ekat::scalarize(y.v),        NPL)
       + dot(ekat::scalarize(x.vtheta_dp),ekat::scalarize(y.vtheta_dp),NPL)
       + dot(ekat::scalarize(x.dp3d),     ekat::scalarize(y.dp3d),     NPL)
       + dot(ekat::scalarize(x.w_i),      ekat::scalarize(y.w_i),      NPL+1)
       + dot(ekat::scalarize(x.phinh_i),  ekat::scalarize(y.phinh_i),  NPL+1)
       + dot(x.ps_v,y.ps_v);
}

// sum_{ie,iq<qsize,i,j,lev} a(ie,iq,i,j,lev)*b(ie,iq,i,j,lev), for two single-slot tracer
// views of packs (either Tracers' layout or TracersQdpAdjView's), on host or device
template<typename V1, typename V2>
double dot_tr (const V1& a, const V2& b, const int qsize) {
  auto ah = Kokkos::create_mirror(a); Kokkos::deep_copy(ah,a);
  auto bh = Kokkos::create_mirror(b); Kokkos::deep_copy(bh,b);
  double s = 0;
  for (int ie=0; ie<ah.extent_int(0); ++ie)
    for (int iq=0; iq<qsize; ++iq)
      for (int i=0; i<NP; ++i)
        for (int j=0; j<NP; ++j)
          for (int k=0; k<NPL; ++k)
            s += ah(ie,iq,i,j,k/VECTOR_SIZE)[k%VECTOR_SIZE]*bh(ie,iq,i,j,k/VECTOR_SIZE)[k%VECTOR_SIZE];
  return s;
}

// sum |a*b| over the physical levels (rank-5 pack views of the same type, e.g. fm or ft)
template<typename V>
double abs_dot (const V& a, const V& b) {
  auto ah = Kokkos::create_mirror(a); Kokkos::deep_copy(ah,a);
  auto bh = Kokkos::create_mirror(b); Kokkos::deep_copy(bh,b);
  auto as = ekat::scalarize(ah);
  auto bs = ekat::scalarize(bh);
  const int nlev_span = as.extent_int(as.rank-1);
  double s = 0;
  for (size_t i=0; i<as.span(); ++i) {
    if (static_cast<int>(i%nlev_span)<NPL) s += std::abs(as.data()[i]*bs.data()[i]);
  }
  return s;
}

// Same as dot_tr, with |a*b|
template<typename V1, typename V2>
double abs_dot_tr (const V1& a, const V2& b, const int qsize) {
  auto ah = Kokkos::create_mirror(a); Kokkos::deep_copy(ah,a);
  auto bh = Kokkos::create_mirror(b); Kokkos::deep_copy(bh,b);
  double s = 0;
  for (int ie=0; ie<ah.extent_int(0); ++ie)
    for (int iq=0; iq<qsize; ++iq)
      for (int i=0; i<NP; ++i)
        for (int j=0; j<NP; ++j)
          for (int k=0; k<NPL; ++k)
            s += std::abs(ah(ie,iq,i,j,k/VECTOR_SIZE)[k%VECTOR_SIZE]*bh(ie,iq,i,j,k/VECTOR_SIZE)[k%VECTOR_SIZE]);
  return s;
}

// Single slot of a full (all time levels) qdp view (host or device), as a TracersQdpAdjView
template<typename V>
TracersQdpAdjView qdp_slot (const V& full, const int slot) {
  auto fh = Kokkos::create_mirror(full); Kokkos::deep_copy(fh,full);
  TracersQdpAdjView out("qdp_slot",fh.extent_int(0));
  auto oh = Kokkos::create_mirror(out);
  Kokkos::deep_copy(oh,Real(0));
  for (int ie=0; ie<oh.extent_int(0); ++ie)
    for (int iq=0; iq<fh.extent_int(2); ++iq)
      for (int i=0; i<NP; ++i)
        for (int j=0; j<NP; ++j)
          for (int k=0; k<NUM_LEV; ++k)
            oh(ie,iq,i,j,k) = fh(ie,slot,iq,i,j,k);
  Kokkos::deep_copy(out,oh);
  return out;
}

// Host view (same shape as real_view) with the values of a Fad view
template<typename RealView, typename FadView>
void get_val (const RealView& real_view, const FadView& fad_view) {
  auto fh = Kokkos::create_mirror(fad_view); Kokkos::deep_copy(fh, fad_view);
  auto fs = ekat::scalarize(fh);
  auto rs = ekat::scalarize(real_view);
  EKAT_REQUIRE_MSG(fs.span()==rs.span(), "[get_val] Error! Mismatched spans.\n");
  for (size_t i=0; i<fs.span(); ++i) rs.data()[i] = fs.data()[i].val();
}

// Max relative difference over the physical levels of two single-slot tracer views
template<typename V1, typename V2>
double max_rel_diff_tr (const V1& a, const V2& b, const int qsize) {
  auto ah = Kokkos::create_mirror(a); Kokkos::deep_copy(ah,a);
  auto bh = Kokkos::create_mirror(b); Kokkos::deep_copy(bh,b);
  double num = 0, den = 0;
  for (int ie=0; ie<ah.extent_int(0); ++ie)
    for (int iq=0; iq<qsize; ++iq)
      for (int i=0; i<NP; ++i)
        for (int j=0; j<NP; ++j)
          for (int k=0; k<NPL; ++k) {
            const Real x = ah(ie,iq,i,j,k/VECTOR_SIZE)[k%VECTOR_SIZE];
            const Real y = bh(ie,iq,i,j,k/VECTOR_SIZE)[k%VECTOR_SIZE];
            num = std::max(num,std::abs(x-y));
            den = std::max(den,std::abs(x));
          }
  return num/den;
}

// ||a-b||/||a|| over the dynamics state and ps_v
double rel_diff_state (const StateSnapshot& a, const StateSnapshot& b) {
  auto d = b.clone(true);
  d.scale(-1.0);
  d.add(a);
  return std::sqrt(dot_state(d,d)/dot_state(a,a));
}

// y = x0 + alpha*dx, over the full span (device views of packs, all of the same type)
template<typename ViewT>
void set_axpy (const ViewT& y, const ViewT& x0, const Real alpha, const ViewT& dx) {
  auto ys = ekat::scalarize(y);
  auto xs = ekat::scalarize(x0);
  auto ds = ekat::scalarize(dx);
  const int n = ys.span();
  Kokkos::parallel_for(Kokkos::RangePolicy<ExecSpace>(0,n), KOKKOS_LAMBDA (const int i) {
    ys.data()[i] = xs.data()[i] + alpha*ds.data()[i];
  });
  Kokkos::fence();
}

// Device copy of a view
template<typename ViewT>
ViewT dev_copy (const ViewT& v, const std::string& name) {
  ViewT c(Kokkos::view_alloc(name,Kokkos::WithoutInitializing),v.layout());
  Kokkos::deep_copy(c,v);
  return c;
}

} // anonymous namespace

// Test of prim_run_subcycle_adj (the adjoint of one call of prim_run_subcycle_c,
// see prim_run_subcycle_adj.hpp), with rsplit=2 and dt_tracer_factor=2 (so that the
// chaining of prim_steps, and of the dynamics steps within them, is exercised), and the
// standalone forcing (ftype=0), dry or moist:
//  1. The templated driver run with ST=DpFadType (prim_run_subcycle_eulerian<DpFadType>,
//     which gives the exact fwd tangent J*d) reproduces the values of the production
//     prim_run_subcycle_c (Real).
//  2. Dot-product tests <J*d, lambda> == <d, J^T*lambda>, with a random tangent d on
//     all the inputs (dynamics state and ps_v, qdp, Q, and the forcing fm, ft, fq), and
//     the seeds lambda on the state, qdp and Q separately.
//  3. A finite-difference check of dJ/dF along a random forcing direction, with the
//     production prim_run_subcycle_c.
//  4. The live state is restored on exit, dJ/dfvtheta and dJ/dfphi are not touched, and
//     unsupported configurations are rejected before anything is modified.
void run_prim_run_subcycle_adjoint_test (const bool moist)
{
  constexpr int ne = 2;
  constexpr int qsize = 2;

  std::cout << " ===== prim_run_subcycle_adj, " << (moist ? "moist" : "dry") << " =====\n";

  // The random numbers generator
  std::random_device rd;
  using rngAlg = std::mt19937_64;
  using RPDF = std::uniform_real_distribution<Real>;
  const unsigned int catchRngSeed = Catch::rngSeed();
  const unsigned int seed = catchRngSeed==0 ? rd() : catchRngSeed;
  std::cout << "seed: " << seed << (catchRngSeed==0 ? " (catch rng seed was 0)\n" : "\n");
  rngAlg engine(seed);

  // Use stuff from Context, to increase similarity with actual runs
  auto& c = Context::singleton();
  auto& comm = c.create<ekat::Comm>(MPI_COMM_WORLD);

  // Init parameters (the dynamics/tracers ones as in prim_step_adjoint_ut)
  auto& params = c.create<SimulationParams>();
  params.dp3d_thresh = 0; // don't let the limiter do anything, for now
  params.vtheta_thresh = 0; // don't let the limiter do anything, for now
  params.params_set = true;
  params.store_fwd_state = false;
  params.theta_hydrostatic_mode = false;
  params.scale_factor = PhysicalConstants::rearth0;
  params.laplacian_rigid_factor = PhysicalConstants::rrearth0;
  params.disable_diagnostics = true;

  params.time_step_type = TimeStepType::ttype10_imex;
  params.prescribed_wind = false;

  params.hypervis_order = 2;
  params.hypervis_subcycle = 1;
  params.hypervis_subcycle_tom = 0;
  params.hypervis_scaling = 0.0;
  params.nu = 1e-3;
  params.nu_div = 1e-3;
  params.nu_top = 0.0;
  params.nu_p = 0.0;
  params.nu_s = 1e-3;
  params.nu_ratio1 = 1.0;
  params.nu_ratio2 = 1.0;

  params.transport_alg = 0;
  params.qsize = qsize;
  params.limiter_option = 9;
  params.nu_q = 1e20;

  // 2 prim_steps per call, each with 2 dynamics steps, as the F90 init would set them
  params.dt_tracer_factor = 2;
  params.qsplit = 2;
  params.rsplit = 2;
  params.dt_remap_factor = params.rsplit*params.dt_tracer_factor;
  params.remap_alg = RemapAlg::PPM_MIRRORED;

  // Standalone forcing
  params.ftype = ForcingAlg::FORCING_0;
  params.use_moisture = moist;

  // Create the f90 mesh/connectivity, and init hvcoord and ref_FE.
  // The session also takes care of cleaning up (f90 and Context) at the end of the scope.
  // Smooth vcoord (realistic ps0 and model top), as in vertical_remap_adjoint_ut
  ThetalUnitTestSession session(ne,seed,ThetalUnitTestSession::VCoord::Smooth);
  auto& hvcoord = session.hvcoord;
  auto& ref_FE  = session.ref_FE;

  const int num_elems = session.num_elems();

  // Aquaplanet, as in prim_step_adjoint_ut
  auto& geo = c.create<ElementsGeometry>();
  geo.init(num_elems, true,PhysicalConstants::rearth0,-1,true);
  session.init_geometry(geo);

  // ===== Elements and tracers, for the 4 types involved =====
  // As in production (see init_elements_impl in cxx_f90_interface_theta.cpp), the state,
  // derived state and forcing registered in the Context are the ones inside Elements.
  auto& elems_r = c.create<ElementsST<Real>>();
  elems_r.init(num_elems, true,PhysicalConstants::rearth0);
  elems_r.m_geometry = geo;
  c.create_ref<ElementsStateST<Real>>(elems_r.m_state);
  c.create_ref<ElementsDerivedStateST<Real>>(elems_r.m_derived);
  c.create_ref<ElementsForcingST<Real>>(elems_r.m_forcing);
  auto& tracers_r = c.create<TracersST<Real>>();
  tracers_r.init(num_elems,qsize);

  auto& elems_dp = c.create<ElementsST<DpFadType>>();
  elems_dp.init(num_elems, true,PhysicalConstants::rearth0);
  elems_dp.m_geometry = geo;
  c.create_ref<ElementsStateST<DpFadType>>(elems_dp.m_state);
  c.create_ref<ElementsDerivedStateST<DpFadType>>(elems_dp.m_derived);
  c.create_ref<ElementsForcingST<DpFadType>>(elems_dp.m_forcing);
  auto& tracers_dp = c.create<TracersST<DpFadType>>();
  tracers_dp.init(num_elems,qsize);

  auto& elems_dx_caar = c.create<ElementsST<DxFadTypeCaar>>();
  elems_dx_caar.init(num_elems, true,PhysicalConstants::rearth0);
  elems_dx_caar.m_geometry = geo;

  // Also used by vertical_remap_adj (DxFadTypeRemap is the same type)
  auto& elems_dx_dirk = c.create<ElementsST<DxFadTypeDirk>>();
  elems_dx_dirk.init(num_elems, true,PhysicalConstants::rearth0);
  elems_dx_dirk.m_geometry = geo;

  // Create auxiliary structures
  auto& bmm = c.create<MpiBuffersManagerMap>();
  auto conn_ptr = c.get_ptr<Connectivity>();
  bmm[MPI_EXCHANGE]->set_connectivity(conn_ptr);
  bmm[MPI_EXCHANGE_MIN_MAX]->set_connectivity(conn_ptr);

  auto& sphop_r = c.create<SphereOperatorsST<Real>>();
  auto& sphop_dp = c.create<SphereOperatorsST<DpFadType>>();
  auto& sphop_dx_caar = c.create<SphereOperatorsST<DxFadTypeCaar>>();
  sphop_r.setup(geo,ref_FE);
  sphop_dp.setup(geo,ref_FE);
  sphop_dx_caar.setup(geo,ref_FE);

  auto& caar_r  = c.create<CaarFunctorST<Real>>();
  auto& caar_dp = c.create<CaarFunctorST<DpFadType>>();
  auto& caar_dx = c.create<CaarFunctorST<DxFadTypeCaar>>();
  caar_r.setup(elems_r,ref_FE,hvcoord,sphop_r);
  caar_dp.setup(elems_dp,ref_FE,hvcoord,sphop_dp);
  caar_dx.setup(elems_dx_caar,ref_FE,hvcoord,sphop_dx_caar);
  caar_r.init_boundary_exchanges(bmm[MPI_EXCHANGE]);
  caar_dp.init_boundary_exchanges(bmm[MPI_EXCHANGE]);
  caar_dx.init_boundary_exchanges(bmm[MPI_EXCHANGE]);
  std::any_cast<CaarFunctorImplST<Real>&>(caar_r.impl()).m_run_limiter = false;
  std::any_cast<CaarFunctorImplST<DpFadType>&>(caar_dp.impl()).m_run_limiter = false;
  std::any_cast<CaarFunctorImplST<DxFadTypeCaar>&>(caar_dx.impl()).m_run_limiter = false;

  auto& limiter_r  = c.create<LimiterFunctorST<Real>>(elems_r,hvcoord,params);
  auto& limiter_dp = c.create<LimiterFunctorST<DpFadType>>(elems_dp,hvcoord,params);
  auto& limiter_dx = c.create<LimiterFunctorST<DxFadTypeCaar>>(elems_dx_caar,hvcoord,params);
  limiter_r.m_verbose = false;
  limiter_dp.m_verbose = false;
  limiter_dx.m_verbose = false;

  auto& dirk_r  = c.create<DirkFunctorST<Real>>(elems_r.num_elems());
  auto& dirk_dp = c.create<DirkFunctorST<DpFadType>>(elems_dp.num_elems());
  auto& dirk_dx = c.create<DirkFunctorST<DxFadTypeDirk>>(elems_dx_dirk.num_elems());

  auto& hv_r  = c.create<HyperviscosityFunctorST<Real>>(num_elems,params);
  auto& hv_dp = c.create<HyperviscosityFunctorST<DpFadType>>(num_elems,params);
  hv_r.setup(geo,elems_r.m_state,elems_r.m_derived);
  hv_dp.setup(geo,elems_dp.m_state,elems_dp.m_derived);

  // Forcing and remap (they read params and grab the ST-typed objects at construction).
  // VerticalRemapManagerST<Real> is the VerticalRemapManager the production driver uses.
  auto& ff_r  = c.create<ForcingFunctorST<Real>>();
  auto& ff_dp = c.create<ForcingFunctorST<DpFadType>>();
  auto& vrm_r  = c.create<VerticalRemapManagerST<Real>>();
  auto& vrm_dp = c.create<VerticalRemapManagerST<DpFadType>>();

  // Setup scratch buffers
  FunctorsBuffersManager fbm;
  fbm.request_size(caar_r.requested_buffer_size());
  fbm.request_size(caar_dp.requested_buffer_size());
  fbm.request_size(caar_dx.requested_buffer_size());
  fbm.request_size(dirk_r.requested_buffer_size());
  fbm.request_size(dirk_dp.requested_buffer_size());
  fbm.request_size(dirk_dx.requested_buffer_size());
  fbm.request_size(limiter_r.requested_buffer_size());
  fbm.request_size(limiter_dp.requested_buffer_size());
  fbm.request_size(limiter_dx.requested_buffer_size());
  fbm.request_size(hv_r.requested_buffer_size());
  fbm.request_size(hv_dp.requested_buffer_size());
  fbm.request_size(ff_r.requested_buffer_size());
  fbm.request_size(ff_dp.requested_buffer_size());
  fbm.request_size(vrm_r.requested_buffer_size());
  fbm.request_size(vrm_dp.requested_buffer_size());
  fbm.allocate();

  caar_r.init_buffers(fbm);
  caar_dp.init_buffers(fbm);
  caar_dx.init_buffers(fbm);
  dirk_r.init_buffers(fbm);
  dirk_dp.init_buffers(fbm);
  dirk_dx.init_buffers(fbm);
  limiter_r.init_buffers(fbm);
  limiter_dp.init_buffers(fbm);
  limiter_dx.init_buffers(fbm);
  hv_r.init_buffers(fbm);
  hv_dp.init_buffers(fbm);
  hv_r.init_boundary_exchanges();
  hv_dp.init_boundary_exchanges();
  ff_r.init_buffers(fbm);
  ff_dp.init_buffers(fbm);
  vrm_r.init_buffers(fbm);
  vrm_dp.init_buffers(fbm);

  // The Euler step functors have their own buffers (see prim_step_adjoint_ut)
  auto& euler_r = c.create<EulerStepFunctorST<Real>>(num_elems);
  euler_r.setup();
  euler_r.reset(params);
  FunctorsBuffersManager fbm_euler_r;
  fbm_euler_r.request_size(euler_r.requested_buffer_size());
  fbm_euler_r.allocate();
  euler_r.init_buffers(fbm_euler_r);
  euler_r.init_boundary_exchanges();

  auto& euler_dp = c.create<EulerStepFunctorST<DpFadType>>(num_elems);
  euler_dp.setup();
  euler_dp.reset(params);
  FunctorsBuffersManager fbm_euler_dp;
  fbm_euler_dp.request_size(euler_dp.requested_buffer_size());
  fbm_euler_dp.allocate();
  euler_dp.init_buffers(fbm_euler_dp);
  euler_dp.init_boundary_exchanges();

  // Time levels before the spin-up call (see below). nstep is a multiple of dt_tracer_factor,
  // as in a run.
  auto& tl = c.create<TimeLevel>();
  tl.nm1 = 0;
  tl.n0  = 1;
  tl.np1 = 2;
  tl.nstep = 2;
  tl.nstep0 = 0;
  tl.tevolve = 0;

  const Real dt = 2;

  // ===================== Fwd inputs ===================== //
  // A "tame" (hydrostatically balanced) random dynamics state, and positive qdp (away from
  // the limiter's 0-floor and mass-relaxation branches). With the smooth vcoord (ps0=1) and
  // max_pressure=1000+ps0, dp3d is ~80, so this gives Q~0.5-1% (realistic for moisture).
  elems_r.m_state.randomize(seed,1000.0+hvcoord.ps0,hvcoord.ps0,hvcoord.hybrid_ai0,geo.m_phis);
  genRandArray(tracers_r.qdp, engine, RPDF(0.4,0.8));

  // ...made into a realistic call entry by a spin-up call, without forcing: like any call
  // entry, it then has dp3d on the reference grid of ps_v (the remap put it there), and
  // Q=qdp/dp (update_q). The moist forcing relies on the former: it measures the change
  // of pressure against the reference pressure of ps_v.
  {
    params.ftype = ForcingAlg::FORCING_OFF;
    int nstep, nm1, n0, np1;
    prim_run_subcycle_c(dt,nstep,nm1,n0,np1,-1,1);
    params.ftype = ForcingAlg::FORCING_0;
  }
  // nstep/dt_tracer_factor is odd, so the call reads its tracers from qdp slot 1
  const TimeLevel tl0 = tl;
  REQUIRE (tl0.nstep % params.dt_tracer_factor == 0);
  StateSnapshot state_t0(num_elems,true);
  elems_r.m_state.take_snapshot(state_t0,tl0.n0,true);

  // ...and forcing: fq small enough that the qdp>=0 clip of tracers_forcing is far from
  // active (|dt_remap*fq| ~ 1% of qdp), so the FD check below is on a smooth map. fvtheta
  // and fphi are computed by the forcing, so they are garbage on purpose.
  genRandArray(tracers_r.fq, engine, RPDF(-1e-3,1e-3));
  genRandArray(elems_r.m_forcing.m_fm, engine, RPDF(-1e-2,1e-2));
  genRandArray(elems_r.m_forcing.m_ft, engine, RPDF(-1e-1,1e-1));
  genRandArray(elems_r.m_forcing.m_fvtheta, engine, RPDF(-1e3,1e3));
  genRandArray(elems_r.m_forcing.m_fphi, engine, RPDF(-1e3,1e3));

  const auto fm0 = dev_copy(elems_r.m_forcing.m_fm,"fm0");
  const auto ft0 = dev_copy(elems_r.m_forcing.m_ft,"ft0");
  const auto fq0 = dev_copy(tracers_r.fq,"fq0");

  // Checkpoint of the call entry (for the adjoint, and to reset the fwd runs)
  PrimRunSubcycleCheckpoint ckpt(num_elems,qsize);
  ckpt.take();
  const int qdp_slot0 = ckpt.entry_time_level().n0_qdp;
  REQUIRE (qdp_slot0==1);

  // ===================== Fwd tangent (DpFadType) ===================== //
  // Same values as the Real inputs, plus a random tangent d on all of them
  elems_dp.m_state.import_snapshot(state_t0,tl0.n0,true);
  elems_dp.m_state.randomize_derivs(seed,tl0.n0);
  const auto du0 = elems_dp.m_state.take_deriv_snapshot(tl0.n0,0,true);

  auto make_tangent = [&](const auto& real_view, const auto& fad_view, const Real scale) {
    auto d = Kokkos::create_mirror(real_view);
    genRandArray(d, engine, RPDF(-scale,scale));
    ut::set_val(fad_view, real_view);
    ut::set_deriv0(fad_view, d);
    auto d_dev = dev_copy(real_view,"tangent");
    Kokkos::deep_copy(d_dev,d);
    return d_dev;
  };
  const auto dqdp_full = make_tangent(tracers_r.qdp,tracers_dp.qdp,1.0);
  const auto dqdp0 = qdp_slot(dqdp_full,qdp_slot0);
  const auto dQ  = make_tangent(tracers_r.Q,tracers_dp.Q,1e-3);
  const auto dfq = make_tangent(tracers_r.fq,tracers_dp.fq,1e-3);
  const auto dfm = make_tangent(elems_r.m_forcing.m_fm,elems_dp.m_forcing.m_fm,1e-2);
  const auto dft = make_tangent(elems_r.m_forcing.m_ft,elems_dp.m_forcing.m_ft,1e-1);
  ut::set_val(elems_dp.m_forcing.m_fvtheta,elems_r.m_forcing.m_fvtheta);
  ut::set_val(elems_dp.m_forcing.m_fphi,elems_r.m_forcing.m_fphi);

  printf(" -> Run forward problem (prim_run_subcycle_eulerian<DpFadType>)...\n");
  tl = tl0;
  prim_run_subcycle_eulerian<DpFadType>(dt,false);
  const TimeLevel tl_end = tl;
  printf(" -> Run forward problem (prim_run_subcycle_eulerian<DpFadType>)...done!\n");

  // Outputs: state at tl_end.np1 (prim_run_subcycle_c's final leapfrog update makes it
  // tl.n0), qdp at tl_end.np1_qdp, and Q
  const auto duN  = elems_dp.m_state.take_deriv_snapshot(tl_end.np1,0,true);
  const auto yN_dp = elems_dp.m_state.take_snapshot(tl_end.np1,true);
  auto dqdpN_full = Kokkos::create_mirror(tracers_r.qdp);
  ut::get_deriv0(dqdpN_full,tracers_dp.qdp);
  const auto dqdpN = qdp_slot(dqdpN_full,tl_end.np1_qdp);
  auto qdpN_dp_full = Kokkos::create_mirror(tracers_r.qdp);
  get_val(qdpN_dp_full,tracers_dp.qdp);
  const auto qdpN_dp = qdp_slot(qdpN_dp_full,tl_end.np1_qdp);
  auto dQN = Kokkos::create_mirror(tracers_r.Q);
  ut::get_deriv0(dQN,tracers_dp.Q);
  auto QN_dp = Kokkos::create_mirror(tracers_r.Q);
  get_val(QN_dp,tracers_dp.Q);

  // ===================== 1. Production fwd run (Real) ===================== //
  // J(F) = <lambda, y(F)>, with y = outputs of prim_run_subcycle_c from the checkpoint,
  // and the forcing set to F0 + alpha*dF
  struct Outputs {
    StateSnapshot state;
    TracersQdpAdjView qdp;
    TracersQdpAdjView Q;
  };
  auto run_prod_dir = [&](const Real alpha, const decltype(dfm)& dir_fm,
                          const decltype(dft)& dir_ft, const decltype(dfq)& dir_fq) {
    set_axpy(elems_r.m_forcing.m_fm,fm0,alpha,dir_fm);
    set_axpy(elems_r.m_forcing.m_ft,ft0,alpha,dir_ft);
    set_axpy(tracers_r.fq,fq0,alpha,dir_fq);
    ckpt.restore();
    int nstep, nm1, n0, np1;
    prim_run_subcycle_c(dt,nstep,nm1,n0,np1,-1,1);
    REQUIRE (tl.n0==tl_end.np1);
    Outputs out {elems_r.m_state.take_snapshot(tl.n0,true),
                 qdp_slot(tracers_r.qdp,tl.np1_qdp),
                 TracersQdpAdjView("Q",num_elems)};
    auto Qh = Kokkos::create_mirror(out.Q);
    auto Qr = Kokkos::create_mirror(tracers_r.Q); Kokkos::deep_copy(Qr,tracers_r.Q);
    Kokkos::deep_copy(Qh,Real(0));
    for (int ie=0; ie<num_elems; ++ie)
      for (int iq=0; iq<qsize; ++iq)
        for (int i=0; i<NP; ++i)
          for (int j=0; j<NP; ++j)
            for (int k=0; k<NUM_LEV; ++k)
              Qh(ie,iq,i,j,k) = Qr(ie,iq,i,j,k);
    Kokkos::deep_copy(out.Q,Qh);
    return out;
  };
  auto run_prod = [&](const Real alpha) { return run_prod_dir(alpha,dfm,dft,dfq); };
  auto reset_forcing = [&]() {
    Kokkos::deep_copy(elems_r.m_forcing.m_fm,fm0);
    Kokkos::deep_copy(elems_r.m_forcing.m_ft,ft0);
    Kokkos::deep_copy(tracers_r.fq,fq0);
  };

  {
    const auto y = run_prod(0.0);
    const double e_state = rel_diff_state(y.state,yN_dp);
    const double e_qdp = max_rel_diff_tr(y.qdp,qdpN_dp,qsize);
    const double e_Q = max_rel_diff_tr(y.Q,QN_dp,qsize);
    std::cout << std::setprecision(4)
              << "   production (Real) vs templated driver (DpFad) values: state " << e_state
              << ", qdp " << e_qdp << ", Q " << e_Q << "\n";
    // Same code and same arithmetic on the values, so they agree to round-off
    CHECK (e_state < 1e-12);
    CHECK (e_qdp < 1e-12);
    CHECK (e_Q < 1e-12);
  }

  // ===================== 2. Dot-product tests ===================== //
  struct Seeds {
    StateSnapshot state;
    TracersQdpAdjView qdp;
    TracersQdpAdjView Q;
  };
  auto make_seeds = [&](const bool s, const bool q, const bool Qs) {
    Seeds seeds {StateSnapshot(num_elems,true),TracersQdpAdjView("lqdp",num_elems),
                 TracersQdpAdjView("lQ",num_elems)};
    seeds.state.zero();
    if (s) {
      seeds.state.randomize(seed,1.0,1.0/100,0.0);
      genRandArray(seeds.state.ps_v, engine, RPDF(-1.0,1.0));
    }
    if (q)  genRandArray(seeds.qdp, engine, RPDF(-1.0,1.0));
    if (Qs) genRandArray(seeds.Q, engine, RPDF(-1e3,1e3));
    return seeds;
  };

  struct AdjResult {
    StateSnapshot state;
    TracersQdpAdjView qdp, Q, dfq;
    ElementsForcingST<Real> df;
    double dot0;   // <d, J^T*lambda>
  };
  auto run_adjoint = [&](const Seeds& seeds, const std::string& name) {
    AdjResult r {seeds.state.clone(true),
                 dev_copy(seeds.qdp,"adj_qdp"), dev_copy(seeds.Q,"adj_Q"),
                 TracersQdpAdjView("dJ_dfq",num_elems), ElementsForcingST<Real>(), 0.0};
    r.df.init(num_elems);
    r.df.zero();

    printf(" -> Run adjoint problem (prim_run_subcycle_adj) [%s]...\n",name.c_str());
    prim_run_subcycle_adj(dt,ckpt,r.state,r.qdp,r.Q,r.df,r.dfq);
    printf(" -> Run adjoint problem (prim_run_subcycle_adj) [%s]...done!\n",name.c_str());

    r.dot0 = dot_state(du0,r.state)
           + dot_tr(dqdp0,r.qdp,qsize)
           + dot_tr(dQ,r.Q,qsize)
           + dot(ekat::scalarize(dfm),ekat::scalarize(r.df.m_fm),NPL)
           + dot(ekat::scalarize(dft),ekat::scalarize(r.df.m_ft),NPL)
           + dot_tr(dfq,r.dfq,qsize);
    return r;
  };

  // Looser than single-block tests: 2 prim_steps (each with 2 imex steps and 3
  // limiter-clipped Euler steps), the remap and the forcing are chained, and round-off
  // accumulates in the long sums of both sides. A real mistake in any piece shows up as
  // a much larger relative mismatch.
  constexpr auto tol = std::numeric_limits<double>::epsilon()*1e6;

  auto check_dot = [&](const Seeds& seeds, const AdjResult& r, const std::string& name) {
    const double dotN = dot_state(duN,seeds.state)
                      + dot_tr(seeds.qdp,dqdpN,qsize)
                      + dot_tr(seeds.Q,dQN,qsize);
    if (comm.am_i_root())
      std::cout << std::setprecision(15)
                << "   [" << name << "] <d, J^T*lambda> = " << r.dot0
                << ", <J*d, lambda> = " << dotN
                << " (rel diff " << std::abs(r.dot0-dotN)/std::abs(dotN) << ")\n";
    using namespace Catch::Matchers;
    CHECK_THAT (r.dot0, WithinRel(dotN,tol));
  };

  // The seeds are tested separately, since their contributions differ by orders of magnitude
  // (a mistake in the qdp or Q part would be invisible next to the state part). Each adjoint
  // call replays the whole call, so keep their number low: the state-seed one is also used for
  // the FD check below.
  const auto state_seeds = make_seeds(true,false,false);
  const auto r_state = run_adjoint(state_seeds,"state seed");
  check_dot(state_seeds,r_state,"state seed");

  const auto qdp_seeds = make_seeds(false,true,false);
  check_dot(qdp_seeds,run_adjoint(qdp_seeds,"qdp seed"),"qdp seed");

  const auto Q_seeds = make_seeds(false,false,true);
  const auto r_Q = run_adjoint(Q_seeds,"Q seed");
  check_dot(Q_seeds,r_Q,"Q seed");

  {
    // The live state is back to the checkpoint
    REQUIRE (tl.n0==tl0.n0);
    REQUIRE (tl.nstep==tl0.nstep);
    const auto live = elems_r.m_state.take_snapshot(tl0.n0,true);
    CHECK (rel_diff_state(ckpt.state,live)==0);
    CHECK (max_rel_diff_tr(ckpt.qdp,qdp_slot(tracers_r.qdp,qdp_slot0),qsize)==0);
    // fvtheta/fphi are not inputs of the call: their adjoints are not touched
    for (const auto* r : {&r_state,&r_Q}) {
      CHECK (dot(ekat::scalarize(r->df.m_fvtheta),ekat::scalarize(r->df.m_fvtheta))==0);
      CHECK (dot(ekat::scalarize(r->df.m_fphi),ekat::scalarize(r->df.m_fphi))==0);
    }
    // Q at entry is read only by the moist forcing (Q of tracer 0, through Rstar, which
    // affects the dynamics state)
    if (not moist) {
      CHECK (dot_tr(r_state.Q,r_state.Q,qsize)==0);
      CHECK (dot_tr(r_Q.Q,r_Q.Q,qsize)==0);
    } else {
      CHECK (dot_tr(r_state.Q,r_state.Q,1)>0);
    }
  }

  // ===================== 3. Finite differences of dJ/dF ===================== //
  // With the production prim_run_subcycle_c, along the FQ part and the (FM,FT) part of the
  // random forcing direction separately (in moist runs their contributions to dJ largely
  // cancel, which would amplify the relative error of the sum), and a seed on the dynamics
  // state and ps_v only (with seeds on qdp/Q, J would also see the kinks of the Euler
  // steps' limiter; the qdp/Q seeds are covered by the dot-product tests).
  // This checks the orchestration of the blocks against the production driver (time level
  // and qdp slot bookkeeping, ordering, signs): a mistake there gives an O(1) error. It can't
  // be a sharp check: J is only piecewise smooth (e.g., the monotonicity limiter of the PPM
  // vertical remap, which the moist forcing exercises by moving dp3d off the reference grid),
  // and the DIRK Newton solves are converged to a tolerance, so the FD error grows for small
  // steps, while larger steps may cross kinks. Hence the several stencils below, and an error
  // measured against the size of the contributions to dJ before they cancel. The dot-product
  // tests above (exact tangent, ~1e-13 or better) are the sharp check.
  {
    const auto& r = r_state;

    const auto zero_fm = dev_copy(dfm,"zero_fm");
    const auto zero_ft = dev_copy(dft,"zero_ft");
    const auto zero_fq = dev_copy(dfq,"zero_fq");
    Kokkos::deep_copy(zero_fm,0.0);
    Kokkos::deep_copy(zero_ft,0.0);
    Kokkos::deep_copy(zero_fq,0.0);

    auto fd_check = [&](const std::string& name, const decltype(dfm)& dir_fm,
                        const decltype(dft)& dir_ft, const decltype(dfq)& dir_fq,
                        const bool exactly_zero) {
      auto J = [&](const Real alpha) {
        return dot_state(state_seeds.state,run_prod_dir(alpha,dir_fm,dir_ft,dir_fq).state);
      };
      const double dJ_adj = dot(ekat::scalarize(dir_fm),ekat::scalarize(r.df.m_fm),NPL)
                          + dot(ekat::scalarize(dir_ft),ekat::scalarize(r.df.m_ft),NPL)
                          + dot_tr(dir_fq,r.dfq,qsize);
      // The size of the contributions to dJ_adj before they cancel each other out. The
      // directional derivative can be much smaller than that (e.g., FQ in moist runs), and
      // then a kink near the base point gives a large FD error relative to it, while the
      // error of an orchestration mistake would be of the size of this scale.
      const double scale = abs_dot(dir_fm,r.df.m_fm) + abs_dot(dir_ft,r.df.m_ft)
                         + abs_dot_tr(dir_fq,r.dfq,qsize);
      // A kink near the base point spoils the FD estimates whose stencil crosses it, while an
      // orchestration mistake gives a wrong derivative for any stencil. So try a few steps
      // (from where truncation is negligible to where noise starts to grow), with central and
      // one-sided differences (a kink on one side of the base point spoils the central
      // difference, but not the one-sided difference on the other side), and require that
      // the best estimate agrees.
      const double J0 = J(0.0);
      double best_err = std::numeric_limits<double>::infinity();
      for (const Real h : {1e-4,3e-5,1e-5}) {
        const double Jp = J(h), Jm = J(-h);
        const double fd[3] = {(Jp-Jm)/(2*h), (Jp-J0)/h, (J0-Jm)/h};
        const char* fd_name[3] = {"central","forward","backward"};
        for (int k=0; k<3; ++k) {
          const double err = std::abs(fd[k]-dJ_adj);
          if (comm.am_i_root())
            std::cout << std::setprecision(15)
                      << "   [FD dJ/dF, " << name << "] h: " << h << " (" << fd_name[k]
                      << "), adjoint: " << dJ_adj << ", FD: " << fd[k]
                      << " (err/scale " << err/scale << ")\n";
          if (exactly_zero) {
            CHECK (fd[k]==0);
          }
          best_err = std::min(best_err,err);
        }
      }
      if (exactly_zero) {
        CHECK (dJ_adj==0);
      } else {
        CHECK (best_err < 1e-5*scale);
      }
    };
    // In dry runs, FQ only changes qdp, which the dynamics state doesn't depend on
    fd_check("FQ",zero_fm,zero_ft,dfq,not moist);
    fd_check("FM,FT",dfm,dft,zero_fq,false);
    reset_forcing();
  }

  // ===================== 4. Unsupported configurations ===================== //
  // Rejected before anything is modified (so the seeds are untouched)
  {
    const auto seeds = make_seeds(true,true,true);
    auto lambda = seeds.state.clone(true);
    auto lqdp = dev_copy(seeds.qdp,"lqdp");
    auto lQ = dev_copy(seeds.Q,"lQ");
    TracersQdpAdjView dfq_acc("dfq_acc",num_elems);
    ElementsForcingST<Real> df_acc;
    df_acc.init(num_elems);
    df_acc.zero();

    params.limiter_option = 8;
    CHECK_THROWS (prim_run_subcycle_adj(dt,ckpt,lambda,lqdp,lQ,df_acc,dfq_acc));
    params.limiter_option = 9;

    params.dt_remap_factor = 3;
    CHECK_THROWS (prim_run_subcycle_adj(dt,ckpt,lambda,lqdp,lQ,df_acc,dfq_acc));
    params.dt_remap_factor = params.rsplit*params.dt_tracer_factor;

    // nstep not a multiple of dt_tracer_factor
    tl = tl0;
    tl.nstep += 1;
    PrimRunSubcycleCheckpoint bad_ckpt(num_elems,qsize);
    bad_ckpt.take();
    tl = tl0;
    CHECK_THROWS (prim_run_subcycle_adj(dt,bad_ckpt,lambda,lqdp,lQ,df_acc,dfq_acc));

    StateSnapshot no_ps(num_elems,false);
    no_ps.zero();
    CHECK_THROWS (prim_run_subcycle_adj(dt,ckpt,no_ps,lqdp,lQ,df_acc,dfq_acc));

    CHECK (rel_diff_state(seeds.state,lambda)==0);
    CHECK (max_rel_diff_tr(seeds.qdp,lqdp,qsize)==0);
  }
}

TEST_CASE("prim_run_subcycle_adjoint_dry")
{
  run_prim_run_subcycle_adjoint_test(false);
}

TEST_CASE("prim_run_subcycle_adjoint_moist")
{
  run_prim_run_subcycle_adjoint_test(true);
}

} // namespace Homme

#endif // HOMMEXX_ENABLE_FAD_TYPES
