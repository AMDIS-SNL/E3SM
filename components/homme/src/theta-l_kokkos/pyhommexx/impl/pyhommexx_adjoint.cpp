#include "pyhommexx.hpp"
#include "pyhommexx_utils.hpp"

#include "Context.hpp"
#include "ElementsState.hpp"
#include "SimulationParams.hpp"
#include "StateSnapshot.hpp"
#include "Tape.hpp"
#include "TimeLevel.hpp"
#include "Types.hpp"
#include "prim_advance_exp.hpp"

// Note: prim_step_adj replays the fwd run with the Real-typed objects of the Context
#ifdef HOMMEXX_ENABLE_FAD_TYPES
#include "CaarFunctor.hpp"
#include "CaarFunctorImpl.hpp"
#include "DirkFunctor.hpp"
#include "Elements.hpp"
#include "FunctorsBuffersManager.hpp"
#include "HybridVCoord.hpp"
#include "ReferenceElement.hpp"
#include "SphereOperators.hpp"
#include "mpi/MpiBuffersManager.hpp"
#include "ElementsForcing.hpp"
#include "prim_advance_adj.hpp"
#include "prim_run_subcycle_adj.hpp"
#include "prim_step_adj.hpp"
#endif

#include <ekat_assert.hpp>
#include <ekat_pack_kokkos.hpp>

#include <nanobind/ndarray.h>

#include <memory>
#include <vector>

namespace pyhommexx {

using namespace Homme;

namespace {

constexpr const char* adj_state_key = "pyhommexx_adj_state";

#ifdef HOMMEXX_ENABLE_FAD_TYPES
constexpr const char* adj_qdp_key = "pyhommexx_adj_qdp";
constexpr const char* prim_step_ckpt_key = "pyhommexx_prim_step_ckpt";
constexpr const char* adj_dx_fbm_key = "pyhommexx_adj_dx_fbm";
constexpr const char* adj_Q_key = "pyhommexx_adj_Q";
constexpr const char* call_ckpts_key = "pyhommexx_prim_run_subcycle_ckpts";
constexpr const char* dJ_dforcing_key = "pyhommexx_dJ_dforcing";
constexpr const char* dJ_dfq_key = "pyhommexx_dJ_dfq";

// One checkpoint per prim_run_subcycle_c call of the chain, in memory (indexed by the call).
using CallCheckpoints = std::vector<std::shared_ptr<PrimRunSubcycleCheckpoint>>;

// prim_advance_adj builds the transposed Jacobians of the CAAR and DIRK stages with Fad types whose
// derivatives are w.r.t. the state (DxFadTypeCaar/DxFadTypeDirk), so it needs their elements and functors
// in the Context. model_init only creates the Real (and dpfad, if enabled) ones: create the others here.
// This mirrors the setup of the adjoint unit tests (e.g., prim_step_adjoint_ut).
void ensure_dx_fad_stacks ()
{
  auto& c = Context::singleton();
  if (c.has<ElementsST<DxFadTypeCaar>>()) {
    return;
  }

  const auto& params  = c.get<SimulationParams>();
  const auto& geo     = c.get<ElementsGeometry>();
  const auto& ref_FE  = c.get<ReferenceElement>();
  const auto& hvcoord = c.get<HybridVCoord>();
  auto& bmm           = c.get<MpiBuffersManagerMap>();
  const int nelem     = geo.num_elems();

  // The elements, sharing the geometry views with the others
  auto& elems_caar = c.create<ElementsST<DxFadTypeCaar>>();
  elems_caar.init(nelem,true,params.scale_factor,params.laplacian_rigid_factor,params.alloc_sphere_coords);
  elems_caar.m_geometry = geo;

  auto& elems_dirk = c.create<ElementsST<DxFadTypeDirk>>();
  elems_dirk.init(nelem,true,params.scale_factor,params.laplacian_rigid_factor,params.alloc_sphere_coords);
  elems_dirk.m_geometry = geo;

  // The functors
  auto& sphop = c.create<SphereOperatorsST<DxFadTypeCaar>>(geo,ref_FE);

  auto& caar = c.create<CaarFunctorST<DxFadTypeCaar>>();
  caar.setup(elems_caar,ref_FE,hvcoord,sphop);
  caar.init_boundary_exchanges(bmm[MPI_EXCHANGE]);
  // Like the unit tests, don't run the limiter in the Jacobian (it only kicks in for extreme states,
  // where the straight-through derivative is the best we can do anyway)
  std::any_cast<CaarFunctorImplST<DxFadTypeCaar>&>(caar.impl()).m_run_limiter = false;

  auto& dirk = c.create<DirkFunctorST<DxFadTypeDirk>>(nelem);

  // Their scratch buffers. They are not carved out of the manager that model_init used (which
  // has already been allocated), so give them their own, and keep it alive as long as the Context.
  auto& fbm = std::any_cast<FunctorsBuffersManager&>(
      c.any_map().try_emplace(adj_dx_fbm_key,std::in_place_type<FunctorsBuffersManager>).first->second);
  fbm.request_size(caar.requested_buffer_size());
  fbm.request_size(dirk.requested_buffer_size());
  fbm.allocate();
  caar.init_buffers(fbm);
  dirk.init_buffers(fbm);
}

template<typename T>
T& get_from_any_map (const char* key, const char* what)
{
  auto& c = Context::singleton();
  EKAT_REQUIRE_MSG (c.any_map().find(key)!=c.any_map().end(),
      std::string("[pyhommexx] Error! ") + what + " not available.\n"
      " - call enable_adjoint() first (it requires qsize>0 and transport_alg=0 to set up the tracers adjoint).\n");
  return std::any_cast<T&>(c.any_map().at(key));
}
#endif

// The adjoint state. It includes ps_v, which the adjoint of a whole prim_run_subcycle_c
// call needs (the remap outputs ps_v, and the moist forcing reads it).
StateSnapshot& get_adj_state ()
{
  auto& c = Context::singleton();
  EKAT_REQUIRE_MSG (c.any_map().find(adj_state_key)!=c.any_map().end(),
      "[pyhommexx] Error! Adjoint not enabled. Call enable_adjoint() first.\n");
  return std::any_cast<StateSnapshot&>(c.any_map().at(adj_state_key));
}

// The same adjoint state, without ps_v (shallow copy: it shares the other views). This is what
// prim_advance_adj and prim_step_adj take: ps_v is neither read nor written by them, and
// their snapshots of the seeds don't hold it.
StateSnapshot get_adj_state_no_ps ()
{
  StateSnapshot s = get_adj_state();
  s.ps_v = decltype(s.ps_v)();
  return s;
}

template<bool ToPy>
void copy_adj_state_var (nb::ndarray<double>& arr, const nb::str& name)
{
  auto& s = get_adj_state();
  const int nelem = s.num_elems;

  std::vector<int> vector3dm_shape = {nelem,2,NP,NP,NUM_PHYSICAL_LEV};
  std::vector<int> scalar3dm_shape = {nelem,  NP,NP,NUM_PHYSICAL_LEV};
  std::vector<int> scalar3di_shape = {nelem,  NP,NP,NUM_INTERFACE_LEV};

  const std::string n (name.c_str());
  if (n=="ps") {
    check_shape(arr,std::vector<int>{nelem,NP,NP});
    EKAT_REQUIRE_MSG ((int)arr.dtype().bits==64,
        "[pyhommexx] Error! The input array must have dtype float64.\n");
    auto ps = s.ps_v;
    ExecViewUnmanaged<double***> a (vp2dp(arr.data()),nelem,NP,NP);
    using policy3_t = Kokkos::MDRangePolicy<ExecSpace,Kokkos::Rank<3>>;
    Kokkos::parallel_for(policy3_t({0,0,0},{nelem,NP,NP}),KOKKOS_LAMBDA (int ie, int ip, int jp) {
      if constexpr (ToPy) {
        a(ie,ip,jp) = ps(ie,ip,jp);
      } else {
        ps(ie,ip,jp) = a(ie,ip,jp);
      }
    });
    Kokkos::fence();
    return;
  }
  const bool is_vec = n=="uv";
  const bool is_int = n=="w" or n=="phi";
  if (n=="u" or n=="v" or n=="dp" or n=="vtheta_dp") {
    check_shape(arr,scalar3dm_shape);
  } else if (is_vec) {
    check_shape(arr,vector3dm_shape);
  } else if (is_int) {
    check_shape(arr,scalar3di_shape);
  } else {
    EKAT_ERROR_MSG("[pyhommexx] Unrecognized/unsupported adjoint state var '" + n + "'.\n"
                   " - valid names: u, v, uv, vtheta_dp, dp, w, phi, ps\n");
  }
  EKAT_REQUIRE_MSG ((int)arr.dtype().bits==64,
      "[pyhommexx] Error! The input array must have dtype float64.\n");

  auto v   = ekat::scalarize(s.v);
  auto vth = ekat::scalarize(s.vtheta_dp);
  auto dp  = ekat::scalarize(s.dp3d);
  auto w   = ekat::scalarize(s.w_i);
  auto phi = ekat::scalarize(s.phinh_i);

  ExecViewUnmanaged<double*****> vec_v (vp2dp(arr.data()),nelem,2,NP,NP,NUM_PHYSICAL_LEV);
  ExecViewUnmanaged<double****>  scl_m (vp2dp(arr.data()),nelem,  NP,NP,NUM_PHYSICAL_LEV);
  ExecViewUnmanaged<double****>  scl_i (vp2dp(arr.data()),nelem,  NP,NP,NUM_INTERFACE_LEV);

  enum { U, V, UV, VTH, DP, W, PHI };
  const int which = n=="u" ? U : n=="v" ? V : n=="uv" ? UV : n=="vtheta_dp" ? VTH :
                    n=="dp" ? DP : n=="w" ? W : PHI;

  const int nlev = is_int ? NUM_INTERFACE_LEV : NUM_PHYSICAL_LEV;
  using policy_t = Kokkos::MDRangePolicy<ExecSpace,Kokkos::Rank<4>>;
  policy_t p ({0,0,0,0},{nelem,NP,NP,nlev});

  if constexpr (ToPy) {
    Kokkos::parallel_for(p,KOKKOS_LAMBDA (int ie, int ip, int jp, int k) {
      switch (which) {
        case U:   scl_m(ie,ip,jp,k)   = v(ie,0,ip,jp,k); break;
        case V:   scl_m(ie,ip,jp,k)   = v(ie,1,ip,jp,k); break;
        case UV:  vec_v(ie,0,ip,jp,k) = v(ie,0,ip,jp,k);
                  vec_v(ie,1,ip,jp,k) = v(ie,1,ip,jp,k); break;
        case VTH: scl_m(ie,ip,jp,k)   = vth(ie,ip,jp,k); break;
        case DP:  scl_m(ie,ip,jp,k)   = dp (ie,ip,jp,k); break;
        case W:   scl_i(ie,ip,jp,k)   = w  (ie,ip,jp,k); break;
        default:  scl_i(ie,ip,jp,k)   = phi(ie,ip,jp,k); break;
      }
    });
  } else {
    Kokkos::parallel_for(p,KOKKOS_LAMBDA (int ie, int ip, int jp, int k) {
      switch (which) {
        case U:   v(ie,0,ip,jp,k)   = scl_m(ie,ip,jp,k); break;
        case V:   v(ie,1,ip,jp,k)   = scl_m(ie,ip,jp,k); break;
        case UV:  v(ie,0,ip,jp,k)   = vec_v(ie,0,ip,jp,k);
                  v(ie,1,ip,jp,k)   = vec_v(ie,1,ip,jp,k); break;
        case VTH: vth(ie,ip,jp,k)   = scl_m(ie,ip,jp,k); break;
        case DP:  dp (ie,ip,jp,k)   = scl_m(ie,ip,jp,k); break;
        case W:   w  (ie,ip,jp,k)   = scl_i(ie,ip,jp,k); break;
        default:  phi(ie,ip,jp,k)   = scl_i(ie,ip,jp,k); break;
      }
    });
  }
  Kokkos::fence();
}

} // anonymous namespace

void update_dynamics_levels ()
{
  Context::singleton().get<TimeLevel>().update_dynamics_levels(UpdateType::LEAPFROG);
}

void enable_adjoint ()
{
#ifdef HOMMEXX_ENABLE_FAD_TYPES
  auto& c = Context::singleton();
  auto& params = c.get<SimulationParams>();

  // Only supported configuration (for now)
  EKAT_REQUIRE_MSG (params.time_step_type==TimeStepType::ttype10_imex,
      "[pyhommexx::enable_adjoint] Error! Only time_step_type=10 (ttype10_imex) has an adjoint.\n");
  EKAT_REQUIRE_MSG (not params.prescribed_wind,
      "[pyhommexx::enable_adjoint] Error! 'prescribed_wind' is not supported.\n");

  const int nelem = c.get<ElementsState>().num_elems();

  params.store_fwd_state = true;
  ensure_imex_tape(nelem);
  ensure_dx_fad_stacks();
  // With ps_v (see get_adj_state)
  c.any_map().try_emplace(adj_state_key,std::in_place_type<StateSnapshot>,nelem,true);

  // The dJ/dF accumulator for fm and ft (fvtheta/fphi are not inputs of a prim_run_subcycle_c call)
  auto& dJ_dforcing = std::any_cast<ElementsForcingST<Real>&>(
      c.any_map().try_emplace(dJ_dforcing_key,std::in_place_type<ElementsForcingST<Real>>).first->second);
  if (dJ_dforcing.m_fm.size()==0) {
    dJ_dforcing.init(nelem);
    dJ_dforcing.zero();
  }

  // The tracers adjoint (needed by prim_step_adj and prim_run_subcycle_adj) only exists for
  // Eulerian transport: the qdp and Q adjoint states, the dJ/dfq accumulator, the checkpoint
  // prim_step_adj replays the fwd run from, and the per-call checkpoints of prim_run_subcycle_adj.
  if (params.qsize>0 and params.transport_alg==0) {
    c.any_map().try_emplace(adj_qdp_key,std::in_place_type<PrimStepQdpView>,"pyhommexx adj qdp",nelem);
    c.any_map().try_emplace(adj_Q_key,std::in_place_type<TracersQdpAdjView>,"pyhommexx adj Q",nelem);
    c.any_map().try_emplace(dJ_dfq_key,std::in_place_type<TracersQdpAdjView>,"pyhommexx dJ/dfq",nelem);
    c.any_map().try_emplace(prim_step_ckpt_key,std::in_place_type<PrimStepCheckpoint>,nelem,params.qsize);
    c.any_map().try_emplace(call_ckpts_key,std::in_place_type<CallCheckpoints>);
  }
#else
  EKAT_ERROR_MSG("[pyhommexx::enable_adjoint] Error! Adjoint requires homme to be built with HOMMEXX_ENABLE_FAD_TYPES=ON.\n");
#endif
}

void prim_advance_exp (const double dt, const bool compute_diagnostics, const nb::str& dtype)
{
  auto& tl = Context::singleton().get<TimeLevel>();
  dispatch_dtype(dtype,"prim_advance_exp",[&](auto tag) {
    using ST = typename decltype(tag)::type;
    Homme::prim_advance_exp<ST>(tl,dt,compute_diagnostics);
  });
}

void prim_advance_adj (const double dt)
{
#ifdef HOMMEXX_ENABLE_FAD_TYPES
  auto adj_state = get_adj_state_no_ps();
  Homme::prim_advance_adj(dt,adj_state);
#else
  (void)dt;
  EKAT_ERROR_MSG("[pyhommexx::prim_advance_adj] Error! Adjoint requires homme to be built with HOMMEXX_ENABLE_FAD_TYPES=ON.\n");
#endif
}

void zero_adj_state ()
{
  get_adj_state().zero();
}

void prim_step_checkpoint_take ()
{
#ifdef HOMMEXX_ENABLE_FAD_TYPES
  get_from_any_map<PrimStepCheckpoint>(prim_step_ckpt_key,"The prim_step checkpoint").take();
#else
  EKAT_ERROR_MSG("[pyhommexx::prim_step_checkpoint_take] Error! prim_step_adj requires homme to be built with HOMMEXX_ENABLE_FAD_TYPES=ON.\n");
#endif
}

void prim_step_adj (const double dt)
{
#ifdef HOMMEXX_ENABLE_FAD_TYPES
  auto& ckpt = get_from_any_map<PrimStepCheckpoint>(prim_step_ckpt_key,"The prim_step checkpoint");
  auto& qdp  = get_from_any_map<PrimStepQdpView>(adj_qdp_key,"The qdp adjoint state");
  auto adj_state = get_adj_state_no_ps();
  Homme::prim_step_adj(dt,ckpt,adj_state,qdp);
#else
  (void)dt;
  EKAT_ERROR_MSG("[pyhommexx::prim_step_adj] Error! prim_step_adj requires homme to be built with HOMMEXX_ENABLE_FAD_TYPES=ON.\n");
#endif
}

#ifdef HOMMEXX_ENABLE_FAD_TYPES
namespace {
// Copy between a qdp-shaped adjoint view (first qsize tracers) and a numpy array
template<bool ToPy>
void copy_adj_qdp (const nb::ndarray<double>& arr, const char* key = adj_qdp_key,
                   const char* what = "The qdp adjoint state")
{
  auto& adj_qdp = get_from_any_map<TracersQdpAdjView>(key,what);
  const int nelem = adj_qdp.extent_int(0);
  const int qsize = Context::singleton().get<SimulationParams>().qsize;

  const std::vector<int> shape = {nelem,qsize,NP,NP,NUM_PHYSICAL_LEV};
  EKAT_REQUIRE_MSG (arr.ndim()==shape.size(),
      std::string("[pyhommexx] Error! Wrong rank for the array of ") + what + " (expected (nelem,qsize,np,np,nlev)).\n");
  for (size_t i=0; i<shape.size(); ++i) {
    EKAT_REQUIRE_MSG (static_cast<int>(arr.shape(i))==shape[i],
        std::string("[pyhommexx] Error! Wrong shape for the array of ") + what + " (expected (nelem,qsize,np,np,nlev)).\n");
  }
  EKAT_REQUIRE_MSG ((int)arr.dtype().bits==64,
      "[pyhommexx] Error! The input array must have dtype float64.\n");

  auto q = ekat::scalarize(adj_qdp);
  ExecViewUnmanaged<double*****> v (vp2dp(arr.data()),nelem,qsize,NP,NP,NUM_PHYSICAL_LEV);
  using policy_t = Kokkos::MDRangePolicy<ExecSpace,Kokkos::Rank<5>>;
  policy_t p ({0,0,0,0,0},{nelem,qsize,NP,NP,NUM_PHYSICAL_LEV});
  Kokkos::parallel_for(p,KOKKOS_LAMBDA (int ie, int iq, int ip, int jp, int k) {
    if constexpr (ToPy) {
      v(ie,iq,ip,jp,k) = q(ie,iq,ip,jp,k);
    } else {
      q(ie,iq,ip,jp,k) = v(ie,iq,ip,jp,k);
    }
  });
  Kokkos::fence();
}
} // anonymous namespace
#endif

void zero_adj_qdp ()
{
#ifdef HOMMEXX_ENABLE_FAD_TYPES
  Kokkos::deep_copy(get_from_any_map<PrimStepQdpView>(adj_qdp_key,"The qdp adjoint state"),Real(0));
#else
  EKAT_ERROR_MSG("[pyhommexx::zero_adj_qdp] Error! Requires HOMMEXX_ENABLE_FAD_TYPES=ON.\n");
#endif
}

void get_adj_qdp (nb::ndarray<double>& arr)
{
#ifdef HOMMEXX_ENABLE_FAD_TYPES
  copy_adj_qdp<true>(arr);
#else
  (void)arr;
  EKAT_ERROR_MSG("[pyhommexx::get_adj_qdp] Error! Requires HOMMEXX_ENABLE_FAD_TYPES=ON.\n");
#endif
}

void set_adj_qdp (const nb::ndarray<double>& arr)
{
#ifdef HOMMEXX_ENABLE_FAD_TYPES
  copy_adj_qdp<false>(arr);
#else
  (void)arr;
  EKAT_ERROR_MSG("[pyhommexx::set_adj_qdp] Error! Requires HOMMEXX_ENABLE_FAD_TYPES=ON.\n");
#endif
}

void get_adj_state_var (nb::ndarray<double>& arr, const nb::str& name)
{
  copy_adj_state_var<true>(arr,name);
}

void set_adj_state_var (nb::ndarray<double>& arr, const nb::str& name)
{
  copy_adj_state_var<false>(arr,name);
}

// ------------------ Adjoint of a chain of prim_run_subcycle_c calls ------------------ //

#ifdef HOMMEXX_ENABLE_FAD_TYPES
namespace {
CallCheckpoints& get_call_checkpoints ()
{
  return get_from_any_map<CallCheckpoints>(call_ckpts_key,"The prim_run_subcycle checkpoints");
}

const PrimRunSubcycleCheckpoint& get_call_checkpoint (const int icall, const char* caller)
{
  const auto& ckpts = get_call_checkpoints();
  EKAT_REQUIRE_MSG (icall>=0 and icall<static_cast<int>(ckpts.size()) and ckpts[icall],
      std::string("[pyhommexx::") + caller + "] Error! No checkpoint for this call.\n"
      " - call: " + std::to_string(icall) + "\n"
      " - call prim_run_subcycle_checkpoint_take(icall) right before the forward(dt) to differentiate.\n");
  return *ckpts[icall];
}
} // anonymous namespace
#endif

#define PYHOMMEXX_REQUIRE_FAD(name) \
  EKAT_ERROR_MSG("[pyhommexx::" name "] Error! Requires homme to be built with HOMMEXX_ENABLE_FAD_TYPES=ON.\n")

void prim_run_subcycle_checkpoint_take (const int icall)
{
#ifdef HOMMEXX_ENABLE_FAD_TYPES
  EKAT_REQUIRE_MSG (icall>=0,
      "[pyhommexx::prim_run_subcycle_checkpoint_take] Error! The call index must be non-negative.\n");
  auto& ckpts = get_call_checkpoints();
  if (static_cast<int>(ckpts.size())<=icall) {
    ckpts.resize(icall+1);
  }
  if (not ckpts[icall]) {
    auto& c = Context::singleton();
    const int nelem = c.get<ElementsState>().num_elems();
    ckpts[icall] = std::make_shared<PrimRunSubcycleCheckpoint>(nelem,c.get<SimulationParams>().qsize);
  }
  ckpts[icall]->take();
#else
  (void)icall;
  PYHOMMEXX_REQUIRE_FAD("prim_run_subcycle_checkpoint_take");
#endif
}

void prim_run_subcycle_checkpoint_restore (const int icall)
{
#ifdef HOMMEXX_ENABLE_FAD_TYPES
  get_call_checkpoint(icall,"prim_run_subcycle_checkpoint_restore").restore();
#else
  (void)icall;
  PYHOMMEXX_REQUIRE_FAD("prim_run_subcycle_checkpoint_restore");
#endif
}

int get_num_prim_run_subcycle_checkpoints ()
{
#ifdef HOMMEXX_ENABLE_FAD_TYPES
  return static_cast<int>(get_call_checkpoints().size());
#else
  PYHOMMEXX_REQUIRE_FAD("get_num_prim_run_subcycle_checkpoints");
  return 0;
#endif
}

void clear_prim_run_subcycle_checkpoints ()
{
#ifdef HOMMEXX_ENABLE_FAD_TYPES
  get_call_checkpoints().clear();
#else
  PYHOMMEXX_REQUIRE_FAD("clear_prim_run_subcycle_checkpoints");
#endif
}

void prim_run_subcycle_adj (const double dt, const int icall)
{
#ifdef HOMMEXX_ENABLE_FAD_TYPES
  const auto& ckpt = get_call_checkpoint(icall,"prim_run_subcycle_adj");
  auto& adj_qdp = get_from_any_map<TracersQdpAdjView>(adj_qdp_key,"The qdp adjoint state");
  auto& adj_Q   = get_from_any_map<TracersQdpAdjView>(adj_Q_key,"The Q adjoint state");
  auto& dJ_dfq  = get_from_any_map<TracersQdpAdjView>(dJ_dfq_key,"The dJ/dfq accumulator");
  auto& dJ_dforcing = get_from_any_map<ElementsForcingST<Real>>(dJ_dforcing_key,"The dJ/dF accumulator");
  Homme::prim_run_subcycle_adj(dt,ckpt,get_adj_state(),adj_qdp,adj_Q,dJ_dforcing,dJ_dfq);
#else
  (void)dt; (void)icall;
  PYHOMMEXX_REQUIRE_FAD("prim_run_subcycle_adj");
#endif
}

void zero_adj_Q ()
{
#ifdef HOMMEXX_ENABLE_FAD_TYPES
  Kokkos::deep_copy(get_from_any_map<TracersQdpAdjView>(adj_Q_key,"The Q adjoint state"),Real(0));
#else
  PYHOMMEXX_REQUIRE_FAD("zero_adj_Q");
#endif
}

void get_adj_Q (nb::ndarray<double>& arr)
{
#ifdef HOMMEXX_ENABLE_FAD_TYPES
  copy_adj_qdp<true>(arr,adj_Q_key,"The Q adjoint state");
#else
  (void)arr;
  PYHOMMEXX_REQUIRE_FAD("get_adj_Q");
#endif
}

void set_adj_Q (const nb::ndarray<double>& arr)
{
#ifdef HOMMEXX_ENABLE_FAD_TYPES
  copy_adj_qdp<false>(arr,adj_Q_key,"The Q adjoint state");
#else
  (void)arr;
  PYHOMMEXX_REQUIRE_FAD("set_adj_Q");
#endif
}

void zero_forcing_adj ()
{
#ifdef HOMMEXX_ENABLE_FAD_TYPES
  auto& c = Context::singleton();
  get_from_any_map<ElementsForcingST<Real>>(dJ_dforcing_key,"The dJ/dF accumulator").zero();
  if (c.any_map().find(dJ_dfq_key)!=c.any_map().end()) {
    Kokkos::deep_copy(get_from_any_map<TracersQdpAdjView>(dJ_dfq_key,"The dJ/dfq accumulator"),Real(0));
  }
#else
  PYHOMMEXX_REQUIRE_FAD("zero_forcing_adj");
#endif
}

void get_forcing_adj (nb::ndarray<double>& arr, const nb::str& name)
{
#ifdef HOMMEXX_ENABLE_FAD_TYPES
  const std::string n (name.c_str());
  if (n=="fq") {
    copy_adj_qdp<true>(arr,dJ_dfq_key,"The dJ/dfq accumulator");
    return;
  }

  const auto& f = get_from_any_map<ElementsForcingST<Real>>(dJ_dforcing_key,"The dJ/dF accumulator");
  const int nelem = f.num_elems();
  EKAT_REQUIRE_MSG (n=="fm" or n=="fm_x" or n=="fm_y" or n=="fm_z" or n=="ft",
      "[pyhommexx::get_forcing_adj] Error! Unrecognized/unsupported forcing name '" + n + "'.\n"
      " - valid names: fm, fm_x, fm_y, fm_z, ft, fq\n");
  const bool is_vec = n=="fm";
  std::vector<int> shape = {nelem,NP,NP,NUM_PHYSICAL_LEV};
  if (is_vec) {
    shape.insert(shape.begin()+1,3);
  }
  EKAT_REQUIRE_MSG (arr.ndim()==shape.size(),
      "[pyhommexx::get_forcing_adj] Error! Wrong rank for the array (same shapes as get_forcing).\n");
  for (size_t i=0; i<shape.size(); ++i) {
    EKAT_REQUIRE_MSG (static_cast<int>(arr.shape(i))==shape[i],
        "[pyhommexx::get_forcing_adj] Error! Wrong shape for the array (same shapes as get_forcing).\n");
  }
  EKAT_REQUIRE_MSG ((int)arr.dtype().bits==64,
      "[pyhommexx::get_forcing_adj] Error! The array must have dtype float64.\n");

  // -1: all 3 components of fm; 0,1,2: one component of fm; 3: ft
  const int which = is_vec ? -1 : n=="fm_x" ? 0 : n=="fm_y" ? 1 : n=="fm_z" ? 2 : 3;
  auto fm = ekat::scalarize(f.m_fm);
  auto ft = ekat::scalarize(f.m_ft);
  ExecViewUnmanaged<double*****> vec (vp2dp(arr.data()),nelem,3,NP,NP,NUM_PHYSICAL_LEV);
  ExecViewUnmanaged<double****>  scl (vp2dp(arr.data()),nelem,  NP,NP,NUM_PHYSICAL_LEV);
  using policy_t = Kokkos::MDRangePolicy<ExecSpace,Kokkos::Rank<4>>;
  Kokkos::parallel_for(policy_t({0,0,0,0},{nelem,NP,NP,NUM_PHYSICAL_LEV}),
                       KOKKOS_LAMBDA (int ie, int ip, int jp, int k) {
    if (which==-1) {
      for (int d=0; d<3; ++d) vec(ie,d,ip,jp,k) = fm(ie,d,ip,jp,k);
    } else if (which<3) {
      scl(ie,ip,jp,k) = fm(ie,which,ip,jp,k);
    } else {
      scl(ie,ip,jp,k) = ft(ie,ip,jp,k);
    }
  });
  Kokkos::fence();
#else
  (void)arr; (void)name;
  PYHOMMEXX_REQUIRE_FAD("get_forcing_adj");
#endif
}

#undef PYHOMMEXX_REQUIRE_FAD

} // namespace pyhommexx
