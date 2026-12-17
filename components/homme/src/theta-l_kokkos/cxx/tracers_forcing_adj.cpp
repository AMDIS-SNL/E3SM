/********************************************************************************
 * HOMMEXX 1.0: Copyright of Sandia Corporation
 * This software is released under the BSD license
 * See the file 'COPYRIGHT' in the HOMMEXX/src/share/cxx directory
 *******************************************************************************/

#include "tracers_forcing_adj.hpp"

#include "Context.hpp"
#include "ElementsForcing.hpp"
#include "ElementsState.hpp"
#include "ForcingFunctor.hpp"
#include "FunctorsBuffersManager.hpp"
#include "SimulationParams.hpp"
#include "Tracers.hpp"

#include "profiling.hpp"

#include <ekat_pack_kokkos.hpp>

#include <algorithm>
#include <memory>
#include <type_traits>

namespace Homme
{

namespace {

using DxST = DxFadTypeForcing;

// Layout of the derivative components of DxST, per column (see DxFadTypeForcing).
constexpr int NPL = NUM_PHYSICAL_LEV;
constexpr int NIL = NUM_INTERFACE_LEV;
constexpr int off_dp  = 0;
constexpr int off_vth = 1*NPL;
constexpr int off_qdp = 2*NPL;     // tracer 0
constexpr int off_Q   = 3*NPL;     // tracer 0
constexpr int off_fq  = 4*NPL;     // tracer 0
constexpr int off_ft  = 5*NPL;
constexpr int off_phi = 6*NPL;     // NIL entries
constexpr int off_ps  = 6*NPL+NIL;
constexpr int NDX     = 6*NPL+NIL+1;
static_assert (std::is_same_v<DxST,SFadN<double,NDX>>,
               "DxFadTypeForcing does not match the derivative layout of tracers_forcing_adj.");

// The Dx-Fad objects the fwd replay runs on. The Dx-Fad ForcingFunctor takes its data from
// the Context at construction (by type), so the Dx-Fad state/forcing/tracers live there.
// The functor also reads some params at construction (qsize, theta_hydrostatic_mode, and
// whether ps is adjusted, i.e. dt_remap_factor==0), so it is rebuilt if any of them changed.
struct TracersForcingAdjScratch {
  void setup (const SimulationParams& params, const int nelem) {
    auto& c = Context::singleton();

    // Only the first tracer goes through Dx-Fad (see the header)
    const int ntr = std::min(params.qsize,1);

    auto& state   = c.create_if_not_there<ElementsStateST<DxST>>();
    auto& forcing = c.create_if_not_there<ElementsForcingST<DxST>>();
    auto& tracers = c.create_if_not_there<TracersST<DxST>>();
    bool realloc = false;
    if (state.num_elems()!=nelem) {
      state.init(nelem);
      realloc = true;
    }
    if (forcing.m_fm.size()==0 or forcing.num_elems()!=nelem) {
      forcing.init(nelem);
      realloc = true;
    }
    if (not tracers.inited() or tracers.num_elems()!=nelem or tracers.num_tracers()!=ntr) {
      tracers.init(nelem,ntr);
      realloc = true;
    }

    const bool adjust_ps = (params.dt_remap_factor==0);
    const bool same = m_ff and not realloc and
                      m_qsize==params.qsize and
                      m_hydrostatic==params.theta_hydrostatic_mode and
                      m_adjust_ps==adjust_ps;
    if (same) return;

    m_ff.reset();
    m_qsize = params.qsize;
    m_hydrostatic = params.theta_hydrostatic_mode;
    m_adjust_ps = adjust_ps;

    m_ff = std::make_shared<ForcingFunctorST<DxST>>();
    m_fbm = std::make_shared<FunctorsBuffersManager>();
    m_fbm->request_size(m_ff->requested_buffer_size());
    m_fbm->allocate();
    m_ff->init_buffers(*m_fbm);

    m_y = decltype(m_y)("tracers_forcing_adj y",nelem);
  }

  std::shared_ptr<ForcingFunctorST<DxST>>  m_ff;
  std::shared_ptr<FunctorsBuffersManager>  m_fbm;
  // J^T*lambda, per column, in the layout of the DxST derivative components
  ExecViewManaged<Real*[NP][NP][NDX]>      m_y;

  int  m_qsize = -1;
  bool m_hydrostatic = false;
  bool m_adjust_ps = false;
};

} // anonymous namespace

void tracers_forcing_adj (const Real dt, const int np1, const int np1_qdp,
                          const bool adjustment, const bool use_moisture,
                          StateSnapshot& adj_state,
                          TracersQdpAdjView& adj_qdp,
                          TracersQdpAdjView& adj_Q,
                          ElementsForcingST<Real>& dJ_dforcing,
                          TracersQdpAdjView& dJ_dfq)
{
  GPTLstart("tracers_forcing_adj");

  auto& c = Context::singleton();
  const auto& params = c.get<SimulationParams>();

  EKAT_REQUIRE_MSG ((std::is_same_v<ScalarValue,Real>),
      "[tracers_forcing_adj] Error! The fwd state must have Real scalar type.\n");
  EKAT_REQUIRE_MSG (not adjustment,
      "[tracers_forcing_adj] Error! Only adjustment=false is supported (as used by the standalone build's apply_cam_forcing).\n");

  const auto& state   = c.get<ElementsStateST<Real>>();
  const auto& forcing = c.get<ElementsForcingST<Real>>();
  const auto& tracers = c.get<TracersST<Real>>();
  const int nelem = state.num_elems();
  const int qsize = params.qsize;

  EKAT_REQUIRE_MSG (qsize>=0 and qsize<=QSIZE_D and tracers.num_tracers()>=qsize,
      "[tracers_forcing_adj] Error! Invalid number of tracers.\n");
  EKAT_REQUIRE_MSG (not use_moisture or qsize>=1,
      "[tracers_forcing_adj] Error! use_moisture requires qsize>=1.\n");
  EKAT_REQUIRE_MSG (adj_state.num_elems==nelem and adj_qdp.extent_int(0)==nelem and
                    adj_Q.extent_int(0)==nelem and dJ_dfq.extent_int(0)==nelem and
                    dJ_dforcing.num_elems()==nelem,
      "[tracers_forcing_adj] Error! Adjoint views have the wrong number of elements.\n");
  EKAT_REQUIRE_MSG (adj_state.ps_v.size()>0,
      "[tracers_forcing_adj] Error! adj_state.ps_v must be allocated.\n");

  auto& scratch = c.create_if_not_there<TracersForcingAdjScratch>();
  scratch.setup(params,nelem);

  const auto& state_dx   = c.get<ElementsStateST<DxST>>();
  const auto& forcing_dx = c.get<ElementsForcingST<DxST>>();
  const auto& tracers_dx = c.get<TracersST<DxST>>();
  const bool has_tr0 = qsize>=1;

  // ---- 1. Fwd inputs into the Dx-Fad copies, with the derivatives seeded ----
  // Values are copied on the whole pack span (padding included), as the Real fwd sees them;
  // derivatives are seeded on physical levels only, at the time levels tracers_forcing uses.
  {
    auto dp   = ekat::scalarize(state.m_dp3d);
    auto vth  = ekat::scalarize(state.m_vtheta_dp);
    auto phi  = ekat::scalarize(state.m_phinh_i);
    auto ps   = state.m_ps_v;
    auto ft   = ekat::scalarize(forcing.m_ft);
    auto qdp  = ekat::scalarize(tracers.qdp);
    auto Q    = ekat::scalarize(tracers.Q);
    auto fq   = ekat::scalarize(tracers.fq);

    auto dp_dx   = ekat::scalarize(state_dx.m_dp3d);
    auto vth_dx  = ekat::scalarize(state_dx.m_vtheta_dp);
    auto phi_dx  = ekat::scalarize(state_dx.m_phinh_i);
    auto ps_dx   = state_dx.m_ps_v;
    auto ft_dx   = ekat::scalarize(forcing_dx.m_ft);
    auto qdp_dx  = ekat::scalarize(tracers_dx.qdp);
    auto Q_dx    = ekat::scalarize(tracers_dx.Q);
    auto fq_dx   = ekat::scalarize(tracers_dx.fq);

    constexpr int nmid = NUM_LEV*VECTOR_SIZE;
    constexpr int nint = NUM_LEV_P*VECTOR_SIZE;

    const auto set = KOKKOS_LAMBDA (DxST& a, const Real val, const bool seed, const int idx) {
      a.val() = val;
      a.zero();
      if (seed) a.fastAccessDx(idx) = 1.0;
    };

    using md4_t = Kokkos::MDRangePolicy<ExecSpace,Kokkos::Rank<4>>;
    Kokkos::parallel_for(md4_t({0,0,0,0},{nelem,NP,NP,nint}),
                         KOKKOS_LAMBDA (const int ie, const int i, const int j, const int k) {
      if (k<nmid) {
        set(dp_dx (ie,np1,i,j,k), dp (ie,np1,i,j,k), k<NPL, off_dp +k);
        set(vth_dx(ie,np1,i,j,k), vth(ie,np1,i,j,k), k<NPL, off_vth+k);
        set(ft_dx (ie,    i,j,k), ft (ie,    i,j,k), k<NPL, off_ft +k);
        if (has_tr0) {
          set(qdp_dx(ie,np1_qdp,0,i,j,k), qdp(ie,np1_qdp,0,i,j,k), k<NPL, off_qdp+k);
          set(Q_dx  (ie,        0,i,j,k), Q  (ie,        0,i,j,k), k<NPL, off_Q  +k);
          set(fq_dx (ie,        0,i,j,k), fq (ie,        0,i,j,k), k<NPL, off_fq +k);
        }
      }
      set(phi_dx(ie,np1,i,j,k), phi(ie,np1,i,j,k), k<NIL, off_phi+k);
      if (k==0) {
        set(ps_dx(ie,np1,i,j), ps(ie,np1,i,j), true, off_ps);
      }
    });
    Kokkos::fence();
  }

  // ---- 2. Fwd replay on the Dx-Fad copies ----
  scratch.m_ff->tracers_forcing(dt,np1,np1_qdp,false,use_moisture);
  Kokkos::fence();

  // ---- 3. Reverse, one column at a time ----
  {
    using FFR = ForcingFunctorST<Real>;

    auto qdp  = ekat::scalarize(tracers.qdp);
    auto fq   = ekat::scalarize(tracers.fq);

    auto dp_dx   = ekat::scalarize(state_dx.m_dp3d);
    auto vth_dx  = ekat::scalarize(state_dx.m_vtheta_dp);
    auto phi_dx  = ekat::scalarize(state_dx.m_phinh_i);
    auto ps_dx   = state_dx.m_ps_v;
    auto fvth_dx = ekat::scalarize(forcing_dx.m_fvtheta);
    auto fphi_dx = ekat::scalarize(forcing_dx.m_fphi);
    auto qdp_dx  = ekat::scalarize(tracers_dx.qdp);
    auto Q_dx    = ekat::scalarize(tracers_dx.Q);

    auto a_dp   = ekat::scalarize(adj_state.dp3d);
    auto a_vth  = ekat::scalarize(adj_state.vtheta_dp);
    auto a_phi  = ekat::scalarize(adj_state.phinh_i);
    auto a_ps   = adj_state.ps_v;
    auto a_qdp  = ekat::scalarize(adj_qdp);
    auto a_Q    = ekat::scalarize(adj_Q);
    auto a_fq   = ekat::scalarize(dJ_dfq);
    auto a_ft   = ekat::scalarize(dJ_dforcing.m_ft);
    auto a_fvth = ekat::scalarize(dJ_dforcing.m_fvtheta);
    auto a_fphi = ekat::scalarize(dJ_dforcing.m_fphi);
    auto y      = scratch.m_y;

    using md3_t = Kokkos::MDRangePolicy<ExecSpace,Kokkos::Rank<3>>;
    Kokkos::parallel_for(md3_t({0,0,0},{nelem,NP,NP}),
                         KOKKOS_LAMBDA (const int ie, const int i, const int j) {
      // 3a. Tracers 1..qsize-1, by hand (keep in sync with TagTracers in ForcingFunctor.hpp):
      //       qdp_out = qdp + clip_fqdt(dt*fq,qdp),   Q_out = qdp_out/dp_out,
      //     where dp_out is dp3d after tracers_forcing (= dp3d if dry). The seed on Q_out
      //     gives a seed on dp_out, which is added to that of the Dx-Fad part below.
      for (int iq=1; iq<qsize; ++iq) {
        for (int k=0; k<NPL; ++k) {
          const Real dp_out  = dp_dx(ie,np1,i,j,k).val();
          const Real qdp_in  = qdp(ie,np1_qdp,iq,i,j,k);
          const Real fqdt    = dt*fq(ie,iq,i,j,k);
          const Real qdp_out = qdp_in + FFR::clip_fqdt(fqdt,qdp_in);

          const Real lQ = a_Q(ie,iq,i,j,k);
          const Real lqdp_out = a_qdp(ie,iq,i,j,k) + lQ/dp_out;
          a_dp(ie,i,j,k) -= lQ*qdp_out/(dp_out*dp_out);

          switch (FFR::fqdt_clip_branch(fqdt,qdp_in)) {
            case FFR::FqdtClip::Inactive:   // qdp_out = qdp_in + dt*fq
              a_qdp(ie,iq,i,j,k) = lqdp_out;
              a_fq(ie,iq,i,j,k) += dt*lqdp_out;
              break;
            case FFR::FqdtClip::Zero:       // qdp_out = qdp_in
              a_qdp(ie,iq,i,j,k) = lqdp_out;
              break;
            case FFR::FqdtClip::NegQdp:     // qdp_out = 0
              a_qdp(ie,iq,i,j,k) = 0;
              break;
          }
          a_Q(ie,iq,i,j,k) = 0;   // the fwd does not read Q of these tracers
        }
      }

      // 3b. The Dx-Fad part: y = J^T * lambda, with J the column Jacobian of the outputs
      //     (dp3d, ps_v, vtheta_dp, phinh_i, qdp/Q of tracer 0, fvtheta, fphi) w.r.t. the
      //     seeded inputs. Outputs the fwd does not modify (vtheta_dp, phinh_i, and dp3d/ps_v
      //     if dry) have an identity Jacobian row, so they pass their seed through.
      auto yc = Kokkos::subview(y,ie,i,j,Kokkos::ALL());
      for (int n=0; n<NDX; ++n) yc(n) = 0;
      const auto add = [&] (const DxST& out, const Real lambda) {
        if (lambda==0) return;
        for (int n=0; n<NDX; ++n) yc(n) += lambda*out.fastAccessDx(n);
      };
      for (int k=0; k<NPL; ++k) {
        add(dp_dx  (ie,np1,i,j,k), a_dp  (ie,i,j,k));
        add(vth_dx (ie,np1,i,j,k), a_vth (ie,i,j,k));
        add(fvth_dx(ie,    i,j,k), a_fvth(ie,i,j,k));
        if (has_tr0) {
          add(qdp_dx(ie,np1_qdp,0,i,j,k), a_qdp(ie,0,i,j,k));
          add(Q_dx  (ie,        0,i,j,k), a_Q  (ie,0,i,j,k));
        }
      }
      for (int k=0; k<NIL; ++k) {
        add(phi_dx (ie,np1,i,j,k), a_phi (ie,i,j,k));
        add(fphi_dx(ie,    i,j,k), a_fphi(ie,i,j,k));
      }
      add(ps_dx(ie,np1,i,j), a_ps(ie,i,j));

      // 3c. Scatter y. The state/qdp/Q adjoints are overwritten (lambda before the call);
      //     the forcing adjoints are accumulated. fvtheta/fphi are consumed (zeroed).
      for (int k=0; k<NPL; ++k) {
        a_dp (ie,i,j,k)  = yc(off_dp +k);
        a_vth(ie,i,j,k)  = yc(off_vth+k);
        a_ft (ie,i,j,k) += yc(off_ft +k);
        if (has_tr0) {
          a_qdp(ie,0,i,j,k)  = yc(off_qdp+k);
          a_Q  (ie,0,i,j,k)  = yc(off_Q  +k);
          a_fq (ie,0,i,j,k) += yc(off_fq +k);
        }
      }
      for (int k=0; k<NIL; ++k) {
        a_phi(ie,i,j,k) = yc(off_phi+k);
      }
      a_ps(ie,i,j) = yc(off_ps);
      for (int k=0; k<NUM_LEV*VECTOR_SIZE; ++k) {
        a_fvth(ie,i,j,k) = 0;
      }
      for (int k=0; k<NUM_LEV_P*VECTOR_SIZE; ++k) {
        a_fphi(ie,i,j,k) = 0;
      }
    });
    Kokkos::fence();
  }

  GPTLstop("tracers_forcing_adj");
}

} // namespace Homme
