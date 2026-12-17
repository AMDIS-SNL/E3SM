/********************************************************************************
 * HOMMEXX 1.0: Copyright of Sandia Corporation
 * This software is released under the BSD license
 * See the file 'COPYRIGHT' in the HOMMEXX/src/share/cxx directory
 *******************************************************************************/

// Tests of tracers_forcing_adj, the adjoint of
// ForcingFunctor::tracers_forcing(adjustment=false), alone and composed with
// states_forcing_adj (i.e., the adjoint of apply_cam_forcing in the standalone build):
//  - dot-product tests <lambda, J*d> == <J^T*lambda, d>, where J*d is the exact tangent
//    computed by the DpFad-typed fwd code (ForcingFunctorST<DpFadType>), and J^T*lambda
//    comes from the adjoint routines, on the Real objects in the Context (as in a run);
//  - central finite-difference checks of dJ/dFT and dJ/dFQ, and of the gradient along a
//    direction in all the inputs.
// Each is run dry and moist, hydrostatic and non-hydrostatic, with qsize>1 (tracer 0 goes
// through Dx-Fad in the adjoint, the others are differentiated by hand), and with tracer
// data such that every branch of the qdp>=0 clip (ForcingFunctorST::clip_fqdt) is active
// somewhere, both for tracer 0 and for the other tracers.

#include <catch2/catch.hpp>

#include "Context.hpp"
#include "ElementsForcing.hpp"
#include "ElementsGeometry.hpp"
#include "ElementsState.hpp"
#include "ForcingFunctor.hpp"
#include "FunctorsBuffersManager.hpp"
#include "HybridVCoord.hpp"
#include "PhysicalConstants.hpp"
#include "SimulationParams.hpp"
#include "StateSnapshot.hpp"
#include "Tracers.hpp"
#include "Types.hpp"
#include "tracers_forcing_adj.hpp"

#include "thetal_ut_utils.hpp"
#include "utilities/TestUtils.hpp"

#include <ekat_comm.hpp>
#include <ekat_pack_kokkos.hpp>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <string>

#ifdef HOMMEXX_ENABLE_FAD_TYPES

using namespace Homme;

namespace {

constexpr int NPL = NUM_PHYSICAL_LEV;
constexpr int NIL = NUM_INTERFACE_LEV;

using rngAlg = std::mt19937_64;
using RPDF = std::uniform_real_distribution<Real>;

// Finalizes the Context when going out of scope (also if a REQUIRE throws)
struct ContextFinalizer {
  ~ContextFinalizer () { Context::finalize_singleton(); }
};

// ------------------------------ dot products ------------------------------ //
// All on physical levels only (padding never enters the fwd outputs we look at).

double dot_state (const StateSnapshot& a, const StateSnapshot& b) {
  return dot(ekat::scalarize(a.v),        ekat::scalarize(b.v),        NPL)
       + dot(ekat::scalarize(a.vtheta_dp),ekat::scalarize(b.vtheta_dp),NPL)
       + dot(ekat::scalarize(a.dp3d),     ekat::scalarize(b.dp3d),     NPL)
       + dot(ekat::scalarize(a.w_i),      ekat::scalarize(b.w_i),      NIL)
       + dot(ekat::scalarize(a.phinh_i),  ekat::scalarize(b.phinh_i),  NIL)
       + dot(a.ps_v,b.ps_v);
}

// sum over ie, iq<qsize, i, j, physical lev, of two (ie,iq,i,j,lev) Pack views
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

double dot_ft (const ElementsForcingST<Real>& a, const ElementsForcingST<Real>& b) {
  return dot(ekat::scalarize(a.m_ft),ekat::scalarize(b.m_ft),NPL);
}
double dot_fm (const ElementsForcingST<Real>& a, const ElementsForcingST<Real>& b) {
  return dot(ekat::scalarize(a.m_fm),ekat::scalarize(b.m_fm),NPL);
}
double dot_fvth_fphi (const ElementsForcingST<Real>& a, const ElementsForcingST<Real>& b) {
  return dot(ekat::scalarize(a.m_fvtheta),ekat::scalarize(b.m_fvtheta),NPL)
       + dot(ekat::scalarize(a.m_fphi),   ekat::scalarize(b.m_fphi),   NIL);
}

// ------------------------------ data movement ------------------------------ //

// dst(ie,iq,...) = src(ie,iq,...) for iq<qsize, all levels (incl. padding)
template<typename V1, typename V2>
void copy_tr (const V1& dst, const V2& src, const int qsize) {
  auto dh = Kokkos::create_mirror(dst); Kokkos::deep_copy(dh,dst);
  auto sh = Kokkos::create_mirror(src); Kokkos::deep_copy(sh,src);
  for (int ie=0; ie<dh.extent_int(0); ++ie)
    for (int iq=0; iq<qsize; ++iq)
      for (int i=0; i<NP; ++i)
        for (int j=0; j<NP; ++j)
          for (int l=0; l<NUM_LEV; ++l)
            dh(ie,iq,i,j,l) = sh(ie,iq,i,j,l);
  Kokkos::deep_copy(dst,dh);
}

// The qdp time level `slot` of a full qdp view, from/to a single-slot view
template<typename VFull>
void get_slot (const TracersQdpAdjView& dst, const VFull& qdp, const int slot) {
  Kokkos::deep_copy(dst,Kokkos::subview(qdp,Kokkos::ALL(),slot,Kokkos::ALL(),Kokkos::ALL(),
                                        Kokkos::ALL(),Kokkos::ALL()));
}
template<typename VFull>
void set_slot (const VFull& qdp, const TracersQdpAdjView& src, const int slot) {
  Kokkos::deep_copy(Kokkos::subview(qdp,Kokkos::ALL(),slot,Kokkos::ALL(),Kokkos::ALL(),
                                    Kokkos::ALL(),Kokkos::ALL()),src);
}

// The Real entries of a (host) view of Reals or of Packs of Reals, as a flat array
template<typename V>
std::pair<Real*,size_t> flat (const V& v) {
  using T = typename V::non_const_value_type;
  if constexpr (ekat::IsPack<T>::value) {
    return {reinterpret_cast<Real*>(v.data()), v.span()*T::n};
  } else {
    return {v.data(), v.span()};
  }
}

// y += alpha*x, over the whole span
template<typename V>
void axpy (const V& y, const Real alpha, const V& x) {
  auto yh = Kokkos::create_mirror(y); Kokkos::deep_copy(yh,y);
  auto xh = Kokkos::create_mirror(x); Kokkos::deep_copy(xh,x);
  auto [ys,n] = flat(yh);
  auto xs = flat(xh).first;
  for (size_t i=0; i<n; ++i) ys[i] += alpha*xs[i];
  Kokkos::deep_copy(y,yh);
}

// x(i) = U(-1,1)*|ref(i)| (a relative perturbation), over the whole span
template<typename V>
void rand_rel (const V& x, const V& ref, rngAlg& engine) {
  auto xh = Kokkos::create_mirror(x);
  auto rh = Kokkos::create_mirror(ref); Kokkos::deep_copy(rh,ref);
  auto [xs,n] = flat(xh);
  auto rs = flat(rh).first;
  RPDF pdf(-1,1);
  for (size_t i=0; i<n; ++i) xs[i] = pdf(engine)*std::abs(rs[i]);
  Kokkos::deep_copy(x,xh);
}

// x(i) = U(-1,1), over the whole span
template<typename V>
void rand_unit (const V& x, rngAlg& engine) {
  auto xh = Kokkos::create_mirror(x);
  genRandArray(xh,engine,RPDF(-1,1));
  Kokkos::deep_copy(x,xh);
}

// Derivative 0 of the DpFad state at time level tl := d (physical levels)
template<typename FadView, typename RealView>
void set_deriv_tl (const FadView& fad, const RealView& real, const int tl, const int nlev) {
  auto fh = Kokkos::create_mirror(fad);  Kokkos::deep_copy(fh,fad);
  auto rh = Kokkos::create_mirror(real); Kokkos::deep_copy(rh,real);
  auto fs = ekat::scalarize(fh);
  auto rs = ekat::scalarize(rh);
  for (int ie=0; ie<rs.extent_int(0); ++ie)
    for (int i=0; i<NP; ++i) for (int j=0; j<NP; ++j) for (int k=0; k<nlev; ++k)
      fs(ie,tl,i,j,k).fastAccessDx(0) = rs(ie,i,j,k);
  Kokkos::deep_copy(fad,fh);
}

void set_state_deriv (const ElementsStateST<DpFadType>& s, const int tl, const StateSnapshot& d) {
  {
    auto fh = Kokkos::create_mirror(s.m_v); Kokkos::deep_copy(fh,s.m_v);
    auto rh = Kokkos::create_mirror(d.v);   Kokkos::deep_copy(rh,d.v);
    auto fs = ekat::scalarize(fh);
    auto rs = ekat::scalarize(rh);
    for (int ie=0; ie<d.num_elems; ++ie) for (int comp=0; comp<2; ++comp)
      for (int i=0; i<NP; ++i) for (int j=0; j<NP; ++j) for (int k=0; k<NPL; ++k)
        fs(ie,tl,comp,i,j,k).fastAccessDx(0) = rs(ie,comp,i,j,k);
    Kokkos::deep_copy(s.m_v,fh);
  }
  set_deriv_tl(s.m_vtheta_dp,d.vtheta_dp,tl,NPL);
  set_deriv_tl(s.m_dp3d,     d.dp3d,     tl,NPL);
  set_deriv_tl(s.m_w_i,      d.w_i,      tl,NIL);
  set_deriv_tl(s.m_phinh_i,  d.phinh_i,  tl,NIL);
  auto ph = Kokkos::create_mirror(s.m_ps_v); Kokkos::deep_copy(ph,s.m_ps_v);
  auto dh = Kokkos::create_mirror(d.ps_v);   Kokkos::deep_copy(dh,d.ps_v);
  for (int ie=0; ie<d.num_elems; ++ie)
    for (int i=0; i<NP; ++i) for (int j=0; j<NP; ++j)
      ph(ie,tl,i,j).fastAccessDx(0) = dh(ie,i,j);
  Kokkos::deep_copy(s.m_ps_v,ph);
}

// A full set of inputs (or of a direction in input space) of tracers_forcing+states_forcing,
// or of seeds on their outputs (with the obvious reinterpretation of the fields).
struct Data {
  Data (const int ne) : x(ne,true), qdp("qdp",ne), Q("Q",ne), fq("fq",ne) { f.init(ne); f.zero(); }
  StateSnapshot x;          // state at np1 (incl. ps_v)
  TracersQdpAdjView qdp;    // qdp at np1_qdp
  TracersQdpAdjView Q;
  TracersQdpAdjView fq;
  ElementsForcingST<Real> f;
};

void deep_copy_data (Data& dst, const Data& src) {
  dst.x.deep_copy(src.x);
  Kokkos::deep_copy(dst.x.ps_v,src.x.ps_v);
  Kokkos::deep_copy(dst.qdp,src.qdp);
  Kokkos::deep_copy(dst.Q,src.Q);
  Kokkos::deep_copy(dst.fq,src.fq);
  Kokkos::deep_copy(dst.f.m_fm,src.f.m_fm);
  Kokkos::deep_copy(dst.f.m_ft,src.f.m_ft);
  Kokkos::deep_copy(dst.f.m_fvtheta,src.f.m_fvtheta);
  Kokkos::deep_copy(dst.f.m_fphi,src.f.m_fphi);
}

// Counts of the clip branches, for tracer 0 (Dx-Fad in the adjoint) and the others (by hand)
struct ClipCounts { int inactive[2] = {0,0}, zero[2] = {0,0}, negqdp[2] = {0,0}; };

// Tracer data with all clip branches active somewhere, away from the kinks (so that FD
// perturbations don't switch branch). Tracer 0 is water vapor (small Q).
ClipCounts make_tracers (Data& u, const Real dt, rngAlg& engine, const int qsize) {
  auto dp = Kokkos::create_mirror(u.x.dp3d); Kokkos::deep_copy(dp,u.x.dp3d);
  auto qdp = Kokkos::create_mirror(u.qdp);
  auto Q   = Kokkos::create_mirror(u.Q);
  auto fq  = Kokkos::create_mirror(u.fq);
  auto qs  = ekat::scalarize(qdp);
  auto Qs  = ekat::scalarize(Q);
  auto fqs = ekat::scalarize(fq);
  auto dps = ekat::scalarize(dp);
  Kokkos::deep_copy(qdp,1.0);
  Kokkos::deep_copy(Q,0.0);
  Kokkos::deep_copy(fq,0.0);
  RPDF u01(0,1);
  ClipCounts cc;
  for (int ie=0; ie<qdp.extent_int(0); ++ie)
    for (int iq=0; iq<qsize; ++iq)
      for (int i=0; i<NP; ++i)
        for (int j=0; j<NP; ++j)
          for (int k=0; k<NPL; ++k) {
            const int g = iq==0 ? 0 : 1;
            const Real Qv = iq==0 ? 0.002+0.018*u01(engine) : 0.1+0.9*u01(engine);
            const Real qdp_ref = Qv*dps(ie,i,j,k);
            const Real r = u01(engine);
            Real q, fqdt;
            if (r<0.6) {          // inactive: qdp+fqdt >= qdp/2 > 0
              q = qdp_ref;
              fqdt = (u01(engine)-0.5)*q;
              ++cc.inactive[g];
            } else if (r<0.8) {   // NegQdp: qdp>0, qdp+fqdt <= -qdp/2
              q = qdp_ref;
              fqdt = -(1.5+1.5*u01(engine))*q;
              ++cc.negqdp[g];
            } else {              // Zero: qdp<0, fqdt<0
              q = -(0.05+0.45*u01(engine))*qdp_ref;
              fqdt = (0.5+1.5*u01(engine))*q;
              ++cc.zero[g];
            }
            qs (ie,iq,i,j,k) = q;
            Qs (ie,iq,i,j,k) = Qv;
            fqs(ie,iq,i,j,k) = fqdt/dt;
          }
  Kokkos::deep_copy(u.qdp,qdp);
  Kokkos::deep_copy(u.Q,Q);
  Kokkos::deep_copy(u.fq,fq);
  return cc;
}

} // anonymous namespace

TEST_CASE("tracers_forcing_adjoint", "[forcing_adjoint]") {
  constexpr int num_elems = 2;
  constexpr int qsize = 3;
  static_assert(qsize<=QSIZE_D, "Not enough tracers in this build.\n");

  std::random_device rd;
  const unsigned int catchRngSeed = Catch::rngSeed();
  const unsigned int seed = catchRngSeed==0 ? rd() : catchRngSeed;
  std::cout << "seed: " << seed << (catchRngSeed==0 ? " (catch rng seed was 0)\n" : "\n");
  rngAlg engine(seed);

  ContextFinalizer context_finalizer;
  auto& c = Context::singleton();
  c.create<ekat::Comm>(MPI_COMM_WORLD);
  auto& p = c.create<SimulationParams>();
  p.qsize = qsize;
  p.dt_remap_factor = 1;   // rsplit>0 (vertically Lagrangian): ps is not adjusted

  auto& hv = c.create<HybridVCoord>();
  hv.random_init(seed);

  auto& geo = c.create<ElementsGeometry>();
  geo.init(num_elems,true, /* alloc_gradphis = */ true, PhysicalConstants::rearth0);
  geo.randomize(seed);

  // Real objects (what the adjoint works with, as in a run)
  auto& state   = c.create<ElementsStateST<Real>>();
  auto& forcing = c.create<ElementsForcingST<Real>>();
  auto& tracers = c.create<TracersST<Real>>();
  state.init(num_elems);
  forcing.init(num_elems);
  tracers.init(num_elems,qsize);

  // DpFad objects, for the exact fwd tangent
  auto& state_dp   = c.create<ElementsStateST<DpFadType>>();
  auto& forcing_dp = c.create<ElementsForcingST<DpFadType>>();
  auto& tracers_dp = c.create<TracersST<DpFadType>>();
  state_dp.init(num_elems);
  forcing_dp.init(num_elems);
  tracers_dp.init(num_elems,qsize);

  // Use nonzero time level / qdp slot, to check they are handled right
  const int np1 = 1;
  const int np1_qdp = 1;
  const Real dt = 300.0;

  for (const bool moist : {false, true}) {
    for (const bool hydrostatic : {true, false}) {
      const std::string cfg = std::string(moist ? "moist" : "dry") +
                              (hydrostatic ? ", hydrostatic" : ", non-hydrostatic");
      std::cout << " -> " << cfg << "\n";
      p.theta_hydrostatic_mode = hydrostatic;

      // The functors read params at construction, so build them for each config
      ForcingFunctorST<Real> ff;
      FunctorsBuffersManager fbm;
      fbm.request_size(ff.requested_buffer_size());
      fbm.allocate();
      ff.init_buffers(fbm);

      ForcingFunctorST<DpFadType> ff_dp;
      FunctorsBuffersManager fbm_dp;
      fbm_dp.request_size(ff_dp.requested_buffer_size());
      fbm_dp.allocate();
      ff_dp.init_buffers(fbm_dp);

      // ===================== Base point ===================== //
      Data u0(num_elems);
      state.randomize(seed,hv);
      state.take_snapshot(u0.x,np1,true);
      const ClipCounts cc = make_tracers(u0,dt,engine,qsize);
      {
        auto ft = Kokkos::create_mirror(u0.f.m_ft);
        auto fm = Kokkos::create_mirror(u0.f.m_fm);
        genRandArray(ft,engine,RPDF(-1e-3,1e-3));
        genRandArray(fm,engine,RPDF(-1e-3,1e-3));
        Kokkos::deep_copy(u0.f.m_ft,ft);
        Kokkos::deep_copy(u0.f.m_fm,fm);
      }
      for (int g : {0,1}) {
        REQUIRE (cc.inactive[g]>0);
        REQUIRE (cc.zero[g]>0);
        REQUIRE (cc.negqdp[g]>0);
      }

      // Load inputs u into the Real objects in the Context
      auto load = [&](const Data& u) {
        state.import_snapshot(u.x,np1,true);
        set_slot(tracers.qdp,u.qdp,np1_qdp);
        copy_tr(tracers.Q,u.Q,qsize);
        copy_tr(tracers.fq,u.fq,qsize);
        Kokkos::deep_copy(forcing.m_ft,u.f.m_ft);
        Kokkos::deep_copy(forcing.m_fm,u.f.m_fm);
        Kokkos::deep_copy(forcing.m_fvtheta,0);
        Kokkos::deep_copy(forcing.m_fphi,0);
        Kokkos::fence();
      };
      // Outputs of the Real fwd currently in the Context
      auto outputs = [&](Data& y) {
        state.take_snapshot(y.x,np1,true);
        get_slot(y.qdp,tracers.qdp,np1_qdp);
        copy_tr(y.Q,tracers.Q,qsize);
        Kokkos::deep_copy(y.f.m_fvtheta,forcing.m_fvtheta);
        Kokkos::deep_copy(y.f.m_fphi,forcing.m_fphi);
      };
      // <lambda, outputs>; the forcing part (fvtheta,fphi) only if not composed
      auto dot_out = [&](const Data& lam, const Data& y, const bool compose) {
        double s = dot_state(lam.x,y.x) + dot_tr(lam.qdp,y.qdp,qsize) + dot_tr(lam.Q,y.Q,qsize);
        if (not compose) s += dot_fvth_fphi(lam.f,y.f);
        return s;
      };
      // <g, d> over the inputs; fm only if composed (tracers_forcing does not read it)
      auto dot_in = [&](const Data& g, const Data& d, const bool compose) {
        double s = dot_state(g.x,d.x) + dot_tr(g.qdp,d.qdp,qsize) + dot_tr(g.Q,d.Q,qsize)
                 + dot_tr(g.fq,d.fq,qsize) + dot_ft(g.f,d.f);
        if (compose) s += dot_fm(g.f,d.f);
        return s;
      };

      auto run_fwd = [&](const bool compose) {
        ff.tracers_forcing(dt,np1,np1_qdp,false,moist);
        if (compose) ff.states_forcing(dt,np1);
        Kokkos::fence();
      };

      // J(u) = <lambda, fwd(u)>
      auto eval_J = [&](const Data& u, const Data& lam, const bool compose) {
        load(u);
        run_fwd(compose);
        Data y(num_elems);
        outputs(y);
        return dot_out(lam,y,compose);
      };

      // The adjoint: returns dJ/du for J = <lambda, fwd(u0)>
      auto run_adj = [&](const Data& lam, const bool compose) {
        load(u0);
        const auto before = state.take_snapshot(np1,true);
        Data g(num_elems);
        deep_copy_data(g,lam);   // g.x, g.qdp, g.Q hold the output seeds
        g.f.zero();
        Kokkos::deep_copy(g.fq,0);
        if (compose) {
          ff.states_forcing_adj(dt,np1,g.x,g.f);
        } else {
          Kokkos::deep_copy(g.f.m_fvtheta,lam.f.m_fvtheta);
          Kokkos::deep_copy(g.f.m_fphi,lam.f.m_fphi);
        }
        tracers_forcing_adj(dt,np1,np1_qdp,false,moist,g.x,g.qdp,g.Q,g.f,g.fq);
        Kokkos::fence();

        // The live Real state is not modified, and fvtheta/fphi adjoints are consumed
        const auto after = state.take_snapshot(np1,true);
        StateSnapshot diff = after.clone(true);
        diff.scale(-1); diff.add(before);
        CHECK (dot_state(diff,diff)==0);
        CHECK (dot_fvth_fphi(g.f,g.f)==0);
        // Q of tracers>=1, and of tracer 0 if dry, is not read by the fwd
        {
          Data e(num_elems);
          copy_tr(e.Q,g.Q,qsize);
          if (moist) {
            auto Qh = Kokkos::create_mirror(e.Q); Kokkos::deep_copy(Qh,e.Q);
            for (int ie=0; ie<num_elems; ++ie) for (int i=0; i<NP; ++i) for (int j=0; j<NP; ++j)
              for (int l=0; l<NUM_LEV; ++l) Qh(ie,0,i,j,l) = 0;
            Kokkos::deep_copy(e.Q,Qh);
          }
          CHECK (dot_tr(e.Q,e.Q,qsize)==0);
        }
        return g;
      };

      // Seeds on the outputs
      Data lam(num_elems);
      rand_unit(lam.x.v,engine);
      rand_unit(lam.x.vtheta_dp,engine);
      rand_unit(lam.x.dp3d,engine);
      rand_unit(lam.x.w_i,engine);
      rand_unit(lam.x.phinh_i,engine);
      rand_unit(lam.x.ps_v,engine);
      rand_unit(lam.qdp,engine);
      rand_unit(lam.Q,engine);
      rand_unit(lam.f.m_fvtheta,engine);
      rand_unit(lam.f.m_fphi,engine);

      // A direction in input space (relative perturbations of the base point)
      Data d(num_elems);
      rand_rel(d.x.v,u0.x.v,engine);
      rand_rel(d.x.vtheta_dp,u0.x.vtheta_dp,engine);
      rand_rel(d.x.dp3d,u0.x.dp3d,engine);
      rand_rel(d.x.w_i,u0.x.w_i,engine);
      rand_rel(d.x.phinh_i,u0.x.phinh_i,engine);
      rand_rel(d.x.ps_v,u0.x.ps_v,engine);
      rand_rel(d.qdp,u0.qdp,engine);
      rand_rel(d.Q,u0.Q,engine);
      rand_rel(d.fq,u0.fq,engine);
      rand_rel(d.f.m_ft,u0.f.m_ft,engine);
      rand_rel(d.f.m_fm,u0.f.m_fm,engine);

      for (const bool compose : {false, true}) {
        const std::string what = compose ? "tracers_forcing_adj o states_forcing_adj"
                                         : "tracers_forcing_adj";

        // ============ Dot-product test against the DpFad fwd tangent ============ //
        {
          // Values (and zero derivatives) from the base point, then derivative 0 := d
          load(u0);
          state_dp.import_values(state,np1);
          set_state_deriv(state_dp,np1,d.x);
          ut::set_val(tracers_dp.qdp,tracers.qdp);
          ut::set_val(tracers_dp.Q,tracers.Q);
          ut::set_val(tracers_dp.fq,tracers.fq);
          {
            decltype(tracers.qdp) dqdp("dqdp",num_elems);
            set_slot(dqdp,d.qdp,np1_qdp);
            ut::set_deriv0(tracers_dp.qdp,dqdp);
            decltype(tracers.Q) dQ("dQ",num_elems,qsize), dfq("dfq",num_elems,qsize);
            copy_tr(dQ,d.Q,qsize);
            copy_tr(dfq,d.fq,qsize);
            ut::set_deriv0(tracers_dp.Q,dQ);
            ut::set_deriv0(tracers_dp.fq,dfq);
          }
          ut::set_val(forcing_dp.m_ft,forcing.m_ft);
          ut::set_val(forcing_dp.m_fm,forcing.m_fm);
          ut::set_deriv0(forcing_dp.m_ft,d.f.m_ft);
          ut::set_deriv0(forcing_dp.m_fm,d.f.m_fm);

          ff_dp.tracers_forcing(dt,np1,np1_qdp,false,moist);
          if (compose) ff_dp.states_forcing(dt,np1);
          Kokkos::fence();

          Data Jd(num_elems);
          state_dp.take_deriv_snapshot(Jd.x,np1,0,true);
          {
            auto h = Kokkos::create_mirror(tracers.qdp);
            ut::get_deriv0(h,tracers_dp.qdp);
            decltype(tracers.qdp) dv("dv",num_elems);
            Kokkos::deep_copy(dv,h);
            get_slot(Jd.qdp,dv,np1_qdp);
            auto hQ = Kokkos::create_mirror(tracers.Q);
            ut::get_deriv0(hQ,tracers_dp.Q);
            decltype(tracers.Q) dQ("dQ",num_elems,qsize);
            Kokkos::deep_copy(dQ,hQ);
            copy_tr(Jd.Q,dQ,qsize);
            auto hfv = Kokkos::create_mirror(forcing.m_fvtheta);
            auto hfp = Kokkos::create_mirror(forcing.m_fphi);
            ut::get_deriv0(hfv,forcing_dp.m_fvtheta);
            ut::get_deriv0(hfp,forcing_dp.m_fphi);
            Kokkos::deep_copy(Jd.f.m_fvtheta,hfv);
            Kokkos::deep_copy(Jd.f.m_fphi,hfp);
          }

          // Sanity check: Real and DpFad fwd values agree
          {
            run_fwd(compose);
            Data y(num_elems);
            outputs(y);
            ElementsStateST<Real> vals;
            vals.init(num_elems);
            vals.import_values(state_dp,np1);
            const auto ydp = vals.take_snapshot(np1,true);
            StateSnapshot diff = ydp.clone(true);
            diff.scale(-1); diff.add(y.x);
            const double rel = std::sqrt(dot_state(diff,diff)/dot_state(y.x,y.x));
            std::cout << "   [" << what << "] Real vs DpFad fwd state, rel diff: " << rel << "\n";
            CHECK (rel < 1e-13);
          }

          const auto g = run_adj(lam,compose);
          const double lhs = dot_out(lam,Jd,compose);
          const double rhs = dot_in(g,d,compose);
          const double rel = std::abs(lhs-rhs)/std::max(std::abs(lhs),std::abs(rhs));
          std::cout << "   [" << what << "] dot-product test: <lambda,J*d> = " << lhs
                    << ", <J^T*lambda,d> = " << rhs << ", rel diff = " << rel << "\n";
          CHECK (rel < 1e-11);
        }

        // ============ Finite-difference checks ============ //
        {
          const auto g = run_adj(lam,compose);

          // FD of J along direction dd from u0, vs <dJ/du, dd>
          // The direction dd is made of relative perturbations of the base point, so eps is a
          // relative step. The clip branches have margins >= 50% (see make_tracers), so they
          // don't switch. eps balances truncation (O(eps^2), larger along the strongly
          // nonlinear EOS directions) and round-off (~1e-16*|J|/eps, which matters when dJ
          // along dd is small compared to J itself, as it can be along FQ).
          auto fd_check = [&](const Data& dd, const std::string& dir_name, const Real eps) {
            auto eval = [&](const Real alpha) {
              Data u(num_elems);
              deep_copy_data(u,u0);
              axpy(u.x.v,alpha,dd.x.v);
              axpy(u.x.vtheta_dp,alpha,dd.x.vtheta_dp);
              axpy(u.x.dp3d,alpha,dd.x.dp3d);
              axpy(u.x.w_i,alpha,dd.x.w_i);
              axpy(u.x.phinh_i,alpha,dd.x.phinh_i);
              axpy(u.x.ps_v,alpha,dd.x.ps_v);
              axpy(u.qdp,alpha,dd.qdp);
              axpy(u.Q,alpha,dd.Q);
              axpy(u.fq,alpha,dd.fq);
              axpy(u.f.m_ft,alpha,dd.f.m_ft);
              axpy(u.f.m_fm,alpha,dd.f.m_fm);
              return eval_J(u,lam,compose);
            };
            const double Jp = eval(eps), Jm = eval(-eps);
            const double fd  = (Jp-Jm)/(2*eps);
            const double adj = dot_in(g,dd,compose);
            const double err = std::abs(fd-adj);
            const double rel = err/std::max(std::abs(fd),std::abs(adj));
            // Round-off in the FD quotient: J is a sum of O(|J|) terms, so ~1e-16*|J|/eps
            // (relevant when dJ along dd is tiny compared to J itself)
            const double roundoff = 10*std::numeric_limits<double>::epsilon()
                                  * std::max(std::abs(Jp),std::abs(Jm))/eps;
            std::cout << "   [" << what << "] FD check along " << dir_name << ": FD = " << fd
                      << ", adjoint = " << adj << ", rel diff = " << rel << "\n";
            CHECK (err <= 1e-6*std::max(std::abs(fd),std::abs(adj)) + roundoff);
          };

          // dJ/dFT and dJ/dFQ (the NN outputs that enter through tracers_forcing)
          {
            Data dd(num_elems);
            Kokkos::deep_copy(dd.f.m_ft,d.f.m_ft);
            fd_check(dd,"FT",1e-4);
          }
          {
            Data dd(num_elems);
            Kokkos::deep_copy(dd.fq,d.fq);
            fd_check(dd,"FQ",1e-4);
          }
          // All inputs
          fd_check(d,"all inputs",1e-6);
        }
      }
    }
  }
}

#endif // HOMMEXX_ENABLE_FAD_TYPES
