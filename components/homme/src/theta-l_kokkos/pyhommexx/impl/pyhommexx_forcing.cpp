#include "pyhommexx.hpp"
#include "pyhommexx_utils.hpp"

#include "Context.hpp"
#include "ElementsForcing.hpp"
#include "ForcingFunctor.hpp"
#include "Hommexx_Session.hpp"
#include "TimeLevel.hpp"
#include "Tracers.hpp"
#include "Types.hpp"

#include <ekat_assert.hpp>

#include <nanobind/ndarray.h>

#include <map>
#include <string>
#include <vector>

namespace pyhommexx {

using namespace Homme;

namespace {

constexpr int flag_fm     = 0;   // full [3] vector momentum forcing
constexpr int flag_fm_x   = 1;
constexpr int flag_fm_y   = 2;
constexpr int flag_fm_z   = 3;
constexpr int flag_fvtheta = 4;
constexpr int flag_fphi    = 5;
constexpr int flag_ft      = 6;   // temperature forcing (input of tracers_forcing)
constexpr int flag_fq      = 7;   // tracers forcing (lives in Tracers, not ElementsForcing)

int name_to_flag (const std::string& n) {
  static const std::map<std::string,int> m = {
    {"fm",      flag_fm},
    {"fm_x",    flag_fm_x},
    {"fm_y",    flag_fm_y},
    {"fm_z",    flag_fm_z},
    {"fvtheta", flag_fvtheta},
    {"fphi",    flag_fphi},
    {"ft",      flag_ft},
    {"fq",      flag_fq},
  };
  auto it = m.find(n);
  EKAT_REQUIRE_MSG(it != m.end(),
      "[pyhommexx] Unrecognized/unsupported forcing var '" + n + "'.\n"
      " - valid names: fm, fm_x, fm_y, fm_z, fvtheta, fphi, ft, fq\n");
  return it->second;
}

template<typename T>
void check_forcing_shape (const nb::ndarray<T>& arr,
                          const int nelem, const int which, const int qsize = 0)
{
  std::vector<int> vec_mid_shape = {nelem, 3, NP, NP, NUM_PHYSICAL_LEV};
  std::vector<int> trc_mid_shape = {nelem, qsize, NP, NP, NUM_PHYSICAL_LEV};
  std::vector<int> scl_mid_shape = {nelem,    NP, NP, NUM_PHYSICAL_LEV};
  std::vector<int> scl_int_shape = {nelem,    NP, NP, NUM_INTERFACE_LEV};

  switch (which) {
    case flag_fm:
      check_shape(arr, vec_mid_shape); break;
    case flag_fm_x:
    case flag_fm_y:
    case flag_fm_z:
    case flag_fvtheta:
    case flag_ft:
      check_shape(arr, scl_mid_shape); break;
    case flag_fphi:
      check_shape(arr, scl_int_shape); break;
    case flag_fq:
      check_shape(arr, trc_mid_shape); break;
    default:
      EKAT_ERROR_MSG("[pyhommexx] check_forcing_shape: bad which.\n");
  }
}

// fq lives in Tracers (one entry per tracer), so it is handled separately from the
// ElementsForcing fields. Layout of the numpy array: (nelem, qsize, NP, NP, nlev).
template<typename ST>
void get_fq_impl (nb::ndarray<double>& arr)
{
  const auto& tracers = Context::singleton().get<TracersST<ST>>();
  const int nelem = tracers.num_elems();
  const int qsize = tracers.num_tracers();
  check_forcing_shape(arr, nelem, flag_fq, qsize);
  assert ((int)arr.dtype().bits == 64);

  ExecViewUnmanaged<double*****> trc_mid (vp2dp(arr.data()), nelem, qsize, NP, NP, NUM_PHYSICAL_LEV);
  auto fq = tracers.fq;
  using policy_t = Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<5>>;
  policy_t p ({0,0,0,0,0}, {nelem, qsize, NP, NP, NUM_PHYSICAL_LEV});
  Kokkos::parallel_for(p, KOKKOS_LAMBDA (int ie, int iq, int ip, int jp, int k) {
    trc_mid(ie,iq,ip,jp,k) = ADValue(fq(ie,iq,ip,jp,k/VECTOR_SIZE)[k%VECTOR_SIZE]);
  });
}

template<typename ST>
void set_fq_impl (const nb::ndarray<double>& arr)
{
  const auto& tracers = Context::singleton().get<TracersST<ST>>();
  const int nelem = tracers.num_elems();
  const int qsize = tracers.num_tracers();
  check_forcing_shape(arr, nelem, flag_fq, qsize);
  assert ((int)arr.dtype().bits == 64);

  ExecViewUnmanaged<const double*****> trc_mid (vp2cdp(arr.data()), nelem, qsize, NP, NP, NUM_PHYSICAL_LEV);
  auto fq = tracers.fq;
  using policy_t = Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<5>>;
  policy_t p ({0,0,0,0,0}, {nelem, qsize, NP, NP, NUM_PHYSICAL_LEV});
  Kokkos::parallel_for(p, KOKKOS_LAMBDA (int ie, int iq, int ip, int jp, int k) {
    fq(ie,iq,ip,jp,k/VECTOR_SIZE)[k%VECTOR_SIZE] = trc_mid(ie,iq,ip,jp,k);
  });
}

} // anonymous namespace

template<typename ST>
void get_forcing_impl (nb::ndarray<double>& arr, const nb::str& name)
{
  const auto& c = Context::singleton();
  const auto& forcing = c.get<ElementsForcingST<ST>>();
  const int nelem = forcing.num_elems();

  const std::string n(name.c_str());
  const int which = name_to_flag(n);
  if (which == flag_fq) {
    get_fq_impl<ST>(arr);
    return;
  }
  check_forcing_shape(arr, nelem, which);
  assert ((int)arr.dtype().bits == 64);

  ExecViewUnmanaged<double*****> vec_mid (vp2dp(arr.data()), nelem, 3, NP, NP, NUM_PHYSICAL_LEV);
  ExecViewUnmanaged<double****>  scl_mid (vp2dp(arr.data()), nelem,    NP, NP, NUM_PHYSICAL_LEV);
  ExecViewUnmanaged<double****>  scl_int (vp2dp(arr.data()), nelem,    NP, NP, NUM_INTERFACE_LEV);

  auto fm      = forcing.m_fm;
  auto fvtheta = forcing.m_fvtheta;
  auto fphi    = forcing.m_fphi;
  auto ft      = forcing.m_ft;

  const int nlev = (which == flag_fphi) ? NUM_INTERFACE_LEV : NUM_PHYSICAL_LEV;
  using policy_t = Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<4>>;
  policy_t p ({0,0,0,0}, {nelem, NP, NP, nlev});
  auto copy = KOKKOS_LAMBDA (int ie, int ip, int jp, int k) {
    const int lev = k / VECTOR_SIZE;
    const int vec = k % VECTOR_SIZE;
    switch (which) {
      case flag_fm:
        vec_mid(ie,0,ip,jp,k) = ADValue(fm(ie,0,ip,jp,lev)[vec]);
        vec_mid(ie,1,ip,jp,k) = ADValue(fm(ie,1,ip,jp,lev)[vec]);
        vec_mid(ie,2,ip,jp,k) = ADValue(fm(ie,2,ip,jp,lev)[vec]); break;
      case flag_fm_x:
        scl_mid(ie,ip,jp,k) = ADValue(fm(ie,0,ip,jp,lev)[vec]); break;
      case flag_fm_y:
        scl_mid(ie,ip,jp,k) = ADValue(fm(ie,1,ip,jp,lev)[vec]); break;
      case flag_fm_z:
        scl_mid(ie,ip,jp,k) = ADValue(fm(ie,2,ip,jp,lev)[vec]); break;
      case flag_fvtheta:
        scl_mid(ie,ip,jp,k) = ADValue(fvtheta(ie,ip,jp,lev)[vec]); break;
      case flag_ft:
        scl_mid(ie,ip,jp,k) = ADValue(ft(ie,ip,jp,lev)[vec]); break;
      case flag_fphi:
        scl_int(ie,ip,jp,k) = ADValue(fphi(ie,ip,jp,lev)[vec]); break;
      default:
        Kokkos::abort("Unsupported value for 'which' in get_forcing.\n");
    }
  };
  Kokkos::parallel_for(p, copy);
}

template<typename ST>
void set_forcing_impl (const nb::ndarray<double>& arr, const nb::str& name)
{
  const auto& c = Context::singleton();
  const auto& forcing = c.get<ElementsForcingST<ST>>();
  const int nelem = forcing.num_elems();

  const std::string n(name.c_str());
  const int which = name_to_flag(n);
  if (which == flag_fq) {
    set_fq_impl<ST>(arr);
    return;
  }
  check_forcing_shape(arr, nelem, which);
  assert ((int)arr.dtype().bits == 64);

  ExecViewUnmanaged<const double*****> vec_mid (vp2cdp(arr.data()), nelem, 3, NP, NP, NUM_PHYSICAL_LEV);
  ExecViewUnmanaged<const double****>  scl_mid (vp2cdp(arr.data()), nelem,    NP, NP, NUM_PHYSICAL_LEV);
  ExecViewUnmanaged<const double****>  scl_int (vp2cdp(arr.data()), nelem,    NP, NP, NUM_INTERFACE_LEV);

  auto fm      = forcing.m_fm;
  auto fvtheta = forcing.m_fvtheta;
  auto fphi    = forcing.m_fphi;
  auto ft      = forcing.m_ft;

  const int nlev = (which == flag_fphi) ? NUM_INTERFACE_LEV : NUM_PHYSICAL_LEV;
  using policy_t = Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<4>>;
  policy_t p ({0,0,0,0}, {nelem, NP, NP, nlev});
  auto copy = KOKKOS_LAMBDA (int ie, int ip, int jp, int k) {
    const int lev = k / VECTOR_SIZE;
    const int vec = k % VECTOR_SIZE;
    switch (which) {
      case flag_fm:
        fm(ie,0,ip,jp,lev)[vec] = vec_mid(ie,0,ip,jp,k);
        fm(ie,1,ip,jp,lev)[vec] = vec_mid(ie,1,ip,jp,k);
        fm(ie,2,ip,jp,lev)[vec] = vec_mid(ie,2,ip,jp,k); break;
      case flag_fm_x:
        fm(ie,0,ip,jp,lev)[vec] = scl_mid(ie,ip,jp,k); break;
      case flag_fm_y:
        fm(ie,1,ip,jp,lev)[vec] = scl_mid(ie,ip,jp,k); break;
      case flag_fm_z:
        fm(ie,2,ip,jp,lev)[vec] = scl_mid(ie,ip,jp,k); break;
      case flag_fvtheta:
        fvtheta(ie,ip,jp,lev)[vec] = scl_mid(ie,ip,jp,k); break;
      case flag_ft:
        ft(ie,ip,jp,lev)[vec] = scl_mid(ie,ip,jp,k); break;
      case flag_fphi:
        fphi(ie,ip,jp,lev)[vec] = scl_int(ie,ip,jp,k); break;
      default:
        Kokkos::abort("Unsupported value for 'which' in set_forcing.\n");
    }
  };
  Kokkos::parallel_for(p, copy);
}

template<typename ST>
void set_forcing_value_impl (const double value, const nb::str& name)
{
  const auto& c = Context::singleton();
  const auto& forcing = c.get<ElementsForcingST<ST>>();

  const std::string n(name.c_str());
  const int which = name_to_flag(n);

  auto fm      = forcing.m_fm;
  auto fvtheta = forcing.m_fvtheta;
  auto fphi    = forcing.m_fphi;
  auto ft      = forcing.m_ft;

  const auto A = Kokkos::ALL();
  ST v (value);
  switch (which) {
    case flag_fm:
      Kokkos::deep_copy(fm, v); break;
    case flag_fm_x:
      Kokkos::deep_copy(Kokkos::subview(fm, A, 0, A, A, A), v); break;
    case flag_fm_y:
      Kokkos::deep_copy(Kokkos::subview(fm, A, 1, A, A, A), v); break;
    case flag_fm_z:
      Kokkos::deep_copy(Kokkos::subview(fm, A, 2, A, A, A), v); break;
    case flag_fvtheta:
      Kokkos::deep_copy(fvtheta, v); break;
    case flag_fphi:
      Kokkos::deep_copy(fphi, v); break;
    case flag_ft:
      Kokkos::deep_copy(ft, v); break;
    case flag_fq:
      Kokkos::deep_copy(c.get<TracersST<ST>>().fq, v); break;
    default:
      EKAT_ERROR_MSG("Unsupported value for 'which' in set_forcing_value.\n");
  }
}

template<typename ST>
void apply_dynamics_forcing_impl (const double dt)
{
  auto& c = Context::singleton();
  auto& ff = c.get<ForcingFunctorST<ST>>();
  const auto& tl = c.get<TimeLevel>();
  ff.states_forcing(dt, tl.n0);
}

// Derivatives of the dpfad forcing (fm, fm_x/y/z, ft, fq), with a trailing dimension of
// size DP_SFAD_SIZE. Values are not modified (set them first with set_forcing: it resets them).
template<bool ToPy>
void forcing_dp_sens (const nb::ndarray<double>& arr, const nb::str& name)
{
#ifdef HOMMEXX_ENABLE_FAD_TYPES
  using ST = DpFadType;
  constexpr int N = HOMMEXX_DP_SFAD_SIZE;
  const auto& c = Context::singleton();
  const auto& forcing = c.get<ElementsForcingST<ST>>();
  const auto& tracers = c.get<TracersST<ST>>();
  const int nelem = forcing.num_elems();
  const int qsize = tracers.num_tracers();

  const std::string n(name.c_str());
  const int which = name_to_flag(n);
  EKAT_REQUIRE_MSG (which==flag_fm or which==flag_fm_x or which==flag_fm_y or which==flag_fm_z or
                    which==flag_ft or which==flag_fq,
      "[pyhommexx::(get|set)_forcing_dp_sens] Error! Supported names: fm, fm_x, fm_y, fm_z, ft, fq.\n");
  std::vector<int> shape = {nelem,NP,NP,NUM_PHYSICAL_LEV,N};
  if (which==flag_fm) shape.insert(shape.begin()+1,3);
  if (which==flag_fq) shape.insert(shape.begin()+1,qsize);
  EKAT_REQUIRE_MSG (arr.ndim()==shape.size(),
      "[pyhommexx::(get|set)_forcing_dp_sens] Error! Wrong rank (shapes of get_forcing, plus DP_SFAD_SIZE).\n");
  for (size_t i=0; i<shape.size(); ++i) {
    EKAT_REQUIRE_MSG (static_cast<int>(arr.shape(i))==shape[i],
        "[pyhommexx::(get|set)_forcing_dp_sens] Error! Wrong shape (shapes of get_forcing, plus DP_SFAD_SIZE).\n");
  }
  EKAT_REQUIRE_MSG ((int)arr.dtype().bits==64,
      "[pyhommexx::(get|set)_forcing_dp_sens] Error! The array must have dtype float64.\n");

  // A 3-index "leading" dimension covers fm (3 components), fq (qsize tracers), and the scalars (1)
  const int nlead = which==flag_fm ? 3 : (which==flag_fq ? qsize : 1);
  const int comp0 = which==flag_fm_y ? 1 : (which==flag_fm_z ? 2 : 0);
  auto fm = forcing.m_fm;
  auto ft = forcing.m_ft;
  auto fq = tracers.fq;
  ExecViewUnmanaged<double******> a (vp2dp(arr.data()),nelem,nlead,NP,NP,NUM_PHYSICAL_LEV,N);
  using policy_t = Kokkos::MDRangePolicy<ExecSpace,Kokkos::Rank<5>>;
  policy_t p ({0,0,0,0,0},{nelem,nlead,NP,NP,NUM_PHYSICAL_LEV});
  Kokkos::parallel_for(p,KOKKOS_LAMBDA (int ie, int il, int ip, int jp, int k) {
    const int lev = k / VECTOR_SIZE;
    const int vec = k % VECTOR_SIZE;
    for (int d=0; d<N; ++d) {
      ST* x;
      if (which==flag_ft) {
        x = &ft(ie,ip,jp,lev)[vec];
      } else if (which==flag_fq) {
        x = &fq(ie,il,ip,jp,lev)[vec];
      } else {
        x = &fm(ie,comp0+il,ip,jp,lev)[vec];
      }
      if constexpr (ToPy) {
        a(ie,il,ip,jp,k,d) = x->fastAccessDx(d);
      } else {
        x->fastAccessDx(d) = a(ie,il,ip,jp,k,d);
      }
    }
  });
  Kokkos::fence();
#else
  (void)arr; (void)name;
  EKAT_ERROR_MSG("[pyhommexx::(get|set)_forcing_dp_sens] Requires HOMMEXX_ENABLE_FAD_TYPES=ON.\n");
#endif
}

void get_forcing_dp_sens (nb::ndarray<double>& arr, const nb::str& name)
{
  forcing_dp_sens<true>(arr,name);
}

void set_forcing_dp_sens (const nb::ndarray<double>& arr, const nb::str& name)
{
  forcing_dp_sens<false>(arr,name);
}

void get_forcing (nb::ndarray<double>& arr, const nb::str& name, const nb::str& dtype)
{
  const std::string dtype_str(dtype.c_str());
  if (dtype_str == "real") {
    get_forcing_impl<Real>(arr, name);
  } else if (dtype_str == "dpfad") {
#ifdef HOMMEXX_ENABLE_FAD_TYPES
    get_forcing_impl<DpFadType>(arr, name);
#else
    EKAT_ERROR_MSG("[pyhommexx] dpfad data type requires homme to be built with HOMMEXX_ENABLE_FAD_TYPES=ON.\n");
#endif
  } else {
    EKAT_ERROR_MSG("[get_forcing] Error! Unrecognized/unsupported dtype name.\n"
        " - input dtype: " + dtype_str + "\n"
        " - valid dtype(s): real, dpfad\n");
  }
}

void set_forcing (const nb::ndarray<double>& arr, const nb::str& name, const nb::str& dtype)
{
  const std::string dtype_str(dtype.c_str());
  if (dtype_str == "real") {
    set_forcing_impl<Real>(arr, name);
  } else if (dtype_str == "dpfad") {
#ifdef HOMMEXX_ENABLE_FAD_TYPES
    set_forcing_impl<DpFadType>(arr, name);
#else
    EKAT_ERROR_MSG("[pyhommexx] dpfad data type requires homme to be built with HOMMEXX_ENABLE_FAD_TYPES=ON.\n");
#endif
  } else {
    EKAT_ERROR_MSG("[set_forcing] Error! Unrecognized/unsupported dtype name.\n"
        " - input dtype: " + dtype_str + "\n"
        " - valid dtype(s): real, dpfad\n");
  }
}

void set_forcing_value (const double value, const nb::str& name, const nb::str& dtype)
{
  const std::string dtype_str(dtype.c_str());
  if (dtype_str == "real") {
    set_forcing_value_impl<Real>(value, name);
  } else if (dtype_str == "dpfad") {
#ifdef HOMMEXX_ENABLE_FAD_TYPES
    set_forcing_value_impl<DpFadType>(value, name);
#else
    EKAT_ERROR_MSG("[pyhommexx] dpfad data type requires homme to be built with HOMMEXX_ENABLE_FAD_TYPES=ON.\n");
#endif
  } else {
    EKAT_ERROR_MSG("[set_forcing_value] Error! Unrecognized/unsupported dtype name.\n"
        " - input dtype: " + dtype_str + "\n"
        " - valid dtype(s): real, dpfad\n");
  }
}

void apply_dynamics_forcing (const double dt, const nb::str& dtype)
{
  const std::string dtype_str(dtype.c_str());
  if (dtype_str == "real") {
    apply_dynamics_forcing_impl<Real>(dt);
  } else if (dtype_str == "dpfad") {
#ifdef HOMMEXX_ENABLE_FAD_TYPES
    apply_dynamics_forcing_impl<DpFadType>(dt);
#else
    EKAT_ERROR_MSG("[pyhommexx] dpfad data type requires homme to be built with HOMMEXX_ENABLE_FAD_TYPES=ON.\n");
#endif
  } else {
    EKAT_ERROR_MSG("[apply_dynamics_forcing] Error! Unrecognized/unsupported dtype name.\n"
        " - input dtype: " + dtype_str + "\n"
        " - valid dtype(s): real, dpfad\n");
  }
}

} // namespace pyhommexx
