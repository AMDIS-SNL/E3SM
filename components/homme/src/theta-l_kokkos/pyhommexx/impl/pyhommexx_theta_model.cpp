#include "pyhommexx.hpp"
#include "pyhommexx_utils.hpp"

#include "Context.hpp"
#include "TimeLevel.hpp"
#include "Types.hpp"
#include "SimulationParams.hpp"
#include "prim_driver.hpp"
#include "prim_step.hpp"

#include <type_traits>

#include <nanobind/ndarray.h>

extern "C" {
namespace Homme {
void prim_run_subcycle_c (const Real& dt, int& nstep, int& nm1, int& n0, int& np1,
                          const int& next_output_step, const int& nsplit_iteration);
}
void model_init_f90 ();
}

namespace pyhommexx {

using namespace Homme;

void model_init ()
{
  model_init_f90();
}

void forward(const double dt, const nb::str& dtype)
{
  dispatch_dtype(dtype,"forward",[&](auto tag) {
    using ST = typename decltype(tag)::type;
    if constexpr (std::is_same_v<ST,ScalarValue>) {
      int nm1, n0, np1, nstep;
      prim_run_subcycle_c(dt,nstep,nm1,n0,np1,-1,1);
    } else {
      // What prim_run_subcycle_c does, on the ST-typed objects, minus the diagnostics: the
      // Eulerian branch, then the final update of the dynamics time levels. The TimeLevel is
      // shared by all scalar types, so this advances it for all of them.
      auto& c = Context::singleton();
      auto& params = c.get<SimulationParams>();
      EKAT_REQUIRE_MSG (not (params.transport_alg>0 and params.dt_remap_factor<params.dt_tracer_factor),
          "[pyhommexx::forward] Error! For dtype!=real, only the Eulerian branch of prim_run_subcycle_c\n"
          "  is supported (not transport_alg>0 with dt_remap_factor<dt_tracer_factor).\n");
      params.nsplit_iteration = 1;
      Homme::prim_run_subcycle_eulerian<ST>(dt,false);
      c.get<TimeLevel>().update_dynamics_levels(UpdateType::LEAPFROG);
    }
  });
}

void prim_step (const double dt, const nb::str& dtype, const bool compute_diagnostics)
{
  dispatch_dtype(dtype,"prim_step",[&](auto tag) {
    using ST = typename decltype(tag)::type;
    Homme::prim_step<ST>(dt,compute_diagnostics);
  });
}

} // namespace pyhommexx
