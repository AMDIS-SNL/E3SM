/********************************************************************************
 * HOMMEXX 1.0: Copyright of Sandia Corporation
 * This software is released under the BSD license
 * See the file 'COPYRIGHT' in the HOMMEXX/src/share/cxx directory
 *******************************************************************************/

#include "Types.hpp"

namespace Homme {

void apply_cam_forcing(const Real dt);

// Same as apply_cam_forcing, on the objects of scalar type ST in the Context (the
// ForcingFunctorST<ST>, and the ST-typed Elements/Tracers it was set up with). Explicitly
// instantiated for Real, and DpFadType if Fad types are enabled. apply_cam_forcing() is
// apply_cam_forcing<ScalarValue>().
template<typename ST>
void apply_cam_forcing(const Real dt);
void apply_cam_forcing_tracers(const Real dt);
void apply_cam_forcing_dynamics(const Real dt);

} // namespace Homme
