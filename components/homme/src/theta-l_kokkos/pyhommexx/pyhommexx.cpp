#include "pyhommexx.hpp"

#include <nanobind/nanobind.h>

namespace pyhommexx {

NB_MODULE (pyhommexx,m) {

  m.doc() = "Python interface to theta-l_kokkos Hommexx target";

  // General session functions
  m.def("init_session",&init_session,
        "Initialize the session. If do_print_to_screen is True, print to screen.",
        nb::arg("do_print_to_screen") = true);
  m.def("enable_scalar_type",&enable_scalar_type);
  m.def("toggle_screen_output",&toggle_screen_output);
  m.def("get_phys_constant",&get_phys_constant);
  m.def("finalize",&finalize);

  // Input parameters utilities
  m.def("read_params",&read_params);
  m.def("get_params",&get_params);
  m.def("set_params",&set_params,
      "Overrides some of the parameters read from the namelist. Valid keys:\n"
      " - alloc_sphere_coords (bool)\n"
      " - nu_p (float): to be set after read_params and before model_init. Meant for tests that need a value\n"
      "   the init checks reject (nu_p=0 for the adjoint of prim_step, which does not support nu_p>0 yet).\n"
      " - ftype (int: -1, 0 or 2): the forcing type. With 0 or 2, forward() applies the forcing arrays\n"
      "   (fm, ft, fq) once per call (apply_cam_forcing). pyhommexx otherwise runs with -1 (no forcing),\n"
      "   whatever the test case. Can be set at any time.");

  // Model geometry utilities
  m.def("get_nelemd",&get_nelemd);
  m.def("get_num_unique_pts",&get_num_unique_pts);
  m.def("get_unique_pts",&get_unique_pts);
  m.def("get_dyn_latlon",&get_dyn_latlon);

  // State handling utils
  m.def("get_state_var",&get_state_var,
      "Retrieves a state variable from the data structure with the given scalar type, at the given time slice.\n"
      "The time slice value can be -1 (nm1) 0 (n0) or 1 (np1) for state vars, and 0 for tracers (no time slices).\n"
      "By default, we retrieve slice np1 for states",
        nb::arg("arr"),
        nb::arg("name"),
        nb::arg("dtype") = "real",
        nb::arg("tl") = 1);
  m.def("get_state_var_dp_sens",&get_state_var_dp_sens,
      "Copies the derivs of a dpfad state variable into arr, of the shape of get_state_var plus a trailing\n"
      "dimension of size DP_SFAD_SIZE ('dp_sfad_size' in get_params), at the given time slice (-1: nm1,\n"
      "0: n0, 1: np1, the default). qv is the first tracer's Q (no time slices).",
        nb::arg("arr"), nb::arg("name"), nb::arg("tl") = 1);
  m.def("set_state_var_dp_sens",&set_state_var_dp_sens,
      "Sets the derivs of a dpfad state variable from arr (shapes as in get_state_var_dp_sens; for 'ps',\n"
      "(nelem,np,np,DP_SFAD_SIZE)), at the given time slice (default: n0). Values are not modified.\n"
      "Names: u, v, vtheta_dp, dp, w, phi, qv, ps.",
        nb::arg("arr"), nb::arg("name"), nb::arg("tl") = 0);
  m.def("get_prim_step_qdp_slots",&get_prim_step_qdp_slots,
      "Returns (in,out): the qdp slots prim_step will read the tracers from, and write them to.\n"
      "Only valid BEFORE calling prim_step (afterward, the TimeLevel has been updated, and these\n"
      "are the current n0_qdp/np1_qdp).");
  m.def("get_prim_run_subcycle_qdp_slots",&get_prim_run_subcycle_qdp_slots,
      "Returns (in,out): the qdp slots the next forward(dt) (prim_run_subcycle_c) reads the tracers from, and\n"
      "writes them to. Only valid BEFORE that call. The out slot is the in slot of the following call.");
  m.def("get_qdp",&get_qdp,
      "Copies qdp, at the given slot (0 or 1), of the given scalar type into arr, of shape (nelem,qsize,np,np,nlev).",
        nb::arg("arr"), nb::arg("dtype") = "real", nb::arg("slot"));
  m.def("set_qdp",&set_qdp,
      "Sets qdp, at the given slot (0 or 1), of the given scalar type from arr, of shape (nelem,qsize,np,np,nlev).\n"
      "For 'dpfad', the derivatives are not modified (see set_qdp_dp_sens).",
        nb::arg("arr"), nb::arg("dtype") = "real", nb::arg("slot"));
  m.def("get_qdp_dp_sens",&get_qdp_dp_sens,
      "Copies the derivs of the dpfad qdp, at the given slot, into arr, of shape (nelem,qsize,np,np,nlev,DP_SFAD_SIZE).",
        nb::arg("arr"), nb::arg("slot"));
  m.def("set_qdp_dp_sens",&set_qdp_dp_sens,
      "Sets the derivs of the dpfad qdp, at the given slot, from arr, of shape (nelem,qsize,np,np,nlev,DP_SFAD_SIZE).\n"
      "The values of qdp are not modified (see set_qdp).",
        nb::arg("arr"), nb::arg("slot"));
  m.def("copy_state",&copy_state);
  m.def("init_dp3d_from_ps",&init_dp3d_from_ps);
  m.def("set_state_var",&set_state_var,
      "Sets a state variable in the data structure with the given scalar type, at the given time slice.\n"
      "The time slice value can be -1 (nm1) 0 (n0) or 1 (np1) for state vars, and 0 for tracers (no time slices).\n"
      "By default, we set slice n0 for states",
        nb::arg("arr"),
        nb::arg("name"),
        nb::arg("dtype") = "real",
        nb::arg("tl") = 0);
  m.def("set_state_var_value",&set_state_var_value,
      "Sets a state variable in the data structure with the given scalar type, at the given time slice.\n"
      "The time slice value can be -1 (nm1) 0 (n0) or 1 (np1) for state vars, and 0 for tracers (no time slices).\n"
      "By default, we set slice n0 for states",
        nb::arg("value"),
        nb::arg("name"),
        nb::arg("dtype") = "real",
        nb::arg("tl") = 0);
  m.def("perturb_state_var",&perturb_state_var,
      "Perturbs the given variable of the given scalar type by multiply it by a given perturbation field.\n"
      "For 'dpfad' scalar, initialize the 1st dx/dp fad deriv, following x = x*(1+p*delta)\n"
      "The input relative perturbation field 'delta' must have the same shape as the state we perturb\n",
        nb::arg("name"),
        nb::arg("delta"),
        nb::arg("factor"),
        nb::arg("dtype") = "real");

  // Forcing handling
  m.def("get_forcing",&get_forcing,
      "Retrieves a forcing array from ElementsForcingST<ST> (or TracersST<ST>, for fq).\n"
      "Recognized names: fm (vector), fm_x/fm_y/fm_z (scalar components), fvtheta, fphi,\n"
      "ft (temperature), fq (tracers, shape (nelem,qsize,np,np,nlev)).\n"
      "fphi is at interfaces; the rest are at midpoints.\n"
      "Note: in apply_cam_forcing (standalone build), tracers_forcing computes fvtheta and\n"
      "fphi from ft and fq, overwriting whatever was set from Python.",
        nb::arg("arr"),
        nb::arg("name"),
        nb::arg("dtype") = "real");
  m.def("set_forcing",&set_forcing,
      "Writes a forcing array into ElementsForcingST<ST> (or TracersST<ST>, for fq).\n"
      "Same names and shapes as get_forcing.\n"
      "Values persist across forward()/apply_dynamics_forcing() calls until overwritten.",
        nb::arg("arr"),
        nb::arg("name"),
        nb::arg("dtype") = "real");
  m.def("set_forcing_value",&set_forcing_value,
      "Fills a forcing array with a single constant value.",
        nb::arg("value"),
        nb::arg("name"),
        nb::arg("dtype") = "real");
  m.def("get_forcing_dp_sens",&get_forcing_dp_sens,
      "Copies the derivs of a dpfad forcing array (fm, fm_x/y/z, ft, fq) into arr, of the shape of\n"
      "get_forcing plus a trailing dimension of size DP_SFAD_SIZE.",
        nb::arg("arr"), nb::arg("name"));
  m.def("set_forcing_dp_sens",&set_forcing_dp_sens,
      "Sets the derivs of a dpfad forcing array (fm, fm_x/y/z, ft, fq) from arr (shapes as in\n"
      "get_forcing_dp_sens). Values are not modified: call set_forcing first (it resets the derivs).",
        nb::arg("arr"), nb::arg("name"));
  m.def("apply_dynamics_forcing",&apply_dynamics_forcing,
      "Apply the (non-tracer) forcing arrays to the state at tl.n0 in-place:\n"
      "  u,v,w      += dt * fm\n"
      "  vtheta_dp  += dt * fvtheta\n"
      "  phi        += dt * fphi\n"
      "then re-imposes the surface w boundary condition. Isolates the states_forcing\n"
      "portion of apply_cam_forcing (bypasses the tracer path and the RK loop).",
        nb::arg("dt"),
        nb::arg("dtype") = "real");

  // Init/run a functor or the whole model
  m.def("model_init",&model_init);
  m.def("run_functor",&run_functor,
      "Runs a named functor with the given parameters and scalar type.\n"
      "The dtype arg specifies which instantiation of the functor to use",
        nb::arg("name"), nb::arg("params"), nb::arg("dtype") = "real");
  m.def("forward",&forward,
      "Runs one prim_run_subcycle_c call (dt is the dynamics time step). For dtype='dpfad', its Eulerian\n"
      "branch on the dpfad objects (forcing with ftype 0/2, rsplit prim_steps, remap), without diagnostics.\n"
      "The time levels are shared by all scalar types.",
        nb::arg("dt"), nb::arg("dtype") = "real");
  m.def("prim_step",&prim_step,
      "Runs prim_step(dt) on the objects with the given scalar type: dt_tracer_factor dynamics steps\n"
      "followed by one tracers step. Time levels are updated as in the drivers (no dynamics levels rotation\n"
      "after the last dynamics step, the tracers slots flip).\n"
      "For dtype='dpfad' (fwd sensitivities), only ttype10_imex, transport_alg=0 and no diagnostics are supported.",
        nb::arg("dt"),
        nb::arg("dtype") = "real",
        nb::arg("compute_diagnostics") = false);

  // Dynamics advance, fwd and adjoint
  m.def("update_dynamics_levels",&update_dynamics_levels,
      "Rotates the dynamics time levels (leapfrog), as done at the end of each step.");
  m.def("enable_adjoint",&enable_adjoint,
      "Turns on fwd state taping and allocates the tape and the adjoint state.\n"
      "Must be called after the model is initialized. Requires time_step_type=10 (ttype10_imex)\n"
      "and a build with HOMMEXX_ENABLE_FAD_TYPES=ON.");
  m.def("prim_advance_exp",&prim_advance_exp,
      "Advances the dynamics by dt, from time level n0 to np1. Does NOT rotate time levels.\n"
      "If the adjoint is enabled, the fwd trajectory is taped (only the LAST call is kept).\n"
      "The scalar type can be chosen via dtype; for dtype!=real, only ttype10_imex is supported,\n"
      "and no diagnostics (the adjoint taping, if on, is skipped for the call).",
        nb::arg("dt"),
        nb::arg("compute_diagnostics") = false,
        nb::arg("dtype") = "real");
  m.def("prim_advance_adj",&prim_advance_adj,
      "Applies the adjoint of the LAST prim_advance_exp call to the adjoint state, in place.\n"
      "On entry the adjoint state holds dJ/dstate(np1); on exit, dJ/dstate(n0).",
        nb::arg("dt"));
  m.def("zero_adj_state",&zero_adj_state);
  m.def("get_adj_state_var",&get_adj_state_var,
      "Copies a field of the adjoint state into arr (same names/shapes as get_state_var).\n"
      "Valid names: u, v, uv, vtheta_dp, dp, w, phi, ps (ps is used only by prim_run_subcycle_adj)",
        nb::arg("arr"), nb::arg("name"));
  m.def("prim_step_checkpoint_take",&prim_step_checkpoint_take,
      "Captures (Real-typed) dynamics state, qdp and time levels, as the start of the prim_step to be differentiated.\n"
      "Call it right BEFORE the (Real) prim_step that prim_step_adj will differentiate.");
  m.def("prim_step_adj",&prim_step_adj,
      "Applies the adjoint of one prim_step(dt), from the last checkpoint, to the adjoint state and adjoint qdp, in place.\n"
      "On entry they hold dJ/d(state after prim_step), on exit dJ/d(state before prim_step).\n"
      "The live Real state and time levels are restored to the beginning of the prim_step.",
        nb::arg("dt"));
  m.def("zero_adj_qdp",&zero_adj_qdp);
  m.def("get_adj_qdp",&get_adj_qdp,
      "Copies the adjoint qdp into arr, of shape (nelem,qsize,np,np,nlev).",
        nb::arg("arr"));
  m.def("set_adj_qdp",&set_adj_qdp,
      "Sets the adjoint qdp from arr, of shape (nelem,qsize,np,np,nlev).",
        nb::arg("arr"));
  m.def("prim_run_subcycle_checkpoint_take",&prim_run_subcycle_checkpoint_take,
      "Captures the (Real-typed) state, ps, qdp, Q and time levels as the entry of the icall-th call of the chain.\n"
      "Call it right BEFORE the forward(dt) that prim_run_subcycle_adj(dt,icall) will differentiate.\n"
      "Checkpoints are kept in memory, one per call index, until clear_prim_run_subcycle_checkpoints().",
        nb::arg("icall"));
  m.def("prim_run_subcycle_checkpoint_restore",&prim_run_subcycle_checkpoint_restore,
      "Overwrites the live (Real-typed) state, ps, qdp, Q and time levels with the icall-th checkpoint.",
        nb::arg("icall"));
  m.def("get_num_prim_run_subcycle_checkpoints",&get_num_prim_run_subcycle_checkpoints);
  m.def("clear_prim_run_subcycle_checkpoints",&clear_prim_run_subcycle_checkpoints);
  m.def("prim_run_subcycle_adj",&prim_run_subcycle_adj,
      "Applies the adjoint of the icall-th forward(dt) (one prim_run_subcycle_c call) in place: the adjoint state\n"
      "(incl. 'ps'), adjoint qdp and adjoint Q go from dJ/d(after the call) to dJ/d(before the call), and\n"
      "dJ/dfm, dJ/dft, dJ/dfq of the call are accumulated (+=) into the dJ/dF accumulator (see get_forcing_adj).\n"
      "The forcing arrays (fm, ft, fq) must hold what the call used. The live Real state and time levels are\n"
      "left at the beginning of the call. Requires nu_p=0, ttype10, limiter_option=9, transport_alg=0, rsplit>0,\n"
      "hypervis_scaling=0, nu_top<=0, a single rank, and ftype -1, 0 or 2.",
        nb::arg("dt"), nb::arg("icall"));
  m.def("zero_adj_Q",&zero_adj_Q);
  m.def("get_adj_Q",&get_adj_Q,
      "Copies the adjoint Q (dJ/dQ) into arr, of shape (nelem,qsize,np,np,nlev).",
        nb::arg("arr"));
  m.def("set_adj_Q",&set_adj_Q,
      "Sets the adjoint Q (dJ/dQ) from arr, of shape (nelem,qsize,np,np,nlev).",
        nb::arg("arr"));
  m.def("zero_forcing_adj",&zero_forcing_adj,
      "Zeroes the dJ/dF accumulator (dJ/dfm, dJ/dft, dJ/dfq).");
  m.def("get_forcing_adj",&get_forcing_adj,
      "Copies a field of the dJ/dF accumulator into arr. Names (and shapes) as in get_forcing:\n"
      "fm, fm_x, fm_y, fm_z, ft, fq.",
        nb::arg("arr"), nb::arg("name"));
  m.def("set_adj_state_var",&set_adj_state_var,
      "Sets a field of the adjoint state from arr (same names/shapes as set_state_var).",
        nb::arg("arr"), nb::arg("name"));
}

} // namespace pyhommexx
