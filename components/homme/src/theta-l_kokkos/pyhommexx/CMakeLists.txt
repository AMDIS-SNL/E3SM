# First, create a theta-l_kokkos target library with the requested compile-time specs
set(PYHOMMEXX_NLEV 128 CACHE STRING "Number of levs used to build the py interface")
set(PYHOMMEXX_QSIZE 10 CACHE STRING "Upper limit to qsize in the tracers array")

THETAL_KOKKOS_SETUP()

include(HommeMacros)

# Remove prim_main
list(REMOVE_ITEM EXEC_SOURCES ${SRC_DIR}/prim_main.F90)

# Create the theta-l_kokkos target library
set(hommeLib theta-l-kokkos)
createExecLib(${hommeLib} theta-l_kokkos "${EXEC_SOURCES}" "${EXEC_INCLUDE_DIRS}"
  4 ${PYHOMMEXX_NLEV} FALSE ${PYHOMMEXX_QSIZE})

# Set homme lib target properties
target_compile_definitions(${hommeLib} PUBLIC
  HOMMEXX_CONFIG_IS_CMAKE
  # SCREAM
  HAVE_CONFIG_H
)
target_link_libraries (${hommeLib} PUBLIC csm_share)
if (HOMME_ENABLE_COMPOSE)
  target_link_libraries (${hommeLib} PUBLIC composec++)
endif()

if(NOT BUILD_HOMME_WITHOUT_PIOLIBRARY)
  if(HOMME_USE_SCORPIO)
    target_link_libraries(${hommeLib} PUBLIC piof pioc)
  else ()
    target_link_libraries(${hommeLib} pio)
  endif ()
endif ()

# Second, ensure we have the python modules
find_package(Python COMPONENTS Interpreter Development REQUIRED)
execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT)
find_package(nanobind REQUIRED)

nanobind_add_module(pyhommexx
  pyhommexx.cpp
  impl/pyhommexx_mod.F90
  impl/pyhommexx_adjoint.cpp
  impl/pyhommexx_forcing.cpp
  impl/pyhommexx_functors.cpp
  impl/pyhommexx_grid.cpp
  impl/pyhommexx_params.cpp
  impl/pyhommexx_session.cpp
  impl/pyhommexx_state.cpp
  impl/pyhommexx_tracers.cpp
  impl/pyhommexx_theta_model.cpp
)

target_link_libraries(pyhommexx PUBLIC ${hommeLib})
target_include_directories(pyhommexx PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

# Tests of the Python driver of chained forward calls and its adjoint (pyhommexx_chain).
# They need the adjoint (Fad types), numpy and mpi4py, and the vertical coordinate files
# for PYHOMMEXX_NLEV. Each test runs in its own folder (it writes its namelist there).
set (PYHOMMEXX_VCOORD_DIR ${HOMME_SOURCE_DIR}/test/vcoord)
if (HOMMEXX_ENABLE_FAD_TYPES AND EXISTS ${PYHOMMEXX_VCOORD_DIR}/sabm-${PYHOMMEXX_NLEV}.ascii)
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -c "import numpy, mpi4py"
    RESULT_VARIABLE PYHOMMEXX_TEST_DEPS_MISSING OUTPUT_QUIET ERROR_QUIET)
  if (PYHOMMEXX_TEST_DEPS_MISSING)
    message (STATUS "pyhommexx: numpy or mpi4py not found, the pyhommexx tests are disabled")
  else ()
    macro (pyhommexx_add_test name script)
      set (_dir ${CMAKE_CURRENT_BINARY_DIR}/tests/${name})
      file (MAKE_DIRECTORY ${_dir})
      add_test (NAME ${name}
        COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/${script}
                --pyhommexx-dir ${CMAKE_CURRENT_BINARY_DIR}
                --chain-dir ${CMAKE_CURRENT_SOURCE_DIR}/python
                --vcoord-dir ${PYHOMMEXX_VCOORD_DIR}
                --nlev ${PYHOMMEXX_NLEV}
                ${ARGN}
        WORKING_DIRECTORY ${_dir})
      set_tests_properties (${name} PROPERTIES LABELS "pyhommexx"
        ENVIRONMENT "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/tests;PYTHONDONTWRITEBYTECODE=1")
    endmacro ()

    pyhommexx_add_test (pyhommexx_adjoint_chain_dry        test_adjoint_chain.py --ftype 0)
    pyhommexx_add_test (pyhommexx_adjoint_chain_moist      test_adjoint_chain.py --ftype 0 --moist)
    pyhommexx_add_test (pyhommexx_adjoint_chain_moist_ftype2 test_adjoint_chain.py --ftype 2 --moist)
    pyhommexx_add_test (pyhommexx_adjoint_chain_noforcing  test_adjoint_chain.py --ftype -1 --moist)
    pyhommexx_add_test (pyhommexx_adjoint_chain_tangent_dry   test_adjoint_chain_tangent.py --ftype 0)
    pyhommexx_add_test (pyhommexx_adjoint_chain_tangent_moist test_adjoint_chain_tangent.py --ftype 0 --moist)
    # Skipped (return code 77) if torch is not installed
    pyhommexx_add_test (pyhommexx_adjoint_chain_torch test_adjoint_chain_torch.py --ftype 0 --moist)
    set_tests_properties (pyhommexx_adjoint_chain_torch PROPERTIES SKIP_RETURN_CODE 77)
  endif ()
else ()
  message (STATUS "pyhommexx: the pyhommexx tests need HOMMEXX_ENABLE_FAD_TYPES=ON and "
                  "test/vcoord/sabm-${PYHOMMEXX_NLEV}.ascii")
endif ()
