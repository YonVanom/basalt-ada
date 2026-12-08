# cmake/ada/integration.cmake - Ada port, integration: how the shared test suite runs in an sm_89 build
# (docs/ada-port/STATUS-tests.md). Included from CMakeLists.txt in sm_89 builds only, after every test is registered.

if(BUILD_TESTING)
  # pdl_order audits the loads a programmatic dependent issues before griddepcontrol.wait (SASS ACQBULK). sm_89 has no
  # griddepcontrol: include/basalt/kernels/pdl.hpp compiles the wait and the trigger out below sm_90 and PDL launches
  # are runtime-gated to 9.0+, so an Ada build's SASS holds no ACQBULK and there is nothing to audit.
  if(TEST pdl_order)
    message(STATUS "basalt (Ada): pdl_order disabled - sm_89 has no griddepcontrol (PDL), nothing to audit")
    set_tests_properties(pdl_order PROPERTIES DISABLED TRUE)
  endif()
endif()
