if(NOT TARGET gtest_main)
  message(STATUS "gtest_main target not found; skipping nexusflow_gpu_tests")
  return()
endif()

set(NF_GPU_TEST_SOURCES
  GpuCoreTest.cpp
  GpuModuleBaseTest.cpp
  GpuPayloadTest.cpp
  GpuPhase2Test.cpp
  GpuPhase3Test.cpp
  GpuPosePostprocessTest.cpp
  GpuRouteHotplugTest.cpp
  GpuScaffoldTest.cpp
  GpuVisionModulesTest.cpp
  GpuVisionPipelineTest.cpp
  GpuWave1ContractTest.cpp
  GpuWave2IntegrationTest.cpp
  GpuWave3M1ModulesTest.cpp
)
if(NF_GPU_ENABLE_TENSORRT)
  list(APPEND NF_GPU_TEST_SOURCES GpuTensorRtTest.cpp)
endif()

add_executable(nexusflow_gpu_tests
  ${NF_GPU_TEST_SOURCES}
)

target_link_libraries(nexusflow_gpu_tests
  PRIVATE
    Nexusflow::gpu
    gtest_main
)

include(GoogleTest)
gtest_discover_tests(nexusflow_gpu_tests DISCOVERY_MODE PRE_TEST)
