if(NOT TARGET gtest_main)
  message(STATUS "gtest_main target not found; skipping nexusflow_gpu_tests")
  return()
endif()

set(NF_GPU_TEST_SOURCES
  GpuCoreTest.cpp
  GpuFrameBatcherTest.cpp
  GpuModuleBaseTest.cpp
  GpuPayloadTest.cpp
  GpuPostprocessOpTest.cpp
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
  GpuModelInferModuleTest.cpp
  GpuModelEngineContextTest.cpp
  GpuModelInferHotSwitchTest.cpp
  GpuModelInferCascadeTest.cpp
  GpuCascadeTypesTest.cpp
  GpuRoiPreprocessTest.cpp
  GpuCascadeSinkTest.cpp
  GpuPipelineBenchmarkTest.cpp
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

target_include_directories(nexusflow_gpu_tests
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../tools/benchmarks
)

include(GoogleTest)
gtest_discover_tests(nexusflow_gpu_tests DISCOVERY_MODE PRE_TEST)
