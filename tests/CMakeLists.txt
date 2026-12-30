if(NOT TARGET gtest_main)
  message(STATUS "gtest_main target not found; skipping nexusflow_gpu_tests")
  return()
endif()

set(NF_GPU_TEST_SOURCES
  GpuCoreTest.cpp
  GpuExtensionTest.cpp
  GpuFrameBatcherTest.cpp
  GpuImageOsdTest.cpp
  GpuInferModuleTest.cpp
  GpuInferReloadTest.cpp
  GpuInferCropTest.cpp
  GpuModelEngineContextTest.cpp
  GpuModuleBaseTest.cpp
  GpuObjectInfoTest.cpp
  GpuPayloadTest.cpp
  GpuPipelineBenchmarkTest.cpp
  GpuPostprocessorTest.cpp
  GpuPreprocessorTest.cpp
  GpuRouteHotplugTest.cpp
  GpuSinkModulesTest.cpp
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
