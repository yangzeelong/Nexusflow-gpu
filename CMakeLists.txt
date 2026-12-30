cmake_minimum_required(VERSION 3.15 FATAL_ERROR)

# Dual-mode CMakeLists.txt:
#   1. Standalone repo mode (default):
#        cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
#      Uses ./NexusFlow (via add_subdirectory) or find_package(Nexusflow CONFIG).
#   2. NexusFlow extension mode (mounted at NexusFlow/extensions/gpu):
#        cmake -S . -B build -DNEXUSFLOW_EXTENSIONS=gpu
#      Reuses the already-defined Nexusflow::nexusflow target.

set(NF_GPU_VERSION 0.4.0)

if(TARGET nexusflow)
  set(_NF_GPU_AS_EXTENSION TRUE)
else()
  set(_NF_GPU_AS_EXTENSION FALSE)
  project(NexusflowGpu VERSION ${NF_GPU_VERSION} LANGUAGES CXX)

  if(CMAKE_VERSION VERSION_GREATER_EQUAL "4.0" AND NOT DEFINED CMAKE_POLICY_VERSION_MINIMUM)
    set(CMAKE_POLICY_VERSION_MINIMUM 3.5 CACHE STRING "Compatibility minimum for vendored projects")
  endif()

  if(NOT DEFINED CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type")
  endif()

  set(CMAKE_CXX_STANDARD 14)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)
endif()

option(NF_GPU_BUILD_APP "Build Nexusflow-gpu CLI runtime executable" ON)
option(NF_GPU_BUILD_TESTS "Build Nexusflow-gpu unit tests" ON)
option(NF_GPU_BUILD_EXAMPLES "Build Nexusflow-gpu examples" ON)
option(NF_GPU_BUILD_TOOLS "Build Nexusflow-gpu tools" ON)
option(NF_GPU_ENABLE_CUDA "Enable CUDA runtime/driver support" OFF)
option(NF_GPU_ENABLE_TENSORRT "Enable TensorRT inference backend" OFF)

# --- Locate NexusFlow core ---
if(NOT _NF_GPU_AS_EXTENSION)
  set(NEXUSFLOW_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/NexusFlow"
      CACHE PATH "Path to NexusFlow source tree (used if Nexusflow package is not pre-installed)")

  if(EXISTS "${NEXUSFLOW_SOURCE_DIR}/CMakeLists.txt")
    # Keep core tests/benchmarks/examples off by default in standalone GPU builds;
    # users can still override -DWITH_TESTING=ON etc. explicitly.
    if(NOT DEFINED WITH_TESTING)
      set(WITH_TESTING OFF)
    endif()
    if(NOT DEFINED WITH_BENCHMARK)
      set(WITH_BENCHMARK OFF)
    endif()
    if(NOT DEFINED WITH_EXAMPLES)
      set(WITH_EXAMPLES OFF)
    endif()

    add_subdirectory("${NEXUSFLOW_SOURCE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/NexusFlow")
    set(NEXUSFLOW_ROOT_DIR "${NEXUSFLOW_SOURCE_DIR}")
  else()
    find_package(Nexusflow CONFIG REQUIRED)
  endif()
endif()

# --- Optional CUDA & TensorRT ---
if(NF_GPU_ENABLE_TENSORRT AND NOT NF_GPU_ENABLE_CUDA)
  message(FATAL_ERROR "NF_GPU_ENABLE_TENSORRT requires NF_GPU_ENABLE_CUDA=ON")
endif()

if(NF_GPU_ENABLE_CUDA)
  find_package(CUDAToolkit REQUIRED)
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 14)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  set(CMAKE_CUDA_EXTENSIONS OFF)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.24")
      set(CMAKE_CUDA_ARCHITECTURES native CACHE STRING "CUDA architectures to compile for")
    else()
      set(CMAKE_CUDA_ARCHITECTURES 75 CACHE STRING "CUDA architectures to compile for")
    endif()
  endif()
endif()

if(NF_GPU_ENABLE_TENSORRT)
  set(_NF_DEFAULT_TRT_ROOT "$ENV{TENSORRT_ROOT}")
  if(NOT _NF_DEFAULT_TRT_ROOT)
    file(GLOB _NF_LOCAL_TRT_DIRS LIST_DIRECTORIES true "${CMAKE_CURRENT_SOURCE_DIR}/third_party/TensorRT-*")
    foreach(_dir IN LISTS _NF_LOCAL_TRT_DIRS)
      if(IS_DIRECTORY "${_dir}" AND EXISTS "${_dir}/include/NvInfer.h")
        set(_NF_DEFAULT_TRT_ROOT "${_dir}")
        break()
      endif()
    endforeach()
  endif()
  set(TENSORRT_ROOT "${_NF_DEFAULT_TRT_ROOT}" CACHE PATH "Root directory of NVIDIA TensorRT SDK")
  find_path(TENSORRT_INCLUDE_DIR
    NAMES NvInfer.h
    HINTS "${TENSORRT_ROOT}/include" /usr/include/x86_64-linux-gnu
  )
  find_library(TENSORRT_LIBRARY
    NAMES nvinfer_11 nvinfer_10 nvinfer
    HINTS "${TENSORRT_ROOT}/lib" "${TENSORRT_ROOT}/lib64" /usr/lib/x86_64-linux-gnu
  )
  if(NOT TENSORRT_INCLUDE_DIR OR NOT TENSORRT_LIBRARY)
    message(FATAL_ERROR
      "TensorRT SDK not found. Set -DTENSORRT_ROOT=<path-to-TensorRT> containing include/NvInfer.h and lib/nvinfer*.lib (or lib/libnvinfer*.so)")
  endif()
  message(STATUS "Found TensorRT: ${TENSORRT_LIBRARY} (headers: ${TENSORRT_INCLUDE_DIR})")
endif()

# --- Library: nexusflow_gpu (Nexusflow::gpu) ---
set(NF_GPU_SOURCES
  src/GpuExtension.cpp
  src/geometry/BoxOps.cpp
  src/core/GpuBuffer.cpp
  src/core/GpuDevice.cpp
  src/core/GpuEvent.cpp
  src/core/GpuImageOps.cpp
  src/core/GpuMemoryPool.cpp
  src/core/GpuOsd.cpp
  src/core/GpuStream.cpp
  src/core/StreamSignal.cpp
  src/inference/InferContext.cpp
  src/inference/ModelBackendFactory.cpp
  src/inference/ModelEngine.cpp
  src/inference/backends/MockModelBackend.cpp
  src/inference/backends/TensorRtModelBackend.cpp
  src/ops/ClassificationPostprocessor.cpp
  src/ops/IPostprocessor.cpp
  src/ops/IPreprocessor.cpp
  src/ops/PostprocessorFactory.cpp
  src/ops/PreprocessorFactory.cpp
  src/ops/ResizeNormPreprocessor.cpp
  src/ops/Xyxy6DetPostprocessor.cpp
  src/ops/YoloV8DetPostprocessor.cpp
  src/ops/YoloV8PosePostprocessor.cpp
  src/processing/ByteTracker.cpp
  src/processing/FrameBatcher.cpp
  src/app/AppCli.cpp
  src/app/AppRunner.cpp
  src/pipeline/framework/ConfigReader.cpp
  src/pipeline/framework/GpuModuleBase.cpp
  src/pipeline/framework/GpuModuleSchema.cpp
  src/pipeline/infer/BatchExecutor.cpp
  src/pipeline/infer/GpuInferModule.cpp
  src/pipeline/infer/InferModuleConfig.cpp
  src/pipeline/infer/InferRunner.cpp
  src/pipeline/infer/ModelRuntime.cpp
  src/pipeline/infer/ReloadCoordinator.cpp
  src/pipeline/infer/CropBatchAggregator.cpp
  src/pipeline/sink/GpuStructuredOutputModule.cpp
  src/pipeline/sink/GpuTilingOsdModule.cpp
  src/pipeline/source/MultiStreamSourceConfig.cpp
  src/pipeline/source/MultiStreamSourceModule.cpp
  src/pipeline/tracker/ByteTrackModule.cpp
  src/payload/GpuPayload.cpp
)
if(NF_GPU_ENABLE_CUDA)
  list(APPEND NF_GPU_SOURCES src/cuda/GpuKernels.cu)
endif()

add_library(nexusflow_gpu STATIC ${NF_GPU_SOURCES})
add_library(Nexusflow::gpu ALIAS nexusflow_gpu)

target_compile_definitions(nexusflow_gpu PUBLIC NF_GPU_VERSION="${NF_GPU_VERSION}")
target_compile_features(nexusflow_gpu PUBLIC cxx_std_14)
target_include_directories(nexusflow_gpu
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
)
if(TARGET Nexusflow::nexusflow)
  set(_NF_CORE_TARGET Nexusflow::nexusflow)
else()
  set(_NF_CORE_TARGET nexusflow)
endif()

target_link_libraries(nexusflow_gpu
  PUBLIC
    ${_NF_CORE_TARGET}
  PRIVATE
    Nexusflow::bb_core
)
if(WIN32)
  target_link_libraries(nexusflow_gpu PRIVATE ws2_32)
endif()

if(NF_GPU_ENABLE_CUDA)
  target_compile_definitions(nexusflow_gpu PUBLIC NF_GPU_HAS_CUDA=1)
  target_link_libraries(nexusflow_gpu PUBLIC CUDA::cudart)
else()
  target_compile_definitions(nexusflow_gpu PUBLIC NF_GPU_HAS_CUDA=0)
endif()

if(NF_GPU_ENABLE_TENSORRT)
  target_compile_definitions(nexusflow_gpu PUBLIC NF_GPU_HAS_TENSORRT=1)
  target_include_directories(nexusflow_gpu PRIVATE "${TENSORRT_INCLUDE_DIR}")
  target_link_libraries(nexusflow_gpu PUBLIC "${TENSORRT_LIBRARY}")
else()
  target_compile_definitions(nexusflow_gpu PUBLIC NF_GPU_HAS_TENSORRT=0)
endif()

# Optional NexStream reader backend for MultiStreamSourceModule
if(NF_GPU_ENABLE_CUDA)
  if(DEFINED ENV{NEXSTREAM_ROOT})
    list(APPEND CMAKE_PREFIX_PATH "$ENV{NEXSTREAM_ROOT}")
  elseif(WIN32)
    file(GLOB _nf_root_nexstream_dirs LIST_DIRECTORIES true "C:/Tools/NexStream-*")
    list(SORT _nf_root_nexstream_dirs ORDER DESCENDING)
    foreach(_dir IN LISTS _nf_root_nexstream_dirs)
      if(EXISTS "${_dir}/lib/cmake/Nexstream/NexstreamConfig.cmake")
        list(APPEND CMAKE_PREFIX_PATH "${_dir}")
        break()
      endif()
    endforeach()
  endif()
  # NexStream v0.5.0 (git commit d2f3f52) declares CMake package VERSION 0.4.1
  # and introduces VideoFrame::FrameIndex() + EnqueueWaitOnStream() required by
  # NexStreamLiveReader; reject older 0.4.0 packages.
  find_package(Nexstream 0.4.1 CONFIG QUIET)
endif()

if(Nexstream_FOUND AND TARGET Nexstream::nexstream)
  target_compile_definitions(nexusflow_gpu PUBLIC NF_GPU_HAS_NEXSTREAM=1)
  target_link_libraries(nexusflow_gpu PRIVATE Nexstream::nexstream)
  message(STATUS "MultiStreamSourceModule NexStream backend enabled (Nexstream ${Nexstream_RELEASE_VERSION})")
else()
  target_compile_definitions(nexusflow_gpu PUBLIC NF_GPU_HAS_NEXSTREAM=0)
endif()

# --- CLI Runtime App ---
if(NF_GPU_BUILD_APP)
  add_executable(nexusflow_gpu_app
    src/app/main.cpp
  )
  target_link_libraries(nexusflow_gpu_app
    PRIVATE
      Nexusflow::gpu
  )
endif()

# --- Tests ---
if(NF_GPU_BUILD_TESTS)
  enable_testing()
  if(NOT TARGET gtest AND DEFINED NEXUSFLOW_ROOT_DIR AND EXISTS "${NEXUSFLOW_ROOT_DIR}/cmake/3rdparty/gtest.cmake")
    include("${NEXUSFLOW_ROOT_DIR}/cmake/3rdparty/gtest.cmake")
  endif()
  add_subdirectory(tests)
endif()

# --- Examples ---
if(NF_GPU_BUILD_EXAMPLES)
  add_subdirectory(examples)
endif()

# --- Tools ---
if(NF_GPU_BUILD_TOOLS)
  add_subdirectory(tools)
endif()
