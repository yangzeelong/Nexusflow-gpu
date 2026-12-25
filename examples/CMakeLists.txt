add_executable(nexusflow_gpu_hello
  hello_gpu/main.cpp
)

target_link_libraries(nexusflow_gpu_hello
  PRIVATE
    Nexusflow::gpu
)

add_executable(nexusflow_gpu_vision_demo
  vision_pipeline/main.cpp
)

target_link_libraries(nexusflow_gpu_vision_demo
  PRIVATE
    Nexusflow::gpu
)

add_executable(nexusflow_gpu_yolov8_trt
  yolov8_trt/main.cpp
)

target_link_libraries(nexusflow_gpu_yolov8_trt
  PRIVATE
    Nexusflow::gpu
)

if(NF_GPU_ENABLE_CUDA AND NF_GPU_ENABLE_TENSORRT)
  add_executable(nexusflow_gpu_yolov8_raw
    yolov8_trt/raw_baseline.cpp
  )
  target_include_directories(nexusflow_gpu_yolov8_raw
    PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/../src"
  )
  target_link_libraries(nexusflow_gpu_yolov8_raw
    PRIVATE
      Nexusflow::gpu
  )
endif()

# --- NexStream demo (optional) ---
# Needs NexStream >= 0.4.0 installed with its CMake package. Point NEXSTREAM_ROOT
# at the install prefix, or let the glob below pick up the newest local C:/Tools
# install. When NexStream is absent the target is skipped and the rest of the
# build is unaffected.
if(NF_GPU_ENABLE_CUDA AND NF_GPU_ENABLE_TENSORRT)
  if(DEFINED ENV{NEXSTREAM_ROOT})
    list(APPEND CMAKE_PREFIX_PATH "$ENV{NEXSTREAM_ROOT}")
  else()
    file(GLOB _nf_nexstream_dirs LIST_DIRECTORIES true "C:/Tools/NexStream-*")
    list(SORT _nf_nexstream_dirs ORDER DESCENDING)
    foreach(_dir IN LISTS _nf_nexstream_dirs)
      if(EXISTS "${_dir}/lib/cmake/Nexstream/NexstreamConfig.cmake")
        list(APPEND CMAKE_PREFIX_PATH "${_dir}")
        break()
      endif()
    endforeach()
  endif()

  find_package(Nexstream 0.4.0 CONFIG QUIET)
  if(Nexstream_FOUND)
    # Optional SDL3 for lightweight cross-platform display window.
    # Point SDL3_ROOT (env) or -DSDL3_DIR=<path> at the SDL3 CMake package.
    if(DEFINED ENV{SDL3_ROOT})
      list(APPEND CMAKE_PREFIX_PATH "$ENV{SDL3_ROOT}")
    endif()
    find_package(SDL3 CONFIG QUIET)

    add_executable(nexusflow_gpu_nexstream_demo
      nexstream_pipeline/main.cpp
      nexstream_pipeline/NexStreamSourceModule.cpp
      nexstream_pipeline/DisplaySink.cpp
      nexstream_pipeline/MultiDisplaySink.cpp
      nexstream_pipeline/StructuredOutputSink.cpp
      nexstream_pipeline/SdlDisplayWindow.cpp
      nexstream_pipeline/ByteTracker.cpp
    )
    target_compile_definitions(nexusflow_gpu_nexstream_demo
      PRIVATE
        NOMINMAX
        WIN32_LEAN_AND_MEAN
    )
    target_link_libraries(nexusflow_gpu_nexstream_demo
      PRIVATE
        Nexusflow::gpu
        Nexstream::nexstream
    )
    if(WIN32)
      target_link_libraries(nexusflow_gpu_nexstream_demo PRIVATE ws2_32)
    endif()
    if(SDL3_FOUND AND TARGET SDL3::SDL3)
      target_compile_definitions(nexusflow_gpu_nexstream_demo PRIVATE NF_GPU_HAS_SDL3=1)
      target_link_libraries(nexusflow_gpu_nexstream_demo PRIVATE SDL3::SDL3)
      message(STATUS "NexStream demo SDL3 display enabled (SDL3 ${SDL3_VERSION})")
    else()
      target_compile_definitions(nexusflow_gpu_nexstream_demo PRIVATE NF_GPU_HAS_SDL3=0)
      message(STATUS "SDL3 not found; NexStream demo built in headless-only display mode")
    endif()
    message(STATUS "NexStream demo enabled (Nexstream ${Nexstream_RELEASE_VERSION})")
  else()
    message(STATUS "NexStream not found; skipping nexusflow_gpu_nexstream_demo")
  endif()
endif()
