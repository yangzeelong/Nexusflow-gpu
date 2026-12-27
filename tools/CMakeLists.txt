add_executable(nexusflow_gpu_nms_benchmark
  nms_ab_benchmark.cpp
)

target_link_libraries(nexusflow_gpu_nms_benchmark
  PRIVATE
    Nexusflow::gpu
)

add_executable(nexusflow_gpu_hotplug_stress
  hotplug_stress_benchmark.cpp
)

target_link_libraries(nexusflow_gpu_hotplug_stress
  PRIVATE
    Nexusflow::gpu
)

if(NF_GPU_ENABLE_CUDA AND NF_GPU_ENABLE_TENSORRT AND Nexstream_FOUND)
  add_executable(nexusflow_gpu_rtsp_hotplug_regression
    rtsp_hotplug_regression.cpp
  )
  target_link_libraries(nexusflow_gpu_rtsp_hotplug_regression
    PRIVATE
      Nexusflow::gpu
  )
endif()
