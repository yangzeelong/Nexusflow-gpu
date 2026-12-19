add_executable(nexusflow_gpu_nms_benchmark
  nms_ab_benchmark.cpp
)

target_link_libraries(nexusflow_gpu_nms_benchmark
  PRIVATE
    Nexusflow::gpu
)
