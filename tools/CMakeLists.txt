add_executable(nexusflow_gpu_pipeline_benchmark
  benchmarks/pipeline_benchmark.cpp
)

target_link_libraries(nexusflow_gpu_pipeline_benchmark
  PRIVATE
    Nexusflow::gpu
)
