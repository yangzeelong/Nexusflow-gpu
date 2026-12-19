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
