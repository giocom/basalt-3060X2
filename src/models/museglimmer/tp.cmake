# src/models/museglimmer/tp.cmake - 2-GPU Tensor-Parallel (TP=2) extension for Muse Glimmer (sm86-muse-tp2).
target_sources(museglimmer_kernels PRIVATE src/models/museglimmer/tp/tp_comm.cu)
target_sources(model_museglimmer PRIVATE
  src/models/museglimmer/tp/tp.cpp
  src/models/museglimmer/tp/tp_forward.cpp)
