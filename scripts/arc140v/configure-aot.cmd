@echo off
rem Twin of build-sycl2026 with ahead-of-time device code for Lunar Lake (no JIT at first use).
set "VS2022INSTALLDIR=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools"
call "C:\Program Files (x86)\Intel\oneAPI\2026.0\oneapi-vars.bat" >nul 2>&1
cmake -S C:\llm-laptop\prism-b12220 -B C:\llm-laptop\prism-b12220\build-sycl2026-aot -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=icx ^
  -DGGML_SYCL=ON -DGGML_SYCL_TARGET=INTEL -DGGML_SYCL_F16=OFF -DGGML_SYCL_GRAPH=ON ^
  -DGGML_SYCL_DEVICE_ARCH=lnl-m -DGGML_SYCL_MAX_PARALLEL_LINK_JOBS=4 ^
  -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build C:\llm-laptop\prism-b12220\build-sycl2026-aot --target llama-server llama-bench llama-completion -j 6
