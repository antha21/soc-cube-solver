# Visual Studio 2026 Build Note
Run-Chapter1.ps1 targets "Visual Studio 17 2022" to preserve SOURCE_SHA256.json integrity.
On Visual Studio Community 2026 (CMake 4.4+ / CUDA 13.4), configure and run via:
  cmake -S . -B build -G "Visual Studio 18 2026" -A x64 -DSOC_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86
  cmake --build build --config Release --parallel
  ctest --test-dir build -C Release --output-on-failure
  python tools/run.py --bin-dir build/Release --samples 5 --depths 4 8 12 14 16 18 20 --seconds 60 --nodes 10000000 --max-depth 24
