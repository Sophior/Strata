# Experimental Metal control vectors for Strata v0.2.35

This independent patch targets Qwen3.8-Flash-Next on Apple Silicon. It leaves control vectors off by default. A vector can change refusals and other model behavior. Keep the unmodified engine for comparison. No performance gain is claimed.

## Build and test

Start in the repository root on macOS with Apple Command Line Tools. Use a separate build directory. Follow the Mac source setup in docs/MAC.md for CMake, Ninja and Apple's metal-cpp headers. Set METAL_CPP_DIR to the directory containing Metal/Metal.hpp.

```sh
clang++ -std=c++20 -Iengine/include engine/metal/tests/esp-host.cpp engine/metal/src/engine/cvec.cpp -o /tmp/strata-esp-host
/tmp/strata-esp-host
clang++ -std=c++17 -fobjc-arc -framework Metal -framework Foundation engine/metal/tests/esp-metal.mm -o /tmp/strata-esp-metal
/tmp/strata-esp-metal
cmake -S engine/metal -B build-esp -G Ninja -DCMAKE_BUILD_TYPE=Release -DMETAL_CPP_DIR="$METAL_CPP_DIR"
cmake --build build-esp --target strata --parallel 2
```

The Metal test compiles the control-vector functions from gr.metal at runtime. It compares single and batched rows against CPU calculations and checks that no pending write is left. Keep the source tree available for runtime shaders.

## Use

Copy a working local Strata server configuration outside the checkout. Protect it as a secret. Set its exe to the absolute path of build-esp/strata. Append these entries to its args array, substituting an absolute vector path.

```json
["--control-vector-scaled", "/path/to/vector.gguf:1.0", "--control-vector-layer-range", "4", "44", "--cvec-mode", "project", "--cvec-dir", "per-layer"]
```

Stop the original server before loading a second large model. Run `strata serve --profile /path/to/private-config.json --host 127.0.0.1 --parallel 1`. Check the engine log for both the host's steered layer count and the Metal control vector load. Compare identical prompts with and without projection before relying on output. Stop the test server to return to the original configuration.

## Evidence and limits

Based on commit 1503ce9. Local test on an Apple M6 Mac mini with 16 GB, macOS 27.2.1, Q2_0 and 8192 context. The engine reported 41 steered layers and generated 24 tokens. That short request exhausted the token budget during reasoning. Two subsequent vision requests correctly identified red and blue test images. This does not establish output quality, equivalence to CUDA, or sustained vision throughput. Multi-user concurrency, speculative decoding and other model families remain unverified. The implementation uses the Metal window and prompt graphs, not the generic CUDA dispatch API.
