#!/bin/bash
# ホスト側のビルド (WinLibs g++ + Vulkan SDK)
cd "$(dirname "$0")"
V=/c/VulkanSDK/1.4.357.0
g++ -O2 -std=c++17 -I$V/Include bbgpu.cpp -o ${OUT:-bbgpu.exe} -L$V/Lib -lvulkan-1
