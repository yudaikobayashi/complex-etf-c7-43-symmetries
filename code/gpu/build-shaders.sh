#!/bin/bash
# シェーダーの生成とコンパイル: ./build_shaders.sh 名前 式ファイル   (例: ./build_shaders.sh z7pair ../z7pair.eq)
set -e
cd "$(dirname "$0")"
G=/c/VulkanSDK/1.4.357.0/Bin/glslc
mkdir -p build/$1
python gen-shader-equations.py $2 build/$1/eq.inc $3
D=$(head -1 $2 | awk '{print $3}')
SQ=$(python -c "import math;print(repr(math.sqrt($D)))")
$G -O --target-env=vulkan1.3 -Ibuild/$1 -DSQRTD=$SQ -DSPLIT=${SPLIT:-0} eval.comp -o build/$1/eval.spv
$G -O --target-env=vulkan1.3 ctl.comp -o ctl.spv
$G -O --target-env=vulkan1.3 copy.comp -o copy.spv
