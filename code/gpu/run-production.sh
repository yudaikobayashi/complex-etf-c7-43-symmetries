#!/bin/bash
# 本番: Z7 単独の対 (z7pair, 12 角度, 2 次の判定 = build/z7pair2) の全 job (L=24 の格子の対称性の代表 700,104 個) を GPU で処理する。
#   再開可能: z7pair-l24.out に job ごとに 1 行 ("job J L 24 boxes N left M")。再起動すると済みの job を飛ばす。
#   一時停止: gpu/PAUSE を作る (投入の間で待つ)。消すと再開。止めるときは Ctrl-C (処理中のバッチは記録されない)。
#   DUTY=0.5 で GPU を使う時間を半分に。BATCH (既定 64) はバッチの job 数 (記録の単位)。
#   GPU ロックはプログラムが取る (PLANMIN 分の予定として owner.txt に書く)。
# 使い方: cd code/gpu && DUTY=0.5 nice -n 19 ./run-production.sh
cd "$(dirname "$0")"
[ -f z7pair-reps.txt ] || python symmetry-reps.py z7pair-reps.txt
[ -f build/z7pair2/eval.spv ] || ./build-shaders.sh z7pair2 ../z7pair.eq --order2
BATCH=${BATCH:-64} DUTY=${DUTY:-0.5} PLANMIN=${PLANMIN:-1440} ./bbgpu.exe run z7pair2 ../z7pair.eq 0 24 z7pair-reps.txt z7pair-l24.out >> run.log 2>&1
python summary.py
