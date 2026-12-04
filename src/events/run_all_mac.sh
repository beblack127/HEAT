#!/bin/bash
# KOPIS + 프로야구 일정을 한 번에 받고, 4시간 동안 맥이 잠들지 않게 해요.
# 사용: 터미널에서  bash ~/26-2학기/시계열데이터분석및실습/플젝/run_all.sh
# 전원 연결 + 노트북 화면을 연 채로 두세요(덮으면 잠들어요). Claude 데스크톱 앱도 켜 두세요.
DIR="$(cd "$(dirname "$0")" && pwd)"
caffeinate -dimsu -t 14400 &
CAF=$!
read -s -p "KOPIS 서비스 키: " KOPIS_KEY; echo
export KOPIS_KEY
for i in 1 2 3; do (cd "$DIR/kopis" && python3 kopis_fetch.py) && break; echo "KOPIS 다시 시도 $i"; sleep 30; done
unset KOPIS_KEY
for i in 1 2 3; do (cd "$DIR/kbo" && python3 kbo_fetch.py) && break; echo "KBO 다시 시도 $i"; sleep 30; done
echo "모두 끝났어요. $(date)" | tee "$DIR/run_all_done.txt"
wait $CAF
