#!/usr/bin/env bash
# build.sh —— 在 MSYS2 里一键编译六个 demo
#
# 用法（在 MSYS2 终端里）：
#   cd /k/code/les-demo
#   ./build.sh
#
# 或者在 PowerShell 里：
#   & 'K:\les-win\msys64\usr\bin\bash.exe' -lc 'cd /k/code/les-demo && ./build.sh'

set -u

export PATH=/k/les-win/msys64/ucrt64/bin:$PATH

cd "$(dirname "$0")" || exit 1

DEMOS="01_naive 02_cache 03_prefetch_wait 04_prefetch_async 05_merge_read 06_a2_overlap 07_quant_leverage"

ok=0
fail=0
for f in $DEMOS; do
    # -static：把 libstdc++/libgcc/winpthread 都链进 exe，
    # 这样 exe 不依赖 MSYS2 的 DLL，可以直接从 PowerShell 或资源管理器双击运行。
    if g++ -O2 -std=c++17 -pthread -static -o "$f.exe" "$f.cpp" 2> "$f.err"; then
        echo "  OK   $f"
        ok=$((ok + 1))
    else
        echo "  FAIL $f"
        cat "$f.err"
        fail=$((fail + 1))
    fi
done

echo
echo "编译完成：成功 $ok 个，失败 $fail 个"
[ "$fail" -eq 0 ] || exit 1
