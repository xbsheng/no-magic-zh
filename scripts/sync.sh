#!/bin/bash
set -e

cd "$(dirname "$0")/.."

echo "=== 1. 更新 upstream 子模块 ==="
cd upstream
git fetch origin
BEFORE=$(git rev-parse HEAD)
git pull origin main
AFTER=$(git rev-parse HEAD)
cd ..

if [ "$BEFORE" = "$AFTER" ]; then
    echo "upstream 无更新 (当前 ${BEFORE:0:8})"
else
    echo "upstream 已更新: ${BEFORE:0:8} -> ${AFTER:0:8}"
    echo ""
    echo "=== 变更的文件 ==="
    cd upstream
    git diff --name-only "$BEFORE" "$AFTER" -- \
        '01-foundations/' '02-alignment/' '03-systems/' \
        'README.md' 'CONTRIBUTING.md'
    cd ..
fi

echo ""
echo "=== 2. 检测需要翻译的文件 ==="
python scripts/translate.py diff

echo ""
echo "如需执行增量翻译，请运行："
echo "  python scripts/translate.py sync"
