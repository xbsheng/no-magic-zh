#!/bin/bash
set -e

cd "$(dirname "$0")"

if [ -d ".git" ]; then
    echo "Git 仓库已存在，跳过初始化。"
else
    echo "=== 初始化 Git 仓库 ==="
    git init
fi

if [ -d "upstream/.git" ] || [ -f "upstream/.git" ]; then
    echo "upstream 子模块已存在，跳过。"
else
    echo "=== 添加 upstream 子模块 ==="
    git submodule add https://github.com/Mathews-Tom/no-magic.git upstream
fi

echo ""
echo "=== 设置完成 ==="
echo "upstream/ 目录已包含原始项目代码。"
echo ""
echo "下一步："
echo "  1. 复制 .env.example 为 .env 并填写 API 配置"
echo "  2. 运行 python scripts/translate.py all   翻译所有文件"
echo "  3. 运行 python scripts/translate.py diff  查看变更"
echo "  4. 运行 python scripts/translate.py sync  增量翻译"
