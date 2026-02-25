#!/usr/bin/env python3
"""
no-magic-zh 翻译工具

将 no-magic 项目的英文注释、文档字符串和 Markdown 文档翻译为中文。
支持增量翻译：只翻译上游仓库中有变更的文件。

用法：
    python scripts/translate.py all              # 翻译所有文件
    python scripts/translate.py diff             # 查看哪些文件需要翻译
    python scripts/translate.py sync             # 仅翻译有变更的文件
    python scripts/translate.py file README.md   # 翻译指定文件

配置（通过环境变量或 .env 文件）：
    TRANSLATE_API_BASE   API 基础 URL
    TRANSLATE_API_KEY    API 密钥
    TRANSLATE_MODEL      模型名称
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

# ============================================================
# 路径常量
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent.parent
UPSTREAM_DIR = ROOT_DIR / "upstream"
STATE_FILE = ROOT_DIR / ".translation-state.json"
GLOSSARY_FILE = ROOT_DIR / "glossary.json"
ENV_FILE = ROOT_DIR / ".env"

TRANSLATABLE_DIRS = ["01-foundations", "02-alignment", "03-systems"]
TRANSLATABLE_ROOT_FILES = ["README.md", "CONTRIBUTING.md"]


# ============================================================
# .env 加载
# ============================================================

def load_dotenv(path: Path) -> None:
    """从 .env 文件加载环境变量（不覆盖已有值）。"""
    if not path.exists():
        return
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip("'\"")
            if key and key not in os.environ:
                os.environ[key] = value


load_dotenv(ENV_FILE)

API_BASE = os.environ.get("TRANSLATE_API_BASE", "https://api.openai.com/v1")
API_KEY = os.environ.get("TRANSLATE_API_KEY", "")
API_MODEL = os.environ.get("TRANSLATE_MODEL", "gpt-4o")


# ============================================================
# 工具函数
# ============================================================

def file_hash(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def load_json(path: Path, default: dict | list | None = None):
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return default if default is not None else {}


def save_json(path: Path, data) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")


def format_glossary() -> str:
    glossary = load_json(GLOSSARY_FILE, {})
    if not glossary:
        return "（无术语表）"
    lines = [f"  {en} → {zh}" for en, zh in glossary.items()]
    return "\n".join(lines)


# ============================================================
# AI API 调用
# ============================================================

def call_api(system_prompt: str, user_prompt: str, max_retries: int = 3) -> str:
    if not API_KEY:
        print("错误: 请设置 TRANSLATE_API_KEY 环境变量，或创建 .env 文件。")
        print("参考 .env.example 文件进行配置。")
        sys.exit(1)

    url = f"{API_BASE.rstrip('/')}/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {API_KEY}",
    }
    payload = {
        "model": API_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.3,
    }

    for attempt in range(max_retries):
        try:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            req = Request(url, body, headers)
            with urlopen(req, timeout=180) as resp:
                data = json.loads(resp.read())
            return data["choices"][0]["message"]["content"]
        except (URLError, HTTPError, KeyError, json.JSONDecodeError) as e:
            if attempt < max_retries - 1:
                wait = 2 ** (attempt + 1)
                print(f"  API 调用失败，{wait}s 后重试... ({e})")
                time.sleep(wait)
            else:
                print(f"  API 调用最终失败: {e}")
                raise


def strip_code_fences(text: str) -> str:
    """去除 AI 返回中可能包含的 markdown 代码块包裹。"""
    text = text.strip()
    pattern = r"^```(?:python|markdown|md|text)?\s*\n(.*?)```\s*$"
    match = re.match(pattern, text, re.DOTALL)
    if match:
        return match.group(1)
    return text


# ============================================================
# Python 文件翻译
# ============================================================

PYTHON_SYSTEM_PROMPT = """\
你是一个 AI/ML 技术文档翻译专家。你的任务是将 Python 源代码文件中的英文注释和文档字符串翻译为中文。

## 严格规则

1. **翻译范围**：只翻译以下内容：
   - `#` 行注释和行尾注释
   - 三引号文档字符串（`\"\"\"...\"\"\"` 或 `'''...'''`）
   - `print()` 调用中的纯文本提示（不含变量引用的部分）

2. **禁止修改**：
   - 任何代码逻辑、变量名、函数名、类名、导入语句
   - 数字常量、字符串常量（非注释/docstring）
   - f-string 中的 {{表达式}} 部分
   - 文件的空行和缩进结构

3. **翻译风格**：
   - 专业术语保留英文缩写并在首次出现时加中文注释，如：BPE（字节对编码）
   - 数学公式和变量引用保持英文，如 O(n)、s_i
   - 保留论文引用的原始英文信息
   - 翻译要准确、自然、符合中文技术文档习惯

4. **输出格式**：
   - 直接返回完整的 Python 源代码
   - 不要用 ``` 代码块包裹
   - 确保翻译后的文件仍然是语法正确的可运行 Python 代码

## 术语表

{glossary}"""


def verify_python(source: str) -> tuple[bool, str]:
    try:
        ast.parse(source)
        return True, ""
    except SyntaxError as e:
        return False, str(e)


def translate_python(src_path: Path, dst_path: Path, glossary_text: str) -> bool:
    with open(src_path, "r", encoding="utf-8") as f:
        source = f.read()

    system = PYTHON_SYSTEM_PROMPT.format(glossary=glossary_text)
    result = call_api(system, source)
    result = strip_code_fences(result)

    ok, err = verify_python(result)
    if not ok:
        print(f"  警告: 翻译结果有语法错误 ({err})，重试中...")
        retry_prompt = (
            f"你上次的翻译产生了 Python 语法错误：{err}\n"
            f"请重新翻译，务必确保输出是合法的 Python 代码。\n\n{source}"
        )
        result = call_api(system, retry_prompt)
        result = strip_code_fences(result)
        ok, err = verify_python(result)
        if not ok:
            print(f"  失败: 重试后仍有语法错误，跳过 ({err})")
            return False

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with open(dst_path, "w", encoding="utf-8") as f:
        f.write(result)
    return True


# ============================================================
# Markdown 文件翻译
# ============================================================

MARKDOWN_SYSTEM_PROMPT = """\
你是一个 AI/ML 技术文档翻译专家。你的任务是将 Markdown 文件翻译为中文。

## 严格规则

1. **翻译范围**：翻译所有英文文本内容

2. **保持不变**：
   - 所有 Markdown 格式（标题层级、列表、表格、链接语法）
   - 所有 URL 和文件路径
   - 代码块（```...```）内的全部内容
   - 行内代码（`...`）内的内容
   - Badge 图片 URL
   - HTML 标签和属性

3. **翻译风格**：
   - 专业术语保留英文缩写并加中文翻译，如：注意力机制（Attention）
   - 保持段落结构和空行
   - 译文要通顺自然

4. **输出格式**：
   - 直接返回翻译后的完整 Markdown 内容
   - 不要额外用 ``` 包裹

## 术语表

{glossary}"""


def translate_markdown(src_path: Path, dst_path: Path, glossary_text: str) -> bool:
    with open(src_path, "r", encoding="utf-8") as f:
        source = f.read()

    system = MARKDOWN_SYSTEM_PROMPT.format(glossary=glossary_text)
    result = call_api(system, source)
    result = strip_code_fences(result)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with open(dst_path, "w", encoding="utf-8") as f:
        f.write(result)
    return True


# ============================================================
# 文件发现与变更检测
# ============================================================

def discover_files() -> list[str]:
    """找到 upstream 中所有需要翻译的文件。"""
    files: list[str] = []

    for name in TRANSLATABLE_ROOT_FILES:
        if (UPSTREAM_DIR / name).exists():
            files.append(name)

    for dirname in TRANSLATABLE_DIRS:
        dirpath = UPSTREAM_DIR / dirname
        if not dirpath.exists():
            continue
        for f in sorted(dirpath.iterdir()):
            if f.suffix in (".py", ".md"):
                files.append(f"{dirname}/{f.name}")

    return files


def get_changed_files(state: dict) -> tuple[list[str], list[str]]:
    """返回 (新文件列表, 变更文件列表)。"""
    files = discover_files()
    file_states = state.get("files", {})
    new_files: list[str] = []
    changed: list[str] = []

    for relpath in files:
        src = UPSTREAM_DIR / relpath
        current_hash = file_hash(src)
        if relpath not in file_states:
            new_files.append(relpath)
        elif file_states[relpath].get("source_hash") != current_hash:
            changed.append(relpath)

    return new_files, changed


# ============================================================
# 翻译执行
# ============================================================

def translate_file(relpath: str, glossary_text: str, state: dict) -> None:
    src = UPSTREAM_DIR / relpath
    dst = ROOT_DIR / relpath

    print(f"  [{relpath}]")

    if relpath.endswith(".py"):
        success = translate_python(src, dst, glossary_text)
    elif relpath.endswith(".md"):
        success = translate_markdown(src, dst, glossary_text)
    else:
        print(f"  跳过: 不支持的文件类型")
        return

    timestamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    state.setdefault("files", {})[relpath] = {
        "source_hash": file_hash(src),
        "translated_at": timestamp,
        "status": "done" if success else "failed",
    }

    print(f"  {'完成' if success else '失败'}")


# ============================================================
# 命令实现
# ============================================================

def cmd_all(args: argparse.Namespace) -> None:
    """翻译所有文件。"""
    state = load_json(STATE_FILE, {"files": {}})
    glossary_text = format_glossary()
    files = discover_files()

    print(f"发现 {len(files)} 个待翻译文件\n")

    for i, relpath in enumerate(files, 1):
        print(f"[{i}/{len(files)}]")
        translate_file(relpath, glossary_text, state)
        save_json(STATE_FILE, state)
        print()

    done = sum(1 for f in state.get("files", {}).values() if f["status"] == "done")
    failed = sum(1 for f in state.get("files", {}).values() if f["status"] == "failed")
    print(f"翻译完成: {done} 成功, {failed} 失败")


def cmd_diff(args: argparse.Namespace) -> None:
    """显示哪些文件需要翻译。"""
    state = load_json(STATE_FILE, {"files": {}})
    new_files, changed = get_changed_files(state)

    if not new_files and not changed:
        print("所有文件已是最新翻译，无需更新。")
        return

    if new_files:
        print(f"新文件 ({len(new_files)}):")
        for f in new_files:
            print(f"  + {f}")

    if changed:
        print(f"\n已变更 ({len(changed)}):")
        for f in changed:
            print(f"  ~ {f}")

    print(f"\n共需翻译 {len(new_files) + len(changed)} 个文件")
    print("运行 python scripts/translate.py sync 执行增量翻译")


def cmd_sync(args: argparse.Namespace) -> None:
    """仅翻译有变更的文件。"""
    state = load_json(STATE_FILE, {"files": {}})
    glossary_text = format_glossary()
    new_files, changed = get_changed_files(state)

    to_translate = new_files + changed
    if not to_translate:
        print("所有文件已是最新翻译，无需更新。")
        return

    print(f"需要翻译 {len(to_translate)} 个文件\n")

    for i, relpath in enumerate(to_translate, 1):
        print(f"[{i}/{len(to_translate)}]")
        translate_file(relpath, glossary_text, state)
        save_json(STATE_FILE, state)
        print()

    done = sum(1 for f in to_translate
               if state.get("files", {}).get(f, {}).get("status") == "done")
    print(f"增量翻译完成: {done}/{len(to_translate)} 成功")


def cmd_file(args: argparse.Namespace) -> None:
    """翻译指定的单个文件。"""
    state = load_json(STATE_FILE, {"files": {}})
    glossary_text = format_glossary()

    relpath = args.file
    src = UPSTREAM_DIR / relpath
    if not src.exists():
        print(f"文件不存在: {src}")
        print(f"可用文件: {', '.join(discover_files())}")
        sys.exit(1)

    translate_file(relpath, glossary_text, state)
    save_json(STATE_FILE, state)


def cmd_status(args: argparse.Namespace) -> None:
    """显示当前翻译状态概览。"""
    state = load_json(STATE_FILE, {"files": {}})
    all_files = discover_files()
    file_states = state.get("files", {})

    done = []
    failed = []
    pending = []

    for f in all_files:
        info = file_states.get(f)
        if info is None:
            pending.append(f)
        elif info["status"] == "done":
            done.append(f)
        else:
            failed.append(f)

    print(f"翻译状态概览")
    print(f"  总文件数:   {len(all_files)}")
    print(f"  已完成:     {len(done)}")
    print(f"  失败:       {len(failed)}")
    print(f"  未翻译:     {len(pending)}")

    if failed:
        print(f"\n失败的文件:")
        for f in failed:
            print(f"  ✗ {f}")

    if pending:
        print(f"\n未翻译的文件:")
        for f in pending:
            print(f"  - {f}")


# ============================================================
# 主入口
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="no-magic-zh 翻译工具 — 将 no-magic 项目翻译为中文",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
示例:
  python scripts/translate.py all                    翻译所有文件
  python scripts/translate.py diff                   查看哪些文件需要更新
  python scripts/translate.py sync                   增量翻译变更文件
  python scripts/translate.py file 01-foundations/microgpt.py  翻译指定文件
  python scripts/translate.py status                 查看翻译状态
""",
    )

    sub = parser.add_subparsers(dest="command")
    sub.add_parser("all", help="翻译所有文件")
    sub.add_parser("diff", help="显示哪些文件有变更需要翻译")
    sub.add_parser("sync", help="仅翻译有变更的文件（增量翻译）")
    sub.add_parser("status", help="显示当前翻译状态")

    file_parser = sub.add_parser("file", help="翻译指定的单个文件")
    file_parser.add_argument("file", help="相对于 upstream/ 的文件路径")

    args = parser.parse_args()

    if not UPSTREAM_DIR.exists():
        print("错误: upstream/ 目录不存在。")
        print("请先运行:  bash setup.sh")
        sys.exit(1)

    commands = {
        "all": cmd_all,
        "diff": cmd_diff,
        "sync": cmd_sync,
        "file": cmd_file,
        "status": cmd_status,
    }

    if args.command in commands:
        commands[args.command](args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
