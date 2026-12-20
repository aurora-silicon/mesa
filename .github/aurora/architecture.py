# SPDX-License-Identifier: MIT
"""Check Aurora source from the repository root. No build or dependencies.

The sorted baseline counts direct environment reads by file and name, and
chip comparisons by file. Reduce counts or delete keys when removing gates.
The policy job checks proposed budgets against the default branch.
"""

import json
from collections import Counter
from pathlib import Path
import re
import sys


BASELINE = Path(__file__).with_name("architecture.json")
EXTENSIONS = {".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".hxx", ".inc", ".inl", ".cl"}
# Identity and capability definitions. Match exact paths, never basenames.
# Ordinary table initializers (including Vulkan feature tables) are not gates.
DEVICE_INFO = {
    "lib/agx_chip.c", "lib/agx_chip.h", "lib/agx_device.c",
    "lib/agx_isa.c", "lib/agx_isa.h", "isa/agx_isa.c", "isa/agx_isa.h",
}

COMMENT_OR_LITERAL = re.compile(r"""//[^\n]*|/\*.*?\*/|"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'""", re.S)
ENV_NAME = re.compile(r"(?:BRL|HK|BOREALIS|AURORA|AGX\d*|ASAHI(?!_SHIM_|_TEST_))_\w+")
ENV_CALL = re.compile(
    r'\b(?:(?:getenv|os_get_option|debug_get_(?:\w+_)?option)\s*\('
    r'|DEBUG_GET_ONCE_(?:\w+_)?OPTION\s*\(\s*\w+\s*,'
    r'|brl_frame_anatomy_env\s*\()\s*((?:"\w*"\s*)+)'
)
CHIP = r"AGX_CHIP_G\d+\w*\b"
COMPARE = r"(?:[!=]=|[<>](?![<>])=?)"
CHIP_GATE = re.compile(
    rf"(?:case\b|{COMPARE})\s*\(?\s*{CHIP}|{CHIP}\s*{COMPARE}"
)
# Check only at candidate positions so the main search can skip to literals.
BOUNDARY = re.compile(r"\b(?=\w)|(?<![-<>])(?=[<>])|(?=[!=])")
IF_ZERO = re.compile(r"#\s*if\s*\(?\s*0\b")
DIRECTIVE = re.compile(r"^[ \t]*#[ \t]*(if|ifdef|ifndef|elif|else|endif)\b(.*)", re.M)


def mask(match):
    """Keep identifier-like string arguments and physical line numbers."""
    token = match[0]
    if token.startswith('"') and re.fullmatch(r'"\w*"', token):
        return token
    return " " + "\n" * token.count("\n")


def dead_blocks(code):
    stack = []
    for directive in DIRECTIVE.finditer(code):
        kind, expr = directive.groups()
        if kind in ("if", "ifdef", "ifndef"):
            disabled = kind == "if" and re.fullmatch(r"\s*(?:0|\(\s*0\s*\))\s*", expr)
            stack.append(directive.start() if disabled else None)
        elif stack:
            start = stack.pop()
            if start is not None:
                size = code.count("\n", start, directive.start()) - 1
                if size > 100:
                    yield code.count("\n", 0, start) + 1, size
            if kind != "endif":
                stack.append(None)  # The #else / #elif arm may be live.


def gates(path, source):
    """Yield one key per occurrence so a repeated lookup cannot reuse a slot."""
    env = any(word in source for word in ("getenv", "get_option", "debug_get_",
                                         "DEBUG_GET_ONCE_", "brl_frame_anatomy_env"))
    chip = path not in DEVICE_INFO and "AGX_CHIP_G" in source
    dead = IF_ZERO.search(source)
    if not (env or chip or dead):
        return

    code = COMMENT_OR_LITERAL.sub(mask, source.replace("\\\n", "\n"))
    if env:
        for call in ENV_CALL.finditer(code):
            name = "".join(re.findall(r'"(\w*)"', call[1]))
            if ENV_NAME.fullmatch(name):
                yield f"env {path} {name}", code.count("\n", 0, call.start()) + 1
    if chip:
        for gate in CHIP_GATE.finditer(code):
            if BOUNDARY.match(code, gate.start()):
                yield f"chip {path}", code.count("\n", 0, gate.start()) + 1
    if dead:
        for line, size in dead_blocks(code):
            yield f"#if 0 {path} ({size} lines)", line


# Informational only. Mesa puts function names and outer braces in column 1.
FUNCTION = re.compile(r"\n(\w+)\([^;{}]*\)\s*\n\{\n")


def functions(path, source):
    for match in FUNCTION.finditer(source):
        end = source.find("\n}", match.end() - 1)
        if end >= 0:
            yield source.count("\n", match.start(), end) + 1, path, match[1]


def scan(root):
    counts = Counter()
    locations = {}
    sizes = []
    files = lines = 0
    for file in sorted(root.rglob("*")):
        if file.suffix not in EXTENSIONS or file.is_symlink() or not file.is_file():
            continue
        path = file.relative_to(root).as_posix()
        source = file.read_text(encoding="utf-8", errors="replace")
        files += 1
        lines += source.count("\n") + int(bool(source) and not source.endswith("\n"))
        sizes.extend(functions(path, source))
        for key, line in gates(path, source):
            counts[key] += 1
            locations[key] = f"{root}/{path}:{line}"

    if not files:
        raise ValueError(f"no Aurora sources under {root}")
    print(f"Aurora: {files} source files, {lines} physical lines")
    print("Largest functions (approximate lines):")
    for size, path, name in sorted(sizes, reverse=True)[:5]:
        print(f"  {size:5}  {path}  {name}")
    return counts, locations


def check(counts, baseline, locations=None):
    extra = counts - baseline
    for key in sorted(extra):
        where = locations[key] if locations is not None else BASELINE
        print(f"{where}: {key} increased from {baseline[key]} to {counts[key]}")
    removed = sum((baseline - counts).values())
    if removed and locations is not None:
        print(f"Removed {removed} legacy gates — update allowlist to lock in cleanup!")
    return int(bool(extra))


def main():
    baseline = Counter(json.loads(BASELINE.read_text()))
    if sys.argv[1:] == ["--check-baseline"]:
        # Run from the trusted checkout. Treat the PR's baseline only as data.
        proposed = Counter(json.load(sys.stdin))
        return check(proposed, baseline)
    counts, locations = scan(Path("src/aurora"))
    for kind in ("env", "chip"):
        print(f"{kind} gates: {sum(n for k, n in counts.items() if k.startswith(kind + ' '))}")
    return check(counts, baseline, locations)


if __name__ == "__main__":
    sys.exit(main())
