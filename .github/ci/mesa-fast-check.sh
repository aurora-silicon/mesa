#!/usr/bin/env bash
set -euo pipefail

# Targeted fast first-check for aurora-wip pull requests.
# Uses the same Meson configuration and ccache namespace as .github/ci/mesa-arm64.sh
# so warm cache hits stay high, compiles only the test targets covering the
# changed files, and runs them with --failfast. Full asahi.yml stays the merge gate.

plan_only=0
if [[ "${1:-}" == "--plan-only" ]]; then
  plan_only=1
  shift
fi

files_list="${1:?usage: mesa-fast-check.sh [--plan-only] <changed-files.txt> [build-dir]}"
build_dir="${2:-build}"

if [[ ! -s "$files_list" ]]; then
  echo "fast-check: empty changed-files list, skipping"
  exit 0
fi

if [[ "$plan_only" -eq 0 ]]; then
  export CC="ccache clang" CXX="ccache clang++"
  export CCACHE_BASEDIR="${CCACHE_BASEDIR:-$PWD}"
  export CCACHE_COMPILERCHECK=content
  export CCACHE_NAMESPACE=mesa-asahi
  ccache --zero-stats

  if [[ ! -f "$build_dir/build.ninja" ]]; then
    meson setup "$build_dir" \
      -Dgallium-drivers=aurora -Dvulkan-drivers=aurora \
      -Dplatforms=wayland,x11 -Dbuild-tests=true -Dtools=drm-shim
  fi
fi

plan_json="$(mktemp)"
trap 'rm -f "$plan_json"' EXIT

python3 - "$files_list" "$build_dir" "$plan_json" <<'PYTHON'
import json
import os
import re
import subprocess
import sys
from pathlib import Path

files_list, build_dir, out_json = sys.argv[1:4]
changed = [line.strip() for line in Path(files_list).read_text().splitlines() if line.strip()]

areas = {
    "compiler": any(p.startswith("src/aurora/compiler/") for p in changed),
    "gallium": any(p.startswith("src/gallium/drivers/aurora/") for p in changed),
    "vulkan": any(p.startswith("src/aurora/vulkan/") for p in changed),
    "libagx": any(p.startswith("src/aurora/libagx/") or p.startswith("src/aurora/lib/") for p in changed),
    "nir": any(p.startswith("src/compiler/nir/") for p in changed),
}

if not any(areas.values()):
    Path(out_json).write_text(json.dumps({"skip": True}))
    sys.exit(0)

tests = json.loads(subprocess.check_output(["meson", "introspect", build_dir, "--tests"], text=True))
targets = json.loads(subprocess.check_output(["meson", "introspect", build_dir, "--targets"], text=True))
target_by_id = {t["id"]: t for t in targets}

build_abs = Path(build_dir).resolve()
src_abs = Path.cwd().resolve()

def target_rel_sources(t):
    rels = set()
    for src_group in t.get("target_sources", []):
        for s in src_group.get("sources", []):
            try:
                rels.add(str(Path(s).resolve().relative_to(src_abs)))
            except ValueError:
                pass
    return rels

def target_compile_arg(t):
    fn = t.get("filename", [])
    if fn:
        try:
            return str(Path(fn[0]).resolve().relative_to(build_abs))
        except ValueError:
            pass
    return t["name"]

target_sources_cache = {tid: target_rel_sources(t) for tid, t in target_by_id.items()}
changed_set = set(changed)

# Core fast Borealis mock/drm-shim smoke tests (< 20 s combined; catches 6/6 measured failures
# including cross-layer src/aurora/libagx/ regressions).
BOREALIS_FAST_SMOKE = {
    "hk_cdm_barrier_stream",
    "hk_sync_chain",
    "hk_xfb_offsets",
    "hk-g16g-host-qcopy-readback",
    "hk-g17d-descriptor-chain",
    "hk_lazy_lod_bias",
    "hk_lazy_twin_ext_wait",
}

selected_tests = []
selected_set = set()

def add_test(t):
    name = t["name"]
    if name not in selected_set:
        selected_set.add(name)
        selected_tests.append(t)

# 1. Always prioritize tests whose directly depended targets compile a changed file.
for t in tests:
    if any(target_sources_cache.get(dep, set()) & changed_set for dep in t.get("depends", [])):
        add_test(t)

# 2. Area-based fast suites.
for t in tests:
    name = t["name"]
    suites = set(t.get("suite", []))
    is_asahi = any(s == "asahi" or s.endswith(":asahi") for s in suites)
    is_nir = any(s == "nir" or s.endswith(":nir") for s in suites)

    if (areas["compiler"] or areas["nir"]) and name == "agx_tests":
        add_test(t)
    if areas["nir"] and is_nir:
        add_test(t)
    if areas["gallium"] and is_asahi:
        # If only Gallium test files changed, step 1 already selected them directly.
        # Otherwise run fast non-shim Gallium unit tests under src/gallium/drivers/aurora/.
        gallium_core_changed = any(
            p.startswith("src/gallium/drivers/aurora/") and not p.startswith("src/gallium/drivers/aurora/tests/")
            for p in changed
        )
        is_shim = any("run-shim.py" in str(a) for a in t.get("cmd", []))
        if gallium_core_changed and not is_shim and any(
            any(s.startswith("src/gallium/drivers/aurora/") for s in target_sources_cache.get(dep, ()))
            for dep in t.get("depends", [])
        ):
            add_test(t)
    if (areas["vulkan"] or areas["libagx"]) and name in BOREALIS_FAST_SMOKE:
        add_test(t)

# 3. If compiler test-*.cpp files changed, extract their gtest suites so we run them first.
gtest_suites = []
compiler_test_files = [p for p in changed if p.startswith("src/aurora/compiler/test/") and p.endswith(".cpp")]
compiler_core_changed = any(
    p.startswith("src/aurora/compiler/") and not p.startswith("src/aurora/compiler/test/")
    for p in changed
)
for p in compiler_test_files:
    fp = Path(p)
    if fp.is_file():
        text = fp.read_text(errors="replace")
        for m in re.finditer(r"\bTEST(?:_F|_P)?\s*\(\s*([A-Za-z0-9_]+)\s*,", text):
            suite = m.group(1)
            if suite not in gtest_suites:
                gtest_suites.append(suite)

# Collect exact ninja build targets for all selected tests.
compile_targets = []
compile_seen = set()
agx_bin = None
for t in selected_tests:
    if t["name"] == "agx_tests" and t.get("cmd"):
        agx_bin = t["cmd"][0]
    for dep in t.get("depends", []):
        if dep in target_by_id:
            arg = target_compile_arg(target_by_id[dep])
            if arg not in compile_seen:
                compile_seen.add(arg)
                compile_targets.append(arg)

plan = {
    "skip": len(selected_tests) == 0,
    "areas": [k for k, v in areas.items() if v],
    "compile_targets": compile_targets,
    "tests": [t["name"] for t in selected_tests],
    "agx_bin": agx_bin,
    "agx_fast_filter": ":".join(f"{s}.*" for s in gtest_suites) if gtest_suites else "",
    "agx_only_filtered": bool(gtest_suites) and areas["compiler"] and not compiler_core_changed and not areas["nir"],
}
Path(out_json).write_text(json.dumps(plan, indent=2) + "\n")
PYTHON

if [[ "$plan_only" -eq 1 ]]; then
  cat "$plan_json"
  exit 0
fi

if python3 -c 'import json, sys; sys.exit(0 if json.load(open(sys.argv[1]))["skip"] else 1)' "$plan_json"; then
  echo "fast-check: no mapped tests selected, skipping"
  exit 0
fi

echo "=== fast-check plan ==="
cat "$plan_json"

mapfile -t compile_targets < <(python3 -c 'import json, sys; print("\n".join(json.load(open(sys.argv[1]))["compile_targets"]))' "$plan_json")
meson compile -C "$build_dir" "${compile_targets[@]}"

agx_bin="$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1])).get("agx_bin") or "")' "$plan_json")"
agx_filter="$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1])).get("agx_fast_filter") or "")' "$plan_json")"
agx_only_filtered="$(python3 -c 'import json, sys; print("1" if json.load(open(sys.argv[1])).get("agx_only_filtered") else "0")' "$plan_json")"

if [[ -n "$agx_bin" && -n "$agx_filter" ]]; then
  echo "=== fast-check: targeted agx_tests --gtest_filter=$agx_filter ==="
  "$agx_bin" --gtest_filter="$agx_filter"
fi

mapfile -t test_names < <(python3 -c '
import json, sys
p = json.load(open(sys.argv[1]))
skip_full_agx = bool(p.get("agx_only_filtered"))
for name in p["tests"]:
    if skip_full_agx and name == "agx_tests":
        continue
    print(name)
' "$plan_json")

if [[ "${#test_names[@]}" -gt 0 ]]; then
  meson test -C "$build_dir" --no-rebuild --failfast \
    --num-processes "$(nproc)" --timeout-multiplier 3 --print-errorlogs \
    "${test_names[@]}"
fi

ccache --show-stats
