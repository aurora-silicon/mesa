#!/usr/bin/env bash
set -euo pipefail

# Targeted fast first-check for aurora-wip pull requests.
# Uses the same Meson configuration and ccache namespace as .github/ci/mesa-arm64.sh
# so warm cache hits stay high, compiles only the test targets covering the
# changed files via ninja, and runs them with --maxfail 1. Full asahi.yml stays
# the full merge gate.

plan_only=0
if [[ "${1:-}" == "--plan-only" ]]; then
  plan_only=1
  shift
fi

files_list="${1:?usage: mesa-fast-check.sh [--plan-only] <changed-files.txt> [build-dir]}"
build_dir="${2:-build}"

if [[ ! -s "$files_list" ]]; then
  echo "fast-check: not evaluated (empty changed-files list)"
  exit 0
fi

if [[ "$plan_only" -eq 0 ]]; then
  export CC="${CC:-ccache clang}" CXX="${CXX:-ccache clang++}"
  export CCACHE_BASEDIR="${CCACHE_BASEDIR:-$PWD}"
  export CCACHE_COMPILERCHECK=content
  export CCACHE_NAMESPACE=mesa-asahi
  if command -v ccache >/dev/null 2>&1; then
    ccache --zero-stats
  fi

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

def target_ninja_output(t):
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
gallium_core_changed = any(
    p.startswith("src/gallium/drivers/aurora/") and not p.startswith("src/gallium/drivers/aurora/tests/")
    for p in changed
)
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
        is_shim = any("run-shim.py" in str(a) for a in t.get("cmd", []))
        if gallium_core_changed and not is_shim and any(
            any(s.startswith("src/gallium/drivers/aurora/") for s in target_sources_cache.get(dep, ()))
            for dep in t.get("depends", [])
        ):
            add_test(t)
    if (areas["vulkan"] or areas["libagx"]) and name in BOREALIS_FAST_SMOKE:
        add_test(t)

# 3. If compiler test-*.cpp files changed, extract their gtest suites so we run them first.
# Match both unprefixed (Suite.*) and prefixed parameterized (*/Suite.*) TEST_P suites.
# Any non-test-*.cpp change under src/aurora/compiler/ (including shared test headers)
# still runs the full agx_tests suite.
gtest_suites = []
compiler_test_cpp = [
    p for p in changed
    if p.startswith("src/aurora/compiler/test/") and Path(p).name.startswith("test-") and p.endswith(".cpp")
]
compiler_non_test_cpp = any(
    p.startswith("src/aurora/compiler/") and p not in compiler_test_cpp
    for p in changed
)
for p in compiler_test_cpp:
    fp = Path(p)
    if fp.is_file():
        text = fp.read_text(errors="replace")
        for m in re.finditer(r"\bTEST(?:_F|_P)?\s*\(\s*([A-Za-z0-9_]+)\s*,", text):
            suite = m.group(1)
            if suite not in gtest_suites:
                gtest_suites.append(suite)

filter_patterns = []
for s in gtest_suites:
    filter_patterns.append(f"{s}.*")
    filter_patterns.append(f"*/{s}.*")

# Collect exact ninja output paths for all selected tests.
compile_targets = []
compile_seen = set()
agx_bin = None
for t in selected_tests:
    if t["name"] == "agx_tests" and t.get("cmd"):
        agx_bin = t["cmd"][0]
    for dep in t.get("depends", []):
        if dep in target_by_id:
            arg = target_ninja_output(target_by_id[dep])
            if arg not in compile_seen:
                compile_seen.add(arg)
                compile_targets.append(arg)

plan = {
    "skip": len(selected_tests) == 0,
    "areas": [k for k, v in areas.items() if v],
    "compile_targets": compile_targets,
    "tests": [t["name"] for t in selected_tests],
    "agx_bin": agx_bin,
    "agx_fast_filter": ":".join(filter_patterns),
    "agx_only_filtered": bool(gtest_suites) and areas["compiler"] and not compiler_non_test_cpp and not areas["nir"],
}
Path(out_json).write_text(json.dumps(plan, indent=2) + "\n")
PYTHON

if [[ "$plan_only" -eq 1 ]]; then
  cat "$plan_json"
  exit 0
fi

if python3 -c 'import json, sys; sys.exit(0 if json.load(open(sys.argv[1]))["skip"] else 1)' "$plan_json"; then
  echo "fast-check: not evaluated (no mapped tests selected)"
  exit 0
fi

echo "=== fast-check plan ==="
cat "$plan_json"

mapfile -t compile_targets < <(python3 -c '
import json, sys
for target in json.load(open(sys.argv[1]))["compile_targets"]:
    print(target)
' "$plan_json")

if [[ "${#compile_targets[@]}" -gt 0 ]]; then
  ninja_args=()
  if [[ -n "${MESA_FAST_CHECK_JOBS:-}" ]]; then
    ninja_args+=(-j "$MESA_FAST_CHECK_JOBS")
  fi
  ninja -C "$build_dir" "${ninja_args[@]}" "${compile_targets[@]}"
fi

agx_bin="$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1])).get("agx_bin") or "")' "$plan_json")"
agx_filter="$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1])).get("agx_fast_filter") or "")' "$plan_json")"
agx_only_filtered="$(python3 -c 'import json, sys; print("1" if json.load(open(sys.argv[1])).get("agx_only_filtered") else "0")' "$plan_json")"

ran_filtered_agx=0
if [[ -n "$agx_bin" && -n "$agx_filter" ]]; then
  matched_cases="$("$agx_bin" --gtest_list_tests --gtest_filter="$agx_filter" | grep -c '^  ' || true)"
  if [[ "$matched_cases" -gt 0 ]]; then
    echo "=== fast-check: targeted agx_tests ($matched_cases cases, --gtest_filter=$agx_filter) ==="
    "$agx_bin" --gtest_filter="$agx_filter"
    ran_filtered_agx=1
  else
    echo "=== fast-check: filter '$agx_filter' matched 0 cases; falling back to full agx_tests ==="
    agx_only_filtered=0
  fi
fi

mapfile -t test_names < <(python3 -c '
import json, sys
p = json.load(open(sys.argv[1]))
skip_full_agx = (sys.argv[2] == "1")
for name in p["tests"]:
    if skip_full_agx and name == "agx_tests":
        continue
    print(name)
' "$plan_json" "$agx_only_filtered")

if [[ "${#test_names[@]}" -gt 0 ]]; then
  jobs="${MESA_FAST_CHECK_JOBS:-$(nproc)}"
  meson test -C "$build_dir" --no-rebuild --maxfail 1 \
    --num-processes "$jobs" --timeout-multiplier 3 --print-errorlogs \
    "${test_names[@]}"
elif [[ "$ran_filtered_agx" -eq 0 ]]; then
  echo "fast-check: error: planned run executed 0 tests" >&2
  exit 1
fi

if command -v ccache >/dev/null 2>&1; then
  ccache --show-stats
fi
