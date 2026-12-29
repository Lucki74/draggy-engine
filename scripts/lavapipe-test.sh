#!/usr/bin/env bash
# Runs the tests of the whole-token graph with lavapipe, a Vulkan driver that computes on the CPU. They show whether the
# results are right and say nothing about speed. Needs the package mesa-vulkan-drivers. Arguments go to the tests, for
# example the name of one. PART=2/4 runs the second of four parts, so that several machines can share the tests.
set -euo pipefail
cd "$(dirname "$0")/.."
driver=$(find /usr/share/vulkan/icd.d -name 'lvp_icd*.json' | head -n 1)
[ -n "$driver" ] || { echo "lavapipe is not installed (package mesa-vulkan-drivers)" >&2; exit 1; }
# The loader sees no other driver, and the tests fail when the card has another name.
export VK_DRIVER_FILES="$driver" VK_ICD_FILENAMES="$driver" DRAGGY_TEST_GPU=llvmpipe
run=(cargo test --release -p infer-vulkan --lib --test graph --)
if [ -n "${PART:-}" ]; then
  part=${PART%/*} parts=${PART#*/}
  # Every test is in exactly one part, because the parts are dealt out from the list the test program prints itself.
  list=$("${run[@]}" --list | sed -n 's/: test$//p')
  # The slowest tests are dealt out first, so that they land in different parts.
  slow='head_shapes_and_output_weights
graph_matches_the_cpu_with_and_without_card_features
a_mix_of_weight_types_matches_the_cpu
small_passes_beside_kernels_for_nvidia_cards
linear::linear_attention_matches_the_cpu
gated::a_cut_leaves_no_trace_in_layers_of_both_kinds
small_passes_with_narrow_vectors'
  list=$(grep -Fxf <(echo "$list") <<<"$slow" || true; grep -vFxf <(echo "$slow") <<<"$list")
  mapfile -t mine < <(awk -v part="$part" -v parts="$parts" 'NR % parts == part % parts' <<<"$list")
  # Without a name, the test program would run everything or nothing.
  [ -n "${mine[0]:-}" ] || { echo "part $PART has no tests" >&2; exit 1; }
  set -- --exact "${mine[@]}" "$@"
fi
"${run[@]}" "$@"
