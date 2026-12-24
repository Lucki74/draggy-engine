#!/usr/bin/env bash
# Runs the tests of the whole-token graph with lavapipe, a Vulkan driver that computes on the CPU. They show whether the
# results are right and say nothing about speed. Needs the package mesa-vulkan-drivers. Arguments go to the tests, for
# example the name of one.
set -euo pipefail
cd "$(dirname "$0")/.."
driver=$(find /usr/share/vulkan/icd.d -name 'lvp_icd*.json' | head -n 1)
[ -n "$driver" ] || { echo "lavapipe is not installed (package mesa-vulkan-drivers)" >&2; exit 1; }
# The loader sees no other driver, and the tests fail when the card has another name.
export VK_DRIVER_FILES="$driver" VK_ICD_FILENAMES="$driver" DRAGGY_TEST_GPU=llvmpipe
cargo test --release -p infer-vulkan --test graph -- "$@"
