#!/usr/bin/env bash
# Runs clippy on every crate for Windows, from Linux. It finds what the compiler and clippy find in code that only Windows
# builds. It links and runs nothing. Needs the target once: rustup target add x86_64-pc-windows-msvc
#
# ring and SQLite compile C in their build scripts, which needs Microsoft's compiler. clippy never reads the result, so a
# stand-in that writes empty files is enough.
set -euo pipefail
cd "$(dirname "$0")/.."
tools="$(realpath -m "${CARGO_TARGET_DIR:-target}")/check-windows"
mkdir -p "$tools"
cat > "$tools/cl" <<'STAND_IN'
#!/usr/bin/env bash
for a; do
    [ "${prev-}" = -o ] && : > "$a"
    case $a in
        [-/]Fo*) : > "${a:3}" ;;
        [-/]out:* | [-/]OUT:*) : > "${a#*:}" ;;
    esac
    prev=$a
done
exit 0
STAND_IN
chmod +x "$tools/cl"
cp "$tools/cl" "$tools/lib"
export CC_x86_64_pc_windows_msvc="$tools/cl" CXX_x86_64_pc_windows_msvc="$tools/cl" AR_x86_64_pc_windows_msvc="$tools/lib"
cargo clippy --workspace --all-targets --target x86_64-pc-windows-msvc "$@" -- -D warnings
