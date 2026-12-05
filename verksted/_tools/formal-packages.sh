#!/usr/bin/env bash
# Usage: formal-packages.sh <worktree> [math|float]
# Links formal/<package>/.lake/packages of the worktree (default package: math) to the shared Lake packages of its manifest, or says what is missing.
# The shared directory is <LEAN_PACKAGES>/<first 16 hex digits of sha256 of formal/<package>/lake-manifest.json>/packages.
# Machine key LEAN_PACKAGES (override: RCSR_LEAN_PACKAGES). Never deletes a shared directory. No network.
# Writes: the symbolic link formal/<package>/.lake/packages; on first population, moves a real packages directory there.
# Prints: the link target on success.
# Exit: 0 linked; 1 a real local packages directory exists next to a shared one, or a file operation failed; 2 usage;
#       3 LEAN_PACKAGES is unset, or no shared and no local packages exist (the network commands are printed).
set -uo pipefail
LIB_NO_MACHINE=1 source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
case "${1:-}" in
  -h|--help) usage; exit 0 ;;
esac
[ $# -eq 1 ] || [ $# -eq 2 ] || { usage >&2; exit 2; }
W=$1
PKG=${2:-math}
case "$PKG" in
  math|float) ;;
  *) usage >&2; exit 2 ;;
esac
M=$W/formal/$PKG
[ -f "$M/lake-manifest.json" ] || { echo "formal-packages: $M/lake-manifest.json missing" >&2; exit 2; }

P=${RCSR_LEAN_PACKAGES:-}
[ -n "$P" ] || P=$(machine_key LEAN_PACKAGES 2> /dev/null) || {
  echo "formal-packages: machine key LEAN_PACKAGES is not set (the directory that holds shared Lake packages)" >&2
  exit 3
}
hash=$(sha256sum "$M/lake-manifest.json" | cut -c1-16)
shared=$P/$hash/packages
local_dir=$M/.lake/packages

if [ -d "$shared" ]; then
  if [ -d "$local_dir" ] && [ ! -L "$local_dir" ]; then
    echo "formal-packages: $local_dir is a real directory and $shared exists; remove the local one by hand" >&2
    exit 1
  fi
elif [ -d "$local_dir" ] && [ ! -L "$local_dir" ]; then
  mkdir -p "$P/$hash" && mv "$local_dir" "$shared" || { echo "formal-packages: cannot move $local_dir to $shared" >&2; exit 1; }
elif [ "$PKG" = math ]; then
  cat >&2 <<MSG
formal-packages: no packages for manifest $hash in $P and none in $M/.lake/packages. Run once, with network:
  cd formal/math
  lake update          # writes lake-manifest.json, clones the packages into .lake/packages
  lake exe cache get   # unpacks the prebuilt Mathlib objects (set MATHLIB_CACHE_DIR first)
then run this script again.
MSG
  exit 3
else
  mhash=$(sha256sum "$W/formal/math/lake-manifest.json" 2> /dev/null | cut -c1-16)
  rev=$(awk '/"rev":/ { gsub(/[",]/, "", $2); rev = $2 } /"name": "FloatLib"/ { print rev; exit }' "$M/lake-manifest.json")
  cat >&2 <<MSG
formal-packages: no packages for manifest $hash in $P and none in $M/.lake/packages. Run once, with network:
  mkdir -p formal/float/.lake
  cp -a $P/${mhash:-<hash of formal/math/lake-manifest.json>}/packages formal/float/.lake/packages
  git clone https://github.com/lean-dojo/FloatLib formal/float/.lake/packages/FloatLib
  git -C formal/float/.lake/packages/FloatLib checkout ${rev:-<FloatLib rev of formal/float/lake-manifest.json>}
then run this script again; the first lake build in formal/float builds the FloatLib objects into the shared directory.
MSG
  exit 3
fi
mkdir -p "$M/.lake" && ln -sfn "$shared" "$local_dir" || { echo "formal-packages: cannot link $local_dir" >&2; exit 1; }
echo "$shared"
