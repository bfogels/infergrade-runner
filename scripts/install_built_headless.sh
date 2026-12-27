#!/usr/bin/env bash
# Install a headless Runner package that was built here and not released, with the release's own install.sh.
#
#   cargo build --locked --release -p infergrade-runner-cli
#   python3 scripts/package_headless_runner.py --cli target/release/infergrade-runner --output output/headless
#   bash scripts/install_built_headless.sh output/headless
#
# For trying a branch on a machine before a release of it exists. Nothing about how install.sh checks what it
# installs changes: it still asks for SHA256SUMS and the archive at their release addresses and compares the
# archive's SHA-256. Only the answer comes from the folder named here, through a stand-in for curl that hands over
# those two files and sends every other request to the real curl. The release workflow's own check of a built
# package, scripts/smoke_headless_installer.py, installs it the same way.
#
# Where it is installed is install.sh's choice: INFERGRADE_INSTALL_DIR and INFERGRADE_BIN_DIR, or ~/.local.
set -Eeuo pipefail
if [ "$#" -ne 1 ] || [ ! -d "$1" ]; then
  echo 'usage: install_built_headless.sh <folder that scripts/package_headless_runner.py wrote>' >&2
  exit 2
fi
bundle="$(cd "$1" && pwd)"
shopt -s nullglob
archives=("$bundle"/infergrade-runner-*-linux-x86_64.tar.gz)
shopt -u nullglob
if [ "${#archives[@]}" -ne 1 ]; then
  echo "Expected exactly one infergrade-runner-<version>-linux-x86_64.tar.gz in $bundle." >&2
  exit 2
fi
archive="${archives[0]##*/}"
version="${archive#infergrade-runner-}"
version="${version%-linux-x86_64.tar.gz}"
for name in install.sh SHA256SUMS.headless; do
  if [ ! -f "$bundle/$name" ]; then
    echo "$bundle has no $name, so it is not a folder that package_headless_runner.py wrote." >&2
    exit 2
  fi
done
# The packer recorded the SHA-256 of the archive and of install.sh. Both have to be the files it wrote.
for name in "$archive" install.sh; do
  recorded="$(awk -v name="$name" '$2 == name || $2 == "*" name { print $1 }' "$bundle/SHA256SUMS.headless")"
  if [ -z "$recorded" ] || [ "$recorded" != "$(sha256sum "$bundle/$name" | cut -d ' ' -f 1)" ]; then
    echo "$name is not the file whose SHA-256 the packer recorded in SHA256SUMS.headless. Nothing was installed." >&2
    exit 1
  fi
done
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
mkdir "$work/release" "$work/tools"
cp "$bundle/SHA256SUMS.headless" "$work/release/SHA256SUMS"
ln -s "$bundle/$archive" "$work/release/$archive"
{
  printf '#!/bin/sh\n'
  printf '# Stands in for curl while install.sh runs. See scripts/install_built_headless.sh.\n'
  printf 'release=%q\narchive=%q\nfrom=%q\nelsewhere=%q\n' "$work/release" "$archive" \
    "https://github.com/bfogels/infergrade-runner/releases/download/v$version/" "$PATH"
  cat <<'SHIM'
url=; out=; previous=
for word in "$@"; do
  if [ "$previous" = -o ]; then out="$word"; fi
  case "$word" in "$from"*) url="$word" ;; esac
  previous="$word"
done
name="${url#"$from"}"
if [ -n "$out" ] && { [ "$name" = SHA256SUMS ] || [ "$name" = "$archive" ]; }; then
  exec cp "$release/$name" "$out"
fi
real="$(PATH="$elsewhere" command -v curl)" || { echo 'curl is not installed' >&2; exit 127; }
exec "$real" "$@"
SHIM
} > "$work/tools/curl"
chmod 755 "$work/tools/curl"
echo "Installing InferGrade $version from $bundle with its own install.sh. Not a release."
PATH="$work/tools:$PATH" INFERGRADE_VERSION="$version" bash "$bundle/install.sh"
