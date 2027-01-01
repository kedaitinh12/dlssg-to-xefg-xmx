#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Gets the files of others that the packages have into a folder, and checks each by its SHA-256 (others.tsv). The source of what is under the GPL is among them: the
# license asks for it, and some of these projects have ended.
# Usage: fetch_others.sh <folder>
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
to=$1
mkdir -p "$to"

while read -r hash file url; do
  case "$hash" in "#"* | "") continue ;; esac
  if echo "$hash  $to/$file" | sha256sum -c --status 2>/dev/null; then echo "there: $file"; continue; fi
  curl -fsSL --retry 12 --retry-delay 15 --retry-all-errors -o "$to/$file" "$url"
  echo "$hash  $to/$file" | sha256sum -c -
done < "$here/others.tsv"

# name here, repository, tag, its commit, and what is only pictures and measurements there
while read -r name repo tag commit without; do
  if [ -f "$to/$name-source.zip" ]; then echo "there: $name-source.zip"; continue; fi
  work=$(mktemp -d)
  git clone -q -c advice.detachedHead=false --depth 1 --branch "$tag" "https://github.com/$repo" "$work/it"
  [ "$(git -C "$work/it" rev-parse HEAD)" = "$commit" ] || { echo "$repo: $tag isn't $commit any more"; exit 1; }
  git -C "$work/it" archive --format=zip --prefix="$name/" -o "$work/it.zip" HEAD . $without
  mv "$work/it.zip" "$to/$name-source.zip"
  ls -l "$to/$name-source.zip"
done <<'SOURCES'
openrr OpenNeuralRendering/OpenRR v0.2.4 73dcf0af9f04c38c8558870694c48c0499cd78fb
opensr OpenNeuralRendering/OpenSR v0.1.6 2258f200663f26ff769cd42d044af2fd8c3b83c8
fsr4-shader-performance-overrides zgauthier2000/fsr4-shader-performance-overrides dll-2026-11-22 e751c4b98a90979eab0e3b94d54946292d881201 :!docs/compare :!docs/img :!results
unity-upscaler-bridge cdozdil/UnityUpscalerBridge v0.5.2 fc632358c9330bfdc7d263fee73b0a4f1ad2d3cf
odd-dlss Oddalliance204/Odd-DLSS v1.2 6efad98b69f6fef0ad51db3481f3ee2ccf2f6e94
SOURCES
