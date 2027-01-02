#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Get-files.bat for Linux: gets the files that XeMFG may not hand on itself, from NVIDIA's and Intel's own pages on GitHub, and puts them where they belong.
# In a terminal, in this folder:  bash Get-files.sh
# Or without the menu:            bash Get-files.sh streamline | dlss | xefg | all | remove | arc
#
# It checks every download by its SHA-256 and starts none of them. Both have the same list of what was downloaded, so each can delete what the other one got.
set -euo pipefail
export LC_ALL=C
edition='@EDITION@' # OptiScaler or Standalone: the package's maker puts it here. Or Linux, for games made for it
here=$(dirname "$(readlink -f "$0")")
mod='custom/XeMFG XMX/dlssg'
list=$here/Get-files.list.txt # what was downloaded, for "remove"

# NVIDIA's DLSS SDK 310.9.16 and Intel's XeSS SDK 3.0.2, each at one commit, so that they are always the same files
dlss=https://raw.githubusercontent.com/NVIDIA/DLSS/9981c6350dc58c0ce21f024fd65e31e851c31689
xess=https://raw.githubusercontent.com/intel/xess/8fe81bdbbaf00b3c1b733fd0d830c333dc84e6f0

say() { # <text> [a color's number]
  if [ -t 1 ] && [ -n "${2:-}" ]; then printf '\033[%sm%s\033[0m\n' "$2" "$1"; else printf '%s\n' "$1"; fi
}
fail() { say "It didn't work: $1" 31 >&2; exit 1; }
sum() { sha256sum < "$1" | cut -c1-64; }
get() { curl -fL --retry 2 --connect-timeout 30 -A XeMFG "$@"; }

# The list is Windows' way in both: \ in the paths, and its line ends
add_to_list() { printf '%s\r\n' "${1//\//\\}" >> "$list"; }
listed() { if [ -f "$list" ]; then tr -d '\r' < "$list" | tr '\\' / | sort -u; fi; }

# A file that somebody else has put there stays as it is
get_one() { # <address> <file, from here> <SHA-256, or nothing>
  local name to=$here/$2 mine='' is
  name=$(basename "$2")
  if listed | grep -qxF "$2"; then mine=1; fi
  if [ -e "$to" ]; then
    if [ -n "$3" ] && [ "$(sum "$to")" = "$3" ]; then say "  $name is there already"; return; fi
    if [ -z "$mine" ]; then say "  There is a $name already, another version. It stays. Delete it first if you want this one"; return; fi
  fi
  say "  $name ..."
  mkdir -p "$(dirname "$to")"
  if ! get -sS -o "$to.part" "$1"; then rm -f "${to:?}.part"; fail "$name can't be downloaded from $1"; fi
  is=$(sum "$to.part")
  if [ -n "$3" ] && [ "$is" != "$3" ]; then rm -f "${to:?}.part"; fail "$name isn't the file that it should be (SHA-256 $is). Nothing was changed."; fi
  mv -f "$to.part" "$to"
  if [ -z "$mine" ]; then add_to_list "$2"; fi
  say "  $name is there" 32
}

copy_one() { # <file of the package, from here> <where to>
  local name to=$here/$2
  name=$(basename "$2")
  [ -f "$here/$1" ] || fail "$1 isn't here. Copy it from the package first."
  if [ -e "$to" ]; then
    if cmp -s "$here/$1" "$to"; then say "  $name is there already"; else say "  There is a $name already, another version. It stays. Delete it first if you want this one"; fi
    return
  fi
  mkdir -p "$(dirname "$to")"
  cp "$here/$1" "$to"
  add_to_list "$2"
  say "  $name is there" 32
}

get_dlss() {
  say "NVIDIA DLSS 310.9.16, from github.com/NVIDIA/DLSS. By downloading it you accept NVIDIA's license, which is put beside it." 36
  local to=$mod
  if [ "$edition" = Standalone ]; then to=XeMFG-SR; fi
  get_one "$dlss/lib/Windows_x86_64/rel/nvngx_dlss.dll" "$to/nvngx_dlss.dll" d00b5b0ab29c3ca101b70c3a5ecb3a01b7ef33766a3383a28a18623083e6123e
  if [ "$edition" != Standalone ]; then get_one "$dlss/lib/Windows_x86_64/rel/nvngx_dlssd.dll" "$to/nvngx_dlssd.dll" b49435ae346f227feafe7bbe937d88277ea0ee7323975ec06488f377fdb46cee; fi
  get_one "$dlss/LICENSE.txt" XeMFG-Guide/licenses/NVIDIA-DLSS.txt ''
}

# For the matrix units of Intel's Arc graphics, in Vulkan games. The one for ray reconstruction (Intel-Arc/dlssd) needs a part of Intel's driver for Windows, so it stays where it is
get_arc() {
  say "For Intel Arc, in Vulkan games: NVIDIA DLSS 310.9.16, from github.com/NVIDIA/DLSS. By downloading it you accept NVIDIA's license, which is put beside it." 36
  copy_one Intel-Arc/dlss/nvngx.dll custom/Arc/dlss/nvngx.dll
  get_one "$dlss/lib/Windows_x86_64/rel/nvngx_dlss.dll" custom/Arc/dlss/nvngx_dlss.dll d00b5b0ab29c3ca101b70c3a5ecb3a01b7ef33766a3383a28a18623083e6123e
  get_one "$dlss/LICENSE.txt" XeMFG-Guide/licenses/NVIDIA-DLSS.txt ''
  say "  Not for games with Direct3D 11 or 12: choose another upscaler than Arc there"
}

get_xefg() {
  say "Intel XeFG 1.3.1, from github.com/intel/xess. By downloading it you accept Intel's license, which is put beside it." 36
  get_one "$xess/bin/libxess_fg.dll" libxess_fg.dll ec5e0c65e075570c6ede72618bb666d0be0c2e10b2ea9762c0fe8cb8e375ab27
  get_one "$xess/LICENSE.txt" XeMFG-Guide/licenses/Intel-XeFG.txt 784be42c39a4a4d03cf85d88e15e59d75828fca773ce45b8dbfffbd7eaf208df
}

# What is in a zip, and some of it into a folder, without the folders that it has there
zip_list() { if command -v unzip > /dev/null; then unzip -Z1 "$1"; else python3 -I -c 'import sys, zipfile; print("\n".join(zipfile.ZipFile(sys.argv[1]).namelist()))' "$1"; fi; }
zip_get() { # <zip> <folder> <names>...
  if command -v unzip > /dev/null; then unzip -q -o -j "$1" "${@:3}" -d "$2"; else
    python3 -I -c 'import os, sys, zipfile
z = zipfile.ZipFile(sys.argv[1])
for n in sys.argv[3:]:
    open(os.path.join(sys.argv[2], n.rsplit("/", 1)[-1]), "wb").write(z.read(n))' "$@"
  fi
}

# The newest release. GitHub's API also has the hash, but answers an address only so often an hour
get_streamline() {
  say "NVIDIA Streamline, the newest release of github.com/NVIDIA-RTX/Streamline, into the folder streamline" 36
  command -v unzip > /dev/null || command -v python3 > /dev/null || fail "it takes unzip or python3 to open Streamline's zip"
  local page=https://github.com/NVIDIA-RTX/Streamline/releases tag='' hash='' answer name file dlls=0
  local zip=$here/Get-files.streamline.zip.part
  local -a files
  if answer=$(get -sS https://api.github.com/repos/NVIDIA-RTX/Streamline/releases/latest 2> /dev/null); then
    # One asset after the other, each on a line
    answer=$(tr -d '\n\r' <<< "$answer" | sed 's/"browser_download_url"/&\n/g')
    tag=$(grep -oE '^ *: *"[^"]*/streamline-sdk-v[0-9.]+\.zip"' <<< "$answer" | head -n 1 | sed -E 's/.*streamline-sdk-(v[0-9.]+)\.zip"/\1/' || true)
    if [ -n "$tag" ]; then hash=$(grep -E "\"name\" *: *\"streamline-sdk-$tag\.zip\"" <<< "$answer" | head -n 1 | grep -oE 'sha256:[0-9a-f]{64}' | tail -n 1 | cut -c8- || true); fi
  else
    say "  GitHub's API doesn't answer, so the page is asked"
  fi
  if [ -z "$tag" ]; then
    tag=$(curl -sS -o /dev/null -w '%{redirect_url}' -A XeMFG "$page/latest" || true)
    tag=${tag##*/}
  fi
  [[ $tag =~ ^v[0-9.]+$ ]] || fail "Streamline's newest release can't be found"
  name=streamline-sdk-$tag.zip
  say "  $name, nearly 300 MB ..."
  if ! get -sS -o "$zip" "$page/download/$tag/$name"; then rm -f "${zip:?}"; fail "$name can't be downloaded"; fi
  if [ -n "$hash" ] && [ "$(sum "$zip")" != "$hash" ]; then rm -f "${zip:?}"; fail "$name didn't arrive whole. Try again."; fi
  # Only the dlls for games, which are in bin/x64, and the licenses
  mapfile -t files < <(zip_list "$zip" | grep -iE '(^|/)bin/x64/[^/]+\.(dll|license\.txt)$|(^|/)bin/x64/[^/]*license[^/]*\.txt$|^[^/]*license[^/]*\.txt$' || true)
  if ! printf '%s\n' "${files[@]}" | grep -E '(^|/)sl\.interposer\.dll$' > /dev/null; then rm -f "${zip:?}"; fail "$name hasn't got its dlls where they used to be"; fi
  mkdir -p "$here/streamline"
  for file in "${files[@]}"; do # on the list first: if the disk is full in the middle, "remove" still knows them
    add_to_list "streamline/${file##*/}"
    if [[ $file == *.dll ]]; then dlls=$((dlls + 1)); fi
  done
  zip_get "$zip" "$here/streamline" "${files[@]}"
  rm -f "${zip:?}"
  say "  Streamline $tag: $dlls dlls are there" 32
}

# Only what is on the list, and nothing outside of this folder
remove_all() {
  if [ ! -f "$list" ]; then say 'Nothing was downloaded here.'; return; fi
  local line file
  while IFS= read -r line; do
    file=$(realpath -m -- "$here/$line")
    if [ -n "$line" ] && [[ $file == "$here"/* ]] && [ -f "$file" ]; then rm -f -- "${file:?}"; say "  deleted $line"; fi
  done < <(listed)
  rm -f "${list:?}"
  # The folders that were made for them, each only if it is empty now
  (cd "${here:?}" && find . -depth -type d -empty \( -path ./streamline -o -path ./custom/Arc/dlss -o -path ./custom/Arc/dlssd -o -path ./custom/Arc \) -delete)
}

case $edition in
  OptiScaler) choices=(streamline dlss xefg all remove arc) ;;
  Standalone) choices=(xefg dlss all remove) ;; # its file for an Arc needs Intel's driver for Windows
  Linux) choices=(xefg remove) ;;
  *) fail "this file isn't from a package" ;;
esac
says() {
  case $1 in
    streamline) echo 'NVIDIA Streamline    for games with DLSS Frame Generation by Streamline' ;;
    dlss) if [ "$edition" = Standalone ]; then echo 'NVIDIA DLSS          for super resolution by DLSS: RTX cards, and a Radeon with OpenSR'; else echo "NVIDIA DLSS          to change a game's DLSS, and for OpenRR"; fi ;;
    xefg) if [ "$edition" = OptiScaler ]; then echo 'Intel XeFG           only if libxess_fg.dll is missing beside OptiScaler'; else echo 'Intel XeFG           makes the frames. Take this one'; fi ;;
    all) echo 'All of the above' ;;
    arc) echo "Intel Arc            FSR 4 and DLSS on an Arc in Vulkan games, for OptiScaler's menu. Not for other cards" ;;
    remove) echo 'Delete what was downloaded here' ;;
  esac
}

for tool in curl sha256sum; do command -v "$tool" > /dev/null || fail "$tool is needed. Your distribution has it, in the package curl or coreutils"; done
ask=${1:-}
ask=${ask,,}
if [ -z "$ask" ]; then
  say "XeMFG, $edition edition: files of NVIDIA and Intel" 36
  echo
  for i in "${!choices[@]}"; do say "  [$((i + 1))] $(says "${choices[i]}")"; done
  echo
  read -rp 'Your choice, or Enter to leave: ' ask || true
  if [[ ! $ask =~ ^[1-9]$ ]] || [ "$ask" -gt ${#choices[@]} ]; then exit 0; fi
  ask=${choices[ask - 1]}
fi
if [[ " ${choices[*]} " != *" $ask "* ]]; then fail "there is no choice '$ask'. There are: ${choices[*]}"; fi
if [ "$ask" = remove ]; then remove_all; fi
if [ "$ask" = xefg ] || [ "$ask" = all ]; then get_xefg; fi
if [ "$ask" = dlss ] || [ "$ask" = all ]; then get_dlss; fi
if [ "$ask" = arc ]; then get_arc; fi
if [ "$ask" = streamline ] || { [ "$ask" = all ] && [ "$edition" = OptiScaler ]; }; then get_streamline; fi
say 'Done.' 32
