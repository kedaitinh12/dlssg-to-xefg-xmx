#!/usr/bin/env bash
# Get-files.sh of the packages (tools/package) as a player starts it: what it gets is the file that it says, a player's own file stays, and "remove" takes away what it got and
# nothing else. What it is to do with a file of Get-files.bat's list, too. usage: get_files_test.sh <OptiScaler | Standalone | Linux> [without Streamline's 300 MB: small]
set -euo pipefail
edition=$1
repo=$(cd "$(dirname "$0")/../.." && pwd)
work=$(mktemp -d)
root="$work/a game's [folder], with & in it"
mod="custom/XeMFG XMX/dlssg"
mkdir -p "$root/$mod" "$root/Intel-Arc/dlss" "$root/Intel-Arc/dlssd"
sed "s/@EDITION@/$edition/" "$repo/tools/package/Get-files.sh" > "$root/Get-files.sh"
echo "the mod" > "$root/$mod/dlssg_to_xefg_intel_is_better.dll"
echo "the package's nvngx.dll" > "$root/Intel-Arc/dlss/nvngx.dll"
echo "outside" > "$work/outside.dll"

wrong() { echo "FAIL: $1"; exit 1; }
files() { (cd "$root" && find . -type f -printf '%P\n' | LC_ALL=C sort); }
ask() { # <exit code> <choice>
  local code=0
  echo "=== $2"
  (cd / && bash "$root/Get-files.sh" "$2") || code=$?
  [ "$code" = "$1" ] || wrong "$2: exit code $code"
}
before=$(files)
if [ "$edition" = OptiScaler ] && [ "${2:-}" = small ]; then ask 0 xefg; ask 0 dlss; else if [ "$edition" = Linux ]; then ask 0 xefg; else ask 0 all; fi; fi
new=$(comm -13 <(echo "$before") <(files))
echo "$new"
case $edition in
  OptiScaler) wanted=(libxess_fg.dll "$mod/nvngx_dlss.dll" "$mod/nvngx_dlssd.dll"); [ "${2:-}" = small ] || wanted+=(streamline/sl.interposer.dll streamline/sl.dlss_g.dll streamline/nvngx_dlssg.dll) ;;
  Standalone) wanted=(libxess_fg.dll XeMFG-SR/nvngx_dlss.dll) ;;
  *) wanted=(libxess_fg.dll) ;;
esac
for file in "${wanted[@]}"; do grep -qxF "$file" <<< "$new" || wrong "$file is missing"; done
while IFS= read -r file; do [[ $file != *.dll ]] || [ "$(head -c 2 "$root/$file")" = MZ ] || wrong "$file isn't a dll"; done <<< "$new"
if grep -F .part <<< "$new"; then wrong "something half is left"; fi
# Get-files.bat reads the same list
[ "$(grep -c $'^[^/]*\r$' "$root/Get-files.list.txt")" = "$(wc -l < "$root/Get-files.list.txt")" ] || wrong "the list isn't Windows' way"
ask 0 xefg # it is there already
[ "$new" = "$(comm -13 <(echo "$before") <(files))" ] || wrong "the second time changed something"
ask 1 nonsense
# A list that names something else than a file below this folder
printf '%s\r\n' '..\outside.dll' 'custom' '' "$work/outside.dll" >> "$root/Get-files.list.txt"
ask 0 remove
[ "$before" = "$(files)" ] || { files; wrong "remove leaves something, or takes too much"; }
[ -s "$work/outside.dll" ] || wrong "remove took a file of another folder"
ask 0 remove # nothing is there
# Another version that the player has put there
echo "the player's" > "$root/libxess_fg.dll"
ask 0 xefg
ask 0 remove
[ "$(cat "$root/libxess_fg.dll")" = "the player's" ] || wrong "the player's own libxess_fg.dll is gone"
# For an Arc: the package's file goes where OptiScaler looks, NVIDIA's beside it, and both go away again
before=$(files)
if [ "$edition" = OptiScaler ]; then
  ask 0 arc
  ask 0 arc
  [ "$(comm -13 <(echo "$before") <(files) | grep '\.dll$')" = "$(printf 'custom/Arc/dlss/nvngx.dll\ncustom/Arc/dlss/nvngx_dlss.dll')" ] || wrong "arc gets something else"
  cmp "$root/Intel-Arc/dlss/nvngx.dll" "$root/custom/Arc/dlss/nvngx.dll" || wrong "the package's file isn't what OptiScaler gets"
  ask 0 remove
  [ "$before" = "$(files)" ] || wrong "remove leaves something of arc's, or takes too much"
  [ ! -e "$root/custom/Arc" ] || wrong "remove leaves the folder custom/Arc"
else
  ask 1 arc
fi
# The menu: a number is a choice, and everything else leaves
for answer in '' 9 x; do (echo "$answer" | bash "$root/Get-files.sh" > /dev/null) || wrong "the menu with '$answer'"; done
[ "$before" = "$(files)" ] || wrong "the menu did something"
case $edition in Linux) number=1 ;; Standalone) number=1 ;; *) number=5 ;; esac
echo "$number" | bash "$root/Get-files.sh" | tail -n 1 | grep -qx 'Done.' || wrong "the menu's choice $number"
echo "PASS $edition"
