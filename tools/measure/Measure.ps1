# SPDX-License-Identifier: GPL-3.0-or-later
# How long the generated frames take this machine's graphics card on each of the mod's network paths, and how far they are from the real picture.
# Everything goes into XeMFG-Measure.txt beside this script, and what the mod keeps for the next time into the folder data.
#
#   Measure.ps1 [-Size 2560x1440] [-Seconds 8] [-Frames 1] [-Xess <libxess_fg.dll>] [-Only 0,4]
#
# -Only: these network paths alone, by the numbers of NetworkPath below
#
# The paths go there and back again (A B C D D C B A), so a card that gets warm or lowers its clock does so to all of them.
param([string]$Size = "2560x1440", [double]$Seconds = 8, [int]$Frames = 1, [string]$Xess = "", [string]$Only = "")
$ErrorActionPreference = "Stop"
$here = $PSScriptRoot
$dll = Join-Path $here "dlssg_to_xefg_intel_is_better.dll"
$report = Join-Path $here "XeMFG-Measure.txt"
$env:LOCALAPPDATA = (New-Item -ItemType Directory -Force (Join-Path $here "data")).FullName # not the one of the games
$lines = [Collections.Generic.List[string]]::new()
function Say([string]$text) { Write-Host $text; $lines.Add($text); Set-Content $report $lines -Encoding utf8 }

if ($Xess) { Copy-Item $Xess (Join-Path $here "libxess_fg.dll") -Force }
if (-not (Test-Path (Join-Path $here "libxess_fg.dll"))) {
  Write-Host "libxess_fg.dll isn't here. Copy it from the game's folder or OptiScaler's into this one: $here"
  exit 2
}

# HudTierMode 5: no work on the interface. The rest is as it comes
$alone = "-set", "HudTierMode=5"
$paths = @(
  @{ number = 0; name = "XMX Port (XeFG's own shaders)"; says = "XMX Port" },
  @{ number = 2; name = "Fallback (DP4a)"; says = "Fallback" },
  @{ number = 5; name = "DP4A Performance"; says = "DP4A Performance" },
  @{ number = 4; name = "WMMA"; says = "WMMA" })
if ($Only) { $paths = @($paths | Where-Object { "$($_.number)" -in $Only.Split(",") }) }

function Run([string[]]$arguments) {
  Get-ChildItem $here -Recurse -File | Where-Object Name -match "latch|\.log$|\.session$" | Remove-Item
  $out = @(& (Join-Path $here "end_to_end.exe") $dll -card @arguments | ForEach-Object { "$_" })
  @{ code = $LASTEXITCODE; out = $out }
}
function Lines($out, [string]$pattern) { $out | ForEach-Object { $_.Trim() } | Where-Object { $_ -match $pattern } | ForEach-Object { $_ -replace "^menu: ", "" } }

Say "XeMFG measure, $(Get-Date -Format 'yyyy-MM-dd HH:mm'), $Size, $Frames generated, $Seconds s a run"
Say "Windows $([Environment]::OSVersion.Version), mod $((Get-FileHash $dll).Hash.Substring(0, 12)), libxess_fg.dll $((Get-FileHash (Join-Path $here 'libxess_fg.dll')).Hash.Substring(0, 12))"

$order = @(0..($paths.Count - 1)) + @(($paths.Count - 1)..0)
$said = $false
foreach ($i in $order) {
  $p = $paths[$i]
  Write-Host "... $($p.name)"
  $r = Run ($alone + ("-set", "NetworkPath=$($p.number)", "-size", $Size, "-frames", "$Frames", "-time", "$Seconds"))
  if (-not $said) { Lines $r.out "^card: |^no graphics card" | Select-Object -Last 1 | ForEach-Object { Say $_ }; $said = $true }
  $time = $r.out | Select-String "^time: ([\d.]+) ms" | Select-Object -First 1
  # Where the card can't run a path the mod takes another one, and it would be that one's time
  $runs = $r.out | Select-String "^\s*menu: XeFG .*Path: (.+?)\s*$" | Select-Object -First 1
  if ($runs -and -not $runs.Matches[0].Groups[1].Value.StartsWith($p.says)) { $p.not = "this card runs $($runs.Matches[0].Groups[1].Value) in its place" }
  elseif ($r.code -eq 0 -and $time) { $p.ms = @($p.ms) + [double]::Parse($time.Matches[0].Groups[1].Value, [Globalization.CultureInfo]::InvariantCulture) | Where-Object { $_ }; $p.line = "$time" }
  else { $p.failed = "exit code 0x{0:x8}" -f $r.code; $p.last = $r.out | Select-Object -Last 3 }
  $p.menu = Lines $r.out "backend|Coop matrix|Tensor cores|^menu: XeFG .*Path: "
}

Say ""
Say "How long one generated frame takes the GPU (the middle one of all, each path twice)"
$base = if ($paths[0].ms) { ($paths[0].ms | Measure-Object -Average).Average } else { 0 }
foreach ($p in $paths) {
  if ($p.failed) { Say ("  {0,-30} failed: {1}" -f $p.name, $p.failed); $p.last | ForEach-Object { Say "      $_" }; continue }
  if ($p.not) { Say ("  {0,-30} not run: {1}" -f $p.name, $p.not); continue }
  $m = ($p.ms | Measure-Object -Average).Average
  $share = if ($base) { "{0,6:+0.0;-0.0} %" -f (($m / $base - 1) * 100) } else { "" }
  Say ("  {0,-30} {1,7:0.000} ms {2}   runs: {3}" -f $p.name, $m, $share, (($p.ms | ForEach-Object { "{0:0.000}" -f $_ }) -join ", "))
  if (($p.ms | Measure-Object -Maximum).Maximum -gt 1.15 * ($p.ms | Measure-Object -Minimum).Minimum) { Say "      the two are more than 15 % apart: something else used the card, or its clock changed" }
  $p.menu | Select-Object -First 4 | ForEach-Object { Say "      $_" }
}

Say ""
Say "How far the frames are from the real picture, at 640x360, in levels of 1023"
foreach ($p in $paths) {
  if ($p.failed -or $p.not) { continue }
  $r = Run ($alone + ("-set", "NetworkPath=$($p.number)", "-before", "2"))
  $far = Lines $r.out "^from the real picture"
  if ($r.code -eq 0 -and $far) { Say ("  {0,-30} {1}" -f $p.name, ($far -replace "from the real picture: ", "" -replace " \(\d+ game frames.*", "")) }
  else { Say ("  {0,-30} failed: exit code 0x{1:x8}" -f $p.name, $r.code); $r.out | Select-Object -Last 3 | ForEach-Object { Say "      $_" } }
}
Write-Host ""
Write-Host "It's all in $report"
if ($paths | Where-Object { $_.failed }) { exit 1 }
exit 0
