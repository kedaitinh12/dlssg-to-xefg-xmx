# SPDX-License-Identifier: GPL-3.0-or-later
# What the mod's own ray reconstruction loads: its shaders (src/rr/KpuNet.hlsl and KpuFrame.hlsl) as .dxil files, and the weights of its network. Those are
# Intel's (Open Image Denoise 3.0, Apache-2.0), as vk_oidn has packed them. They aren't in the repository.
#   -Output  the folder for them
#   -Dxc     DXC 1.10.2611 or newer
param([Parameter(Mandatory)][string]$Output, [Parameter(Mandatory)][string]$Dxc)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$source = Join-Path $PSScriptRoot "..\src\rr"
New-Item -ItemType Directory -Force $Output | Out-Null

$jobs = @()
$kernels = [ordered]@{ conv = @("0"); mlp96pool = "1", "POOL", "CHANNELS=96"; mlp128pool = "1", "POOL", "CHANNELS=128"; mlp96 = "1", "CHANNELS=96"; mlp128 = "1", "CHANNELS=128"
  last = "2", "CHANNELS=128"; head = @("3"); add = @("4") }
foreach ($wave in "", "32", "64") {
  foreach ($name in $kernels.Keys) {
    $defines = @("KERNEL=" + $kernels[$name][0]) + ($kernels[$name] | Select-Object -Skip 1) + $(if ($wave) { "WAVE=$wave" })
    $jobs += [pscustomobject]@{ Name = $name + $(if ($wave) { "_$wave" }); File = "KpuNet.hlsl"; Target = $(if ($wave) { "cs_6_6" } else { "cs_6_4" }); Defines = $defines }
  }
}
$jobs += [pscustomobject]@{ Name = "around"; File = "KpuNet.hlsl"; Target = "cs_6_4"; Defines = @("KERNEL=5") }
$stages = [ordered]@{ bins = @("0"); expose = @("1"); guide = @("2"); embed = @("3"); color = @("4"); shrink = @("5"); coarsest = @("6"); blend = "6", "BLEND"; output = "6", "BLEND", "OUTPUT"
  take = @("7"); plain = @("8") }
foreach ($name in $stages.Keys) {
  $jobs += [pscustomobject]@{ Name = $name; File = "KpuFrame.hlsl"; Target = "cs_6_0"; Defines = @("STAGE=" + $stages[$name][0]) + ($stages[$name] | Select-Object -Skip 1) }
}
foreach ($job in $jobs) {
  $arguments = @("-nologo", "-T", $job.Target, "-E", "main", "-O3", "-HV", "2021", "-WX") + ($job.Defines | Where-Object { $_ } | ForEach-Object { "-D", $_ })
  & $Dxc @arguments -Fo (Join-Path $Output "$($job.Name).dxil") (Join-Path $source $job.File)
  if ($LASTEXITCODE -ne 0) { throw "$($job.Name) doesn't compile" }
}

$weights = Join-Path $Output "temporal.vkoidnw"
$hash = "04D286927109D9712413E4AAD5A9F0E276341A0069D142B1532CF030A2749BC1"
if (-not (Test-Path $weights) -or (Get-FileHash $weights).Hash -ne $hash) {
  Invoke-WebRequest -MaximumRetryCount 12 -RetryIntervalSec 15 "https://raw.githubusercontent.com/nvpro-samples/vk_oidn/v0.3.0/weights/rtvtdu_col_dsalb_nrm_rgh_z_mvzb.vkoidnw" -OutFile $weights
}
if ((Get-FileHash $weights).Hash -ne $hash) { throw "Unexpected hash of the weights" }
Copy-Item (Join-Path $PSScriptRoot "..\third_party\vk_oidn\*.txt") $Output -Force
Write-Host "$($jobs.Count) shaders and the weights, $([math]::Round((Get-ChildItem $Output | Measure-Object Length -Sum).Sum / 1MB, 1)) MB"
