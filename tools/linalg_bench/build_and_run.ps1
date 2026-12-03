# SPDX-License-Identifier: MIT
#
# Compiles the 17 XeFG layer micro-benchmark shaders (SM 6.10 LinAlg + SM 6.6 Dot4)
# and builds xefg_linalg_bench.exe via MSVC cl.exe.
#
# Usage:
#   .\build_and_run.ps1 -DxcDir C:\tools\dxc-1.10.2611 [-AgilityIncludeDir C:\agility\build\native\include] [-Run] [-Res 1440p]

param(
    [string]$DxcDir = "",
    [string]$AgilityDir = ".\D3D12",
    [string]$AgilityIncludeDir = "",
    [string]$Res = "1440p",
    [int]$Iters = 100,
    [switch]$Run
)

$ErrorActionPreference = "Stop"

function Resolve-Dxc {
    param([string]$Dir)
    if ($Dir) {
        $cand = Join-Path $Dir "bin\x64\dxc.exe"
        if (Test-Path $cand) { return $cand }
        $cand2 = Join-Path $Dir "dxc.exe"
        if (Test-Path $cand2) { return $cand2 }
        $found = Get-ChildItem -Path $Dir -Recurse -Filter "dxc.exe" -ErrorAction SilentlyContinue |
            Where-Object { $_.FullName -match "x64" } | Select-Object -First 1
        if ($found) { return $found.FullName }
    }
    $cmd = Get-Command dxc.exe -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    throw "dxc.exe not found. Pass -DxcDir pointing to DXC 1.10.2611+ release folder."
}

$dxc = Resolve-Dxc -Dir $DxcDir
$hlslInc = ""
if ($DxcDir) {
    $hdr = Get-ChildItem -Path $DxcDir -Recurse -Filter "linalg.h" -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($hdr) {
        # linalg.h lives under <inc>/dx/linalg.h
        $hlslInc = Split-Path (Split-Path $hdr.FullName -Parent) -Parent
    }
}
if (-not $hlslInc) {
    $dxcRoot = Split-Path (Split-Path (Split-Path $dxc -Parent) -Parent) -Parent
    $candInc = Join-Path $dxcRoot "include\hlsl"
    if (Test-Path (Join-Path $candInc "dx\linalg.h")) { $hlslInc = $candInc }
}

Write-Host "Using DXC: $dxc"
if ($hlslInc) { Write-Host "Using HLSL include: $hlslInc" }
& $dxc --version

$kernels = @(
    @{ Name="L_aa016078";     Family=0; In=1;  Out=1;  Pool=1; TileH=16; ZSplit=1; Programs=@("aa016078") },
    @{ Name="L_198d6bf8";     Family=0; In=1;  Out=2;  Pool=1; TileH=8;  ZSplit=1; Programs=@("198d6bf8") },
    @{ Name="L_dcd8becf";     Family=0; In=2;  Out=4;  Pool=1; TileH=16; ZSplit=2; Programs=@("dcd8becf") },
    @{ Name="L_efbe3788";     Family=0; In=4;  Out=8;  Pool=1; TileH=8;  ZSplit=4; Programs=@("efbe3788") },
    @{ Name="L_50f0c205";     Family=0; In=8;  Out=4;  Pool=0; TileH=4;  ZSplit=4; Programs=@("50f0c205") },
    @{ Name="L_a3c3caa1";     Family=0; In=4;  Out=2;  Pool=0; TileH=8;  ZSplit=1; Programs=@("a3c3caa1") },
    @{ Name="L_9481d452";     Family=0; In=1;  Out=1;  Pool=0; TileH=16; ZSplit=1; Programs=@("9481d452") },
    @{ Name="L_06e97933";     Family=0; In=2;  Out=1;  Pool=0; TileH=16; ZSplit=1; Programs=@("06e97933") },
    @{ Name="L_3ed03daf";     Family=1; In=1;  Out=1;  Pool=0; TileH=16; ZSplit=1; Programs=@("3ed03daf") },
    @{ Name="L_748b0baf";     Family=1; In=4;  Out=4;  Pool=0; TileH=8;  ZSplit=1; Programs=@("748b0baf") },
    @{ Name="L_cb391582";     Family=1; In=2;  Out=2;  Pool=0; TileH=16; ZSplit=1; Programs=@("cb391582") },
    @{ Name="L_fc1b8a04";     Family=2; In=14; Out=8;  Pool=0; TileH=8;  ZSplit=7; Programs=@("fc1b8a04") },
    @{ Name="L_3459485";      Family=2; In=14; Out=8;  Pool=0; TileH=8;  ZSplit=7; Programs=@("3459485") },
    @{ Name="L_3452733";      Family=2; In=14; Out=8;  Pool=0; TileH=8;  ZSplit=7; Programs=@("3452733") },
    @{ Name="L_flow16_acc17"; Family=2; In=4;  Out=16; Pool=0; TileH=8;  ZSplit=2; Programs=@("55e5d6b9", "34517926") },
    @{ Name="L_3453044";      Family=2; In=4;  Out=16; Pool=0; TileH=8;  ZSplit=2; Programs=@("3453044") }
)

New-Item -ItemType Directory -Path "shaders\dot4" -Force | Out-Null
New-Item -ItemType Directory -Path "shaders\linalg" -Force | Out-Null

foreach ($k in $kernels) {
    $localX = if (($k.Family -ne 2) -and ($k.TileH -ge 16)) { 256 } else { 128 }
    $defs = @(
        "-DLAYER_FAMILY=$($k.Family)",
        "-DLAYER_IN=$($k.In)",
        "-DLAYER_OUT=$($k.Out)",
        "-DLAYER_POOL=$($k.Pool)",
        "-DLAYER_TILE_H=$($k.TileH)",
        "-DLAYER_ZSPLIT=$($k.ZSplit)",
        "-DLOCAL_SIZE_X=$localX"
    )

    $dot4Out = "shaders\dot4\$($k.Name).dxil"
    & $dxc -nologo -T cs_6_6 -E main -O3 @defs -Fo $dot4Out xefg_dot4_bench.hlsl
    if ($LASTEXITCODE -ne 0) { throw "dxc cs_6_6 failed for $($k.Name)" }
    foreach ($p in $k.Programs) { Copy-Item $dot4Out "shaders\dot4\$p.dxil" -Force }

    $laOut = "shaders\linalg\$($k.Name).dxil"
    $incArgs = if ($hlslInc) { @("-I", $hlslInc) } else { @() }
    & $dxc -nologo @incArgs -T cs_6_10 -E main -O3 @defs -Fo $laOut xefg_linalg_bench.hlsl
    if ($LASTEXITCODE -ne 0) { throw "dxc cs_6_10 failed for $($k.Name). Ensure DXC 1.10.2611+ with <dx/linalg.h>." }
    foreach ($p in $k.Programs) { Copy-Item $laOut "shaders\linalg\$p.dxil" -Force }

    Write-Host ("ok   {0,-16} (wg={1}, dot4 + sm610-linalg)" -f $k.Name, $localX)
}

Write-Host "Building xefg_linalg_bench.exe..."
$clArgs = @("/nologo", "/std:c++20", "/O2", "/EHsc", "/W4")
if ($AgilityIncludeDir -and (Test-Path $AgilityIncludeDir)) {
    $clArgs += @("/I", $AgilityIncludeDir)
}
$clArgs += @("xefg_linalg_bench.cpp", "/link", "d3d12.lib", "dxgi.lib", "dxguid.lib")
& cl @clArgs
if ($LASTEXITCODE -ne 0) { throw "cl.exe build failed" }

if ($Run) {
    .\xefg_linalg_bench.exe --res $Res --iters $Iters --agility-dir $AgilityDir
}
