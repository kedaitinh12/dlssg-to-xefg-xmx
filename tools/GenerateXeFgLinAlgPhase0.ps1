# SPDX-License-Identifier: MIT
# Compiles Phase 0 SM 6.10 LinAlg shaders (3452733 Flow + 3ed03daf UpSkip) in both Wave32 and Wave64
# variants using DXC 1.10.2611+ (-T cs_6_10) for bit-exact verification and RDNA 4 A/B benchmarking.
param(
    [Parameter(Mandatory = $true)]
    [string]$DxcPath,
    [Parameter(Mandatory = $true)]
    [string]$HlslIncludeDir,
    [string]$OutDir = "build/linalg_phase0"
)

$ErrorActionPreference = "Stop"
$shader = Join-Path $PSScriptRoot "..\src\MfgPort\Wmma\xefg_linalg_phase0.hlsl"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$layers = @(
    @{ Name = "3452733";  Family = 2; In = 14; Out = 8; Relu = 0; TileH = 8;  ZSplit = 7; AccBits = 19; Nt = 4 },
    @{ Name = "3ed03daf"; Family = 1; In = 1;  Out = 1; Relu = 1; TileH = 16; ZSplit = 1; AccBits = 16; Nt = 4 }
)

foreach ($l in $layers) {
    foreach ($ws in @(32, 64)) {
        $outFile = Join-Path $OutDir "$($l.Name)_w$($ws).dxil"
        $args = @(
            "-T", "cs_6_10",
            "-E", "main",
            "-O3",
            "-I", $HlslIncludeDir,
            "-DLAYER_FAMILY=$($l.Family)",
            "-DLAYER_IN=$($l.In)",
            "-DLAYER_OUT=$($l.Out)",
            "-DLAYER_RELU=$($l.Relu)",
            "-DLAYER_TILE_H=$($l.TileH)",
            "-DLAYER_ZSPLIT=$($l.ZSplit)",
            "-DLAYER_ACC_BITS=$($l.AccBits)",
            "-DLAYER_NT=$($l.Nt)",
            "-DWAVE_SIZE=$ws",
            $shader,
            "-Fo", $outFile
        )
        Write-Host "[dxc] Compiling $($l.Name) Wave$ws -> $outFile"
        & $DxcPath @args
        if ($LASTEXITCODE -ne 0) {
            throw "DXC failed for $($l.Name) Wave$ws (exit $LASTEXITCODE)"
        }
    }
}

Write-Host "[ok] Compiled all 4 Phase 0 LinAlg shaders (3452733 & 3ed03daf, Wave32 + Wave64) into $OutDir"
