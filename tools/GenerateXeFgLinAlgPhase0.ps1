# SPDX-License-Identifier: MIT
# Compiles Phase 0 SM 6.10 LinAlg (Wave32, Wave64, and pipelined Wave32) and AMD AGS Extension
# (zero-LDS A/B, cs_6_6) shaders for 3452733 (Flow) and 3ed03daf (UpSkip).
param(
    [Parameter(Mandatory = $true)]
    [string]$DxcPath,
    [Parameter(Mandatory = $true)]
    [string]$HlslIncludeDir,
    [string]$OutDir = "build/linalg_phase0"
)

$ErrorActionPreference = "Stop"
$linalgShader = Join-Path $PSScriptRoot "..\src\MfgPort\Wmma\xefg_linalg_phase0.hlsl"
$amdExtShader = Join-Path $PSScriptRoot "..\src\MfgPort\Wmma\xefg_amd_ext_phase0.hlsl"
$amdSelfTestShader = Join-Path $PSScriptRoot "..\src\MfgPort\Wmma\xefg_amd_ext_selftest.hlsl"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$layers = @(
    @{ Name = "3452733";  Family = 2; In = 14; Out = 8; Relu = 0; TileH = 8;  ZSplit = 7; AccBits = 19; Nt = 4 },
    @{ Name = "3ed03daf"; Family = 1; In = 1;  Out = 1; Relu = 1; TileH = 16; ZSplit = 1; AccBits = 16; Nt = 4 }
)

foreach ($l in $layers) {
    foreach ($ws in @(32, 64)) {
        $outFile = Join-Path $OutDir "$($l.Name)_w$($ws).dxil"
        $args = @(
            "-T", "cs_6_10", "-E", "main", "-O3", "-I", $HlslIncludeDir,
            "-DLAYER_FAMILY=$($l.Family)", "-DLAYER_IN=$($l.In)", "-DLAYER_OUT=$($l.Out)",
            "-DLAYER_RELU=$($l.Relu)", "-DLAYER_TILE_H=$($l.TileH)", "-DLAYER_ZSPLIT=$($l.ZSplit)",
            "-DLAYER_ACC_BITS=$($l.AccBits)", "-DLAYER_NT=$($l.Nt)", "-DWAVE_SIZE=$ws",
            $linalgShader, "-Fo", $outFile
        )
        Write-Host "[dxc] Compiling LinAlg $($l.Name) Wave$ws -> $outFile"
        & $DxcPath @args
        if ($LASTEXITCODE -ne 0) { throw "DXC failed for $($l.Name) Wave$ws (exit $LASTEXITCODE)" }
    }

    # Wave32 pipelined A/B variant (wave-private LDS + GroupMemoryBarrier + macro prefetch)
    $pipeFile = Join-Path $OutDir "$($l.Name)_w32_pipe.dxil"
    $pipeArgs = @(
        "-T", "cs_6_10", "-E", "main", "-O3", "-I", $HlslIncludeDir,
        "-DLAYER_FAMILY=$($l.Family)", "-DLAYER_IN=$($l.In)", "-DLAYER_OUT=$($l.Out)",
        "-DLAYER_RELU=$($l.Relu)", "-DLAYER_TILE_H=$($l.TileH)", "-DLAYER_ZSPLIT=$($l.ZSplit)",
        "-DLAYER_ACC_BITS=$($l.AccBits)", "-DLAYER_NT=$($l.Nt)", "-DWAVE_SIZE=32", "-DLINALG_FAST_PIPE=1",
        $linalgShader, "-Fo", $pipeFile
    )
    Write-Host "[dxc] Compiling LinAlg $($l.Name) Wave32 pipelined -> $pipeFile"
    & $DxcPath @pipeArgs
    if ($LASTEXITCODE -ne 0) { throw "DXC failed for $($l.Name) Wave32 pipelined (exit $LASTEXITCODE)" }

    # AMD AGS Extension (zero-LDS A/B, cs_6_6, no Agility SDK 1.621 needed)
    $amdFile = Join-Path $OutDir "$($l.Name)_amd_ext.dxil"
    $amdArgs = @(
        "-T", "cs_6_6", "-E", "main", "-O3",
        "-DLAYER_FAMILY=$($l.Family)", "-DLAYER_IN=$($l.In)", "-DLAYER_OUT=$($l.Out)",
        "-DLAYER_TILE_H=$($l.TileH)", "-DLAYER_ZSPLIT=$($l.ZSplit)",
        "-DLAYER_ACC_BITS=$($l.AccBits)", "-DLAYER_NT=$($l.Nt)",
        $amdExtShader, "-Fo", $amdFile
    )
    Write-Host "[dxc] Compiling AMD AGS Ext $($l.Name) Wave32 -> $amdFile"
    & $DxcPath @amdArgs
    if ($LASTEXITCODE -ne 0) { throw "DXC failed for $($l.Name) AMD AGS Ext (exit $LASTEXITCODE)" }
}

# Standalone AMD AGS WMMA register-layout self-test shader (shared by Install() and Phase 0 harness)
$selfTestFile = Join-Path $OutDir "xefg_amd_ext_selftest.dxil"
Write-Host "[dxc] Compiling AMD AGS Ext self-test -> $selfTestFile"
& $DxcPath "-T" "cs_6_6" "-E" "main" "-O3" $amdSelfTestShader "-Fo" $selfTestFile
if ($LASTEXITCODE -ne 0) { throw "DXC failed for xefg_amd_ext_selftest (exit $LASTEXITCODE)" }

Write-Host "[ok] Compiled all 9 Phase 0 shaders (LinAlg w32/w64/w32_pipe + AMD AGS Ext + self-test) into $OutDir"
