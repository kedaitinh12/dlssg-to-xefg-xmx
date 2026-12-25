# SPDX-License-Identifier: MIT
# Compiles Phase 0 SM 6.10 LinAlg (Wave32 & Wave64) and AMD AGS Extension (cooperative LDS, cs_6_6,
# RDNA 4 & RDNA 3) shaders for 3452733 (Flow) and 3ed03daf (UpSkip), plus both layout self-tests.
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

    # AMD AGS Extension RDNA 4 (cooperative LDS, cs_6_6, no Agility SDK 1.621 needed)
    $amdFile = Join-Path $OutDir "$($l.Name)_amd_ext.dxil"
    $amdArgs = @(
        "-T", "cs_6_6", "-E", "main", "-O3",
        "-DLAYER_FAMILY=$($l.Family)", "-DLAYER_IN=$($l.In)", "-DLAYER_OUT=$($l.Out)",
        "-DLAYER_TILE_H=$($l.TileH)", "-DLAYER_ZSPLIT=$($l.ZSplit)",
        "-DLAYER_ACC_BITS=$($l.AccBits)", "-DLAYER_NT=$($l.Nt)",
        $amdExtShader, "-Fo", $amdFile
    )
    Write-Host "[dxc] Compiling AMD AGS Ext RDNA4 $($l.Name) Wave32 -> $amdFile"
    & $DxcPath @amdArgs
    if ($LASTEXITCODE -ne 0) { throw "DXC failed for $($l.Name) AMD AGS Ext RDNA4 (exit $LASTEXITCODE)" }

    # AMD AGS Extension RDNA 3 (16 K-bytes/lane, cooperative LDS, cs_6_6)
    $amdRdna3File = Join-Path $OutDir "$($l.Name)_amd_ext_rdna3.dxil"
    $amdRdna3Args = $amdArgs[0..($amdArgs.Length - 4)] + @("-DAMD_EXT_RDNA3=1", $amdExtShader, "-Fo", $amdRdna3File)
    Write-Host "[dxc] Compiling AMD AGS Ext RDNA3 $($l.Name) Wave32 -> $amdRdna3File"
    & $DxcPath @amdRdna3Args
    if ($LASTEXITCODE -ne 0) { throw "DXC failed for $($l.Name) AMD AGS Ext RDNA3 (exit $LASTEXITCODE)" }

    # AMD AGS Extension RDNA 3 emulated on RDNA 4 (for cross-verifying RDNA 3 layout on RX 9000)
    $amdRdna3EmuFile = Join-Path $OutDir "$($l.Name)_amd_ext_rdna3_emu.dxil"
    $amdRdna3EmuArgs = $amdArgs[0..($amdArgs.Length - 4)] + @("-DAMD_EXT_RDNA3=1", "-DAMD_EXT_RDNA3_EMU=1", $amdExtShader, "-Fo", $amdRdna3EmuFile)
    Write-Host "[dxc] Compiling AMD AGS Ext RDNA3-EMU $($l.Name) Wave32 -> $amdRdna3EmuFile"
    & $DxcPath @amdRdna3EmuArgs
    if ($LASTEXITCODE -ne 0) { throw "DXC failed for $($l.Name) AMD AGS Ext RDNA3-EMU (exit $LASTEXITCODE)" }
}

# Standalone AMD AGS WMMA register-layout self-test shaders (RDNA 4 + RDNA 3 + RDNA 3 EMU)
$selfTestFile = Join-Path $OutDir "xefg_amd_ext_selftest.dxil"
Write-Host "[dxc] Compiling AMD AGS Ext RDNA4 self-test -> $selfTestFile"
& $DxcPath "-T" "cs_6_6" "-E" "main" "-O3" $amdSelfTestShader "-Fo" $selfTestFile
if ($LASTEXITCODE -ne 0) { throw "DXC failed for xefg_amd_ext_selftest (exit $LASTEXITCODE)" }

$selfTestRdna3File = Join-Path $OutDir "xefg_amd_ext_selftest_rdna3.dxil"
Write-Host "[dxc] Compiling AMD AGS Ext RDNA3 self-test -> $selfTestRdna3File"
& $DxcPath "-T" "cs_6_6" "-E" "main" "-O3" "-DAMD_EXT_RDNA3=1" $amdSelfTestShader "-Fo" $selfTestRdna3File
if ($LASTEXITCODE -ne 0) { throw "DXC failed for xefg_amd_ext_selftest_rdna3 (exit $LASTEXITCODE)" }

$selfTestRdna3EmuFile = Join-Path $OutDir "xefg_amd_ext_selftest_rdna3_emu.dxil"
Write-Host "[dxc] Compiling AMD AGS Ext RDNA3-EMU self-test -> $selfTestRdna3EmuFile"
& $DxcPath "-T" "cs_6_6" "-E" "main" "-O3" "-DAMD_EXT_RDNA3=1" "-DAMD_EXT_RDNA3_EMU=1" $amdSelfTestShader "-Fo" $selfTestRdna3EmuFile
if ($LASTEXITCODE -ne 0) { throw "DXC failed for xefg_amd_ext_selftest_rdna3_emu (exit $LASTEXITCODE)" }

Write-Host "[ok] Compiled all 13 Phase 0 shaders (LinAlg w32/w64 + AMD AGS Ext RDNA4/RDNA3/RDNA3-EMU + self-tests) into $OutDir"
