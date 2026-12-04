# SPDX-License-Identifier: MIT
#
# Compiles the full 17-layer native D3D12 hardware WMMA shader sets for XeFG:
#   1. AMD AGS Extension (zero-LDS A/B, cs_6_6, no Agility SDK 1.621 needed):
#        <Output>\amd_ext\<program>.dxil (17 files) + xefg_amd_ext_selftest.dxil + wmma_layers.tsv
#   2. DirectX SM 6.10 LinAlg (Agility SDK 1.621+, DXC 1.10.2611+):
#        <Output>\linalg\<program>.dxil (17 files) + wmma_layers.tsv
#
# Usage:
#   # Build AMD AGS 17/17 + self-test (works with standard DXC cs_6_6):
#   ./tools/GenerateXeFgNativeWmma17.ps1 -Output bin\Release\xefg_mfg_programs\wmma -DxcPath dxc.exe -Backend amd_ext
#
#   # Build both AMD AGS 17/17 and SM 6.10 LinAlg 17/17 (requires DXC 1.10.2611 + HlslIncludeDir):
#   ./tools/GenerateXeFgNativeWmma17.ps1 -Output bin\Release\xefg_mfg_programs\wmma -DxcPath dxc.exe -HlslIncludeDir dxc\inc\hlsl -Backend both

param(
    [Parameter(Mandatory = $true)]
    [string]$Output,

    [Parameter(Mandatory = $true)]
    [string]$DxcPath,

    [string]$HlslIncludeDir = "",

    [ValidateSet("amd_ext", "linalg", "both")]
    [string]$Backend = "amd_ext",

    [ValidateSet(32, 64)]
    [int]$LinAlgWaveSize = 32
)

$ErrorActionPreference = "Stop"

$amdExtSource   = Join-Path $PSScriptRoot "..\src\MfgPort\Wmma\xefg_amd_ext_layers.hlsl"
$selfTestSource = Join-Path $PSScriptRoot "..\src\MfgPort\Wmma\xefg_amd_ext_selftest.hlsl"
$linAlgSource   = Join-Path $PSScriptRoot "..\src\MfgPort\Wmma\xefg_linalg_layers.hlsl"

$kernels = @(
    @{ Name="L_aa016078";     Family=0; In=1;  Out=1;  Bias=1; Pool=1; Relu=1; TileH=16; ZSplit=1; AccBits=16; Nt=4; Programs=@("aa016078") },
    @{ Name="L_198d6bf8";     Family=0; In=1;  Out=2;  Bias=0; Pool=1; Relu=1; TileH=8;  ZSplit=1; AccBits=16; Nt=4; Programs=@("198d6bf8") },
    @{ Name="L_dcd8becf";     Family=0; In=2;  Out=4;  Bias=0; Pool=1; Relu=1; TileH=16; ZSplit=2; AccBits=16; Nt=4; Programs=@("dcd8becf") },
    @{ Name="L_efbe3788";     Family=0; In=4;  Out=8;  Bias=0; Pool=1; Relu=1; TileH=8;  ZSplit=4; AccBits=16; Nt=4; Programs=@("efbe3788") },
    @{ Name="L_50f0c205";     Family=0; In=8;  Out=4;  Bias=0; Pool=0; Relu=1; TileH=4;  ZSplit=4; AccBits=16; Nt=4; Programs=@("50f0c205") },
    @{ Name="L_a3c3caa1";     Family=0; In=4;  Out=2;  Bias=0; Pool=0; Relu=0; TileH=8;  ZSplit=1; AccBits=16; Nt=4; Programs=@("a3c3caa1") },
    @{ Name="L_9481d452";     Family=0; In=1;  Out=1;  Bias=0; Pool=0; Relu=0; TileH=16; ZSplit=1; AccBits=16; Nt=4; Programs=@("9481d452") },
    @{ Name="L_06e97933";     Family=0; In=2;  Out=1;  Bias=0; Pool=0; Relu=0; TileH=16; ZSplit=1; AccBits=16; Nt=4; Programs=@("06e97933") },
    @{ Name="L_3ed03daf";     Family=1; In=1;  Out=1;  Bias=0; Pool=0; Relu=1; TileH=16; ZSplit=1; AccBits=16; Nt=4; Programs=@("3ed03daf") },
    @{ Name="L_748b0baf";     Family=1; In=4;  Out=4;  Bias=0; Pool=0; Relu=1; TileH=8;  ZSplit=1; AccBits=16; Nt=4; Programs=@("748b0baf") },
    @{ Name="L_cb391582";     Family=1; In=2;  Out=2;  Bias=0; Pool=0; Relu=1; TileH=16; ZSplit=1; AccBits=16; Nt=4; Programs=@("cb391582") },
    @{ Name="L_fc1b8a04";     Family=2; In=14; Out=8;  Bias=0; Pool=0; Relu=0; TileH=8;  ZSplit=7; AccBits=16; Nt=4; Programs=@("fc1b8a04") },
    @{ Name="L_3459485";      Family=2; In=14; Out=8;  Bias=0; Pool=0; Relu=0; TileH=8;  ZSplit=7; AccBits=18; Nt=4; Programs=@("3459485") },
    @{ Name="L_3452733";      Family=2; In=14; Out=8;  Bias=0; Pool=0; Relu=0; TileH=8;  ZSplit=7; AccBits=19; Nt=4; Programs=@("3452733") },
    @{ Name="L_flow16_acc17"; Family=2; In=4;  Out=16; Bias=0; Pool=0; Relu=0; TileH=8;  ZSplit=2; AccBits=17; Nt=4; Programs=@("55e5d6b9", "34517926") },
    @{ Name="L_3453044";      Family=2; In=4;  Out=16; Bias=0; Pool=0; Relu=0; TileH=8;  ZSplit=2; AccBits=18; Nt=4; Programs=@("3453044") }
)

function Build-NativeSet {
    param(
        [string]$OutDir,
        [string]$Label,
        [string]$SourcePath,
        [string]$Profile,
        [string[]]$ExtraArgs
    )
    New-Item -ItemType Directory -Path $OutDir -Force | Out-Null
    $tsvLines = @("program`tkernel`tfamily`tin`tout`ttile_h`tgrid_z`tbytes`tsha256")
    foreach ($k in $kernels) {
        $kernelOut = Join-Path $OutDir "$($k.Name).dxil"
        $argsList = @(
            "-T", $Profile, "-E", "main", "-O3",
            "-DLAYER_FAMILY=$($k.Family)",
            "-DLAYER_IN=$($k.In)",
            "-DLAYER_OUT=$($k.Out)",
            "-DLAYER_BIAS=$($k.Bias)",
            "-DLAYER_POOL=$($k.Pool)",
            "-DLAYER_RELU=$($k.Relu)",
            "-DLAYER_TILE_H=$($k.TileH)",
            "-DLAYER_ZSPLIT=$($k.ZSplit)",
            "-DLAYER_ACC_BITS=$($k.AccBits)",
            "-DLAYER_NT=$($k.Nt)"
        ) + $ExtraArgs + @("-Fo", $kernelOut, $SourcePath)

        & $DxcPath @argsList
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path $kernelOut)) {
            throw "dxc.exe failed compiling [$Label] $($k.Name) (exit code $LASTEXITCODE)"
        }

        $bytes = (Get-Item $kernelOut).Length
        $hash  = (Get-FileHash -Path $kernelOut -Algorithm SHA256).Hash.ToLowerInvariant()
        foreach ($prog in $k.Programs) {
            $progOut = Join-Path $OutDir "$prog.dxil"
            Copy-Item -Path $kernelOut -Destination $progOut -Force
            $tsvLines += "$prog`t$($k.Name)`t$($k.Family)`t$($k.In)`t$($k.Out)`t$($k.TileH)`t$($k.ZSplit)`t$bytes`t$hash"
        }
        Write-Host ("ok   [{0}] {1,-18} ({2} bytes, sha256={3}...)" -f $Label, "$($k.Name).dxil", $bytes, $hash.Substring(0, 12))
    }
    Set-Content -Path (Join-Path $OutDir "wmma_layers.tsv") -Value ($tsvLines -join "`n") -Encoding UTF8
    Write-Host "Built 16 unique kernels (17/17 layer overrides) [$Label] into $OutDir"
}

if ($Backend -eq "amd_ext" -or $Backend -eq "both") {
    $amdDir = Join-Path $Output "amd_ext"
    Build-NativeSet -OutDir $amdDir -Label "amd-ext" -SourcePath $amdExtSource -Profile "cs_6_6" -ExtraArgs @()

    $selfTestOut = Join-Path $amdDir "xefg_amd_ext_selftest.dxil"
    & $DxcPath "-T" "cs_6_6" "-E" "main" "-O3" "-Fo" $selfTestOut $selfTestSource
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $selfTestOut)) {
        throw "dxc.exe failed compiling xefg_amd_ext_selftest.dxil (exit code $LASTEXITCODE)"
    }
    Write-Host "ok   [amd-ext] xefg_amd_ext_selftest.dxil ($((Get-Item $selfTestOut).Length) bytes)"
}

if ($Backend -eq "linalg" -or $Backend -eq "both") {
    if (-not $HlslIncludeDir) {
        throw "-HlslIncludeDir (DXC 1.10 inc/hlsl containing dx/linalg.h) is required for -Backend linalg|both"
    }
    $linDir = Join-Path $Output "linalg"
    Build-NativeSet -OutDir $linDir -Label "linalg-w$LinAlgWaveSize" -SourcePath $linAlgSource -Profile "cs_6_10" -ExtraArgs @("-I", $HlslIncludeDir, "-DWAVE_SIZE=$LinAlgWaveSize")
}
