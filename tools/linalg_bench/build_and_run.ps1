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

# ---- Phase 0: production dot4 reference + SM 6.10 LinAlg W32/W64 for --verify-layer ----
# Phase 0 compile errors do not abort the 17-layer build; they are collected in shaders\phase0\dxc_phase0.log.
$phase0Dir = "shaders\phase0"
New-Item -ItemType Directory -Force -Path $phase0Dir | Out-Null
$phase0Log = Join-Path $phase0Dir "dxc_phase0.log"
"DXC: $dxc" | Out-File -FilePath $phase0Log -Encoding utf8
$wmmaSrc   = Resolve-Path (Join-Path $PSScriptRoot "..\..\src\MfgPort\Wmma\xefg_wmma_layers.hlsl")
$phase0Src = Resolve-Path (Join-Path $PSScriptRoot "..\..\src\MfgPort\Wmma\xefg_linalg_phase0.hlsl")
$amdExtSrc = Resolve-Path (Join-Path $PSScriptRoot "..\..\src\MfgPort\Wmma\xefg_amd_ext_phase0.hlsl")
$phase0Layers = @(
    @{ Name = "3452733";  Family = 2; In = 14; Out = 8; Bias = 0; Pool = 0; Relu = 0; TileH = 8;  ZSplit = 7; AccBits = 19; Nt = 4 },
    @{ Name = "3ed03daf"; Family = 1; In = 1;  Out = 1; Bias = 0; Pool = 0; Relu = 1; TileH = 16; ZSplit = 1; AccBits = 16; Nt = 4 }
)
$phase0Fail = 0
foreach ($l in $phase0Layers) {
    $ldefs = @(
        "-DLAYER_FAMILY=$($l.Family)", "-DLAYER_IN=$($l.In)", "-DLAYER_OUT=$($l.Out)", "-DLAYER_BIAS=$($l.Bias)",
        "-DLAYER_POOL=$($l.Pool)", "-DLAYER_RELU=$($l.Relu)", "-DLAYER_TILE_H=$($l.TileH)", "-DLAYER_ZSPLIT=$($l.ZSplit)",
        "-DLAYER_ACC_BITS=$($l.AccBits)", "-DLAYER_NT=$($l.Nt)"
    )
    $jobs = @(
        @{ Tag = "dot4"; Target = "cs_6_6";  Src = $wmmaSrc;   Extra = @() },
        @{ Tag = "w32";  Target = "cs_6_10"; Src = $phase0Src; Extra = @("-DWAVE_SIZE=32") },
        @{ Tag = "w64";  Target = "cs_6_10"; Src = $phase0Src; Extra = @("-DWAVE_SIZE=64") },
        @{ Tag = "amd_ext";  Target = "cs_6_6";  Src = $amdExtSrc; Extra = @() },
        @{ Tag = "amd_ext_rdna3";  Target = "cs_6_6";  Src = $amdExtSrc; Extra = @("-DAMD_EXT_RDNA3=1") },
        @{ Tag = "amd_ext_rdna3_emu";  Target = "cs_6_6";  Src = $amdExtSrc; Extra = @("-DAMD_EXT_RDNA3=1", "-DAMD_EXT_RDNA3_EMU=1") }
    )
    foreach ($j in $jobs) {
        $out = Join-Path $phase0Dir "$($l.Name)_$($j.Tag).dxil"
        $inc = if ($j.Target -eq "cs_6_10" -and $hlslInc) { @("-I", $hlslInc) } else { @() }
        $prev = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        $msg = & $dxc -nologo @inc -T $j.Target -E main -O3 @ldefs @($j.Extra) -Fo $out $j.Src 2>&1 | Out-String
        $code = $LASTEXITCODE
        $ErrorActionPreference = $prev
        "==== $($l.Name)_$($j.Tag) ($($j.Target)) exit=$code" | Out-File -FilePath $phase0Log -Append -Encoding utf8
        if ($msg.Trim()) { $msg | Out-File -FilePath $phase0Log -Append -Encoding utf8 }
        if ($code -ne 0) {
            $phase0Fail++
            Write-Host "FAIL phase0 $($l.Name)_$($j.Tag) ($($j.Target))"
            Write-Host $msg
        } else {
            Write-Host "ok   phase0 $($l.Name)_$($j.Tag) ($($j.Target))"
        }
    }
}
Write-Host "Phase 0 shaders: $(12 - $phase0Fail)/12 compiled (log: $phase0Log)"

# AMD driver-extension WMMA self-test shaders (same file Install() runs at startup): RDNA 4, RDNA 3, RDNA 3 emulated on RDNA 4
$selfTestSrc = Resolve-Path (Join-Path $PSScriptRoot "..\..\src\MfgPort\Wmma\xefg_amd_ext_selftest.hlsl")
foreach ($st in @(
    @{ Out = "xefg_amd_ext_selftest.dxil"; Extra = @() },
    @{ Out = "xefg_amd_ext_selftest_rdna3.dxil"; Extra = @("-DAMD_EXT_RDNA3=1") },
    @{ Out = "xefg_amd_ext_selftest_rdna3_emu.dxil"; Extra = @("-DAMD_EXT_RDNA3=1", "-DAMD_EXT_RDNA3_EMU=1") })) {
    $prev = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    $msg = & $dxc -nologo -T cs_6_6 -E main -O3 @($st.Extra) -Fo (Join-Path $phase0Dir $st.Out) $selfTestSrc 2>&1 | Out-String
    $code = $LASTEXITCODE; $ErrorActionPreference = $prev
    "==== $($st.Out) (cs_6_6) exit=$code" | Out-File -FilePath $phase0Log -Append -Encoding utf8
    if ($msg.Trim()) { $msg | Out-File -FilePath $phase0Log -Append -Encoding utf8 }
    Write-Host "$(if ($code -eq 0) { 'ok  ' } else { 'FAIL' }) phase0 $($st.Out)"
    if ($code -ne 0) { Write-Host $msg }
}

# Full 17-layer native templates (compile check only, not loaded by the bench): log in shaders\native17\dxc_native17.log
$native17Dir = "shaders\native17"
New-Item -ItemType Directory -Force -Path $native17Dir | Out-Null
$native17Log = Join-Path $native17Dir "dxc_native17.log"
$gen17 = Join-Path $PSScriptRoot "..\GenerateXeFgNativeWmma17.ps1"
$prev = $ErrorActionPreference; $ErrorActionPreference = "Continue"
foreach ($b in @("amd_ext", "linalg")) {
    $genArgs = @{ Output = $native17Dir; DxcPath = $dxc; Backend = $b }
    if ($b -eq "amd_ext") { $genArgs.IncludeRdna3Emu = $true }
    # DXC 1.10.2611's release zip has <dx/linalg.h> built in (no inc folder); the generator only needs a non-empty -I.
    if ($b -eq "linalg") { $genArgs.HlslIncludeDir = $(if ($hlslInc) { $hlslInc } else { $PSScriptRoot }) }
    try {
        & $gen17 @genArgs *>&1 | Out-File -FilePath $native17Log -Append -Encoding utf8
        Write-Host "ok   native17 $b"
    } catch {
        "FAILED $($b): $($_.Exception.Message)" | Out-File -FilePath $native17Log -Append -Encoding utf8
        Write-Host "FAIL native17 $($b): $($_.Exception.Message)"
    }
}
$ErrorActionPreference = $prev

# Production dot4 reference for all 17 programs (same defines as tools/GenerateXeFgWmma.ps1) -> shaders\native17\dot4
$dot4Dir = Join-Path $native17Dir "dot4"
New-Item -ItemType Directory -Force -Path $dot4Dir | Out-Null
$k17 = @(
    @{ P=@("aa016078"); F=0; I=1;  O=1;  B=1; Po=1; R=1; T=16; Z=1; A=16 },
    @{ P=@("198d6bf8"); F=0; I=1;  O=2;  B=0; Po=1; R=1; T=8;  Z=1; A=16 },
    @{ P=@("dcd8becf"); F=0; I=2;  O=4;  B=0; Po=1; R=1; T=16; Z=2; A=16 },
    @{ P=@("efbe3788"); F=0; I=4;  O=8;  B=0; Po=1; R=1; T=8;  Z=4; A=16 },
    @{ P=@("50f0c205"); F=0; I=8;  O=4;  B=0; Po=0; R=1; T=4;  Z=4; A=16 },
    @{ P=@("a3c3caa1"); F=0; I=4;  O=2;  B=0; Po=0; R=0; T=8;  Z=1; A=16 },
    @{ P=@("9481d452"); F=0; I=1;  O=1;  B=0; Po=0; R=0; T=16; Z=1; A=16 },
    @{ P=@("06e97933"); F=0; I=2;  O=1;  B=0; Po=0; R=0; T=16; Z=1; A=16 },
    @{ P=@("3ed03daf"); F=1; I=1;  O=1;  B=0; Po=0; R=1; T=16; Z=1; A=16 },
    @{ P=@("748b0baf"); F=1; I=4;  O=4;  B=0; Po=0; R=1; T=8;  Z=1; A=16 },
    @{ P=@("cb391582"); F=1; I=2;  O=2;  B=0; Po=0; R=1; T=16; Z=1; A=16 },
    @{ P=@("fc1b8a04"); F=2; I=14; O=8;  B=0; Po=0; R=0; T=8;  Z=7; A=16 },
    @{ P=@("3459485");  F=2; I=14; O=8;  B=0; Po=0; R=0; T=8;  Z=7; A=18 },
    @{ P=@("3452733");  F=2; I=14; O=8;  B=0; Po=0; R=0; T=8;  Z=7; A=19 },
    @{ P=@("55e5d6b9", "34517926"); F=2; I=4; O=16; B=0; Po=0; R=0; T=8; Z=2; A=17 },
    @{ P=@("3453044");  F=2; I=4;  O=16; B=0; Po=0; R=0; T=8;  Z=2; A=18 }
)
# Candidate dot4 rewrites (tools\linalg_bench\candidates\xefg_wmma_layers_*.hlsl) are compiled next to the reference as
# native17\dot4_<tag> and compared against the unchanged production dot4 before they may replace it.
$dot4Sets = @(@{ Dir = $dot4Dir; Src = $wmmaSrc; Tag = "dot4" })
foreach ($cand in Get-ChildItem (Join-Path $PSScriptRoot "candidates\xefg_wmma_layers_*.hlsl") -ErrorAction SilentlyContinue) {
    $tag = "dot4_" + ($cand.BaseName -replace "^xefg_wmma_layers_", "")
    $dir = Join-Path $native17Dir $tag
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    $dot4Sets += @{ Dir = $dir; Src = $cand.FullName; Tag = $tag }
}
foreach ($set in $dot4Sets) {
$dot4Fail = 0
foreach ($k in $k17) {
    $out = Join-Path $set.Dir "$($k.P[0]).dxil"
    $prev = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    $msg = & $dxc -nologo -T cs_6_6 -E main -O3 "-DLAYER_FAMILY=$($k.F)" "-DLAYER_IN=$($k.I)" "-DLAYER_OUT=$($k.O)" "-DLAYER_BIAS=$($k.B)" `
        "-DLAYER_POOL=$($k.Po)" "-DLAYER_RELU=$($k.R)" "-DLAYER_TILE_H=$($k.T)" "-DLAYER_ZSPLIT=$($k.Z)" "-DLAYER_ACC_BITS=$($k.A)" "-DLAYER_NT=4" `
        -Fo $out $set.Src 2>&1 | Out-String
    $code = $LASTEXITCODE; $ErrorActionPreference = $prev
    if ($code -ne 0) { $dot4Fail++; "FAILED $($set.Tag) $($k.P[0]): $msg" | Out-File -FilePath $native17Log -Append -Encoding utf8; Write-Host "FAIL $($set.Tag) $($k.P[0])"; continue }
    foreach ($p in $k.P | Select-Object -Skip 1) { Copy-Item $out (Join-Path $set.Dir "$p.dxil") -Force }
}
Write-Host "native17 $($set.Tag): $(16 - $dot4Fail)/16 kernels compiled"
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
