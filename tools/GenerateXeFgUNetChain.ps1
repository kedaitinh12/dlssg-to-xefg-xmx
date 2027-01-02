# SPDX-License-Identifier: GPL-3.0-or-later
#
# Compiles the upstream GPLv3 Fusion U-Net chain shaders from HLSL source
# (src\MfgPort\Wmma\unet_chain\{PortUNetConv,PortUNetUp,PortCoarse,WaveMatrixSelfTest}.hlsl)
# using dxc.exe into <Output>\unet_chain\:
#   - Shared helpers: PortRepackUNet.dxil, PortRepackUNetParams.dxil, PortUNetUp.dxil,
#                     PortUNetUpTex.dxil, the QUAD ones of these two (RDNA 4),
#                     PortUNetDown.dxil, PortUNetUpscale.dxil (the U-Net at a part of its size, as DP4A Performance's),
#                     WaveMatrixSelfTest_rdna4.dxil, WaveMatrixSelfTest_rdna3.dxil
#   - Per-backend U-Net conv kernels (3 size classes x 12 layers, deduplicated) + unet_chain.tsv:
#       amd_ext         (RDNA 4, cs_6_6)
#       amd_ext_early   (RDNA 4, a second set whose waves wait less for memory, the same tiles)
#       amd_ext_emu, amd_ext_early_emu (these two with the matrix intrinsics emulated, for the check on WARP)
#       amd_ext_rdna3   (RDNA 3, cs_6_6 -DRDNA3=1)
#       amd_ext_rdna3_small (RDNA 3, a second set in small tiles, which need fewer registers)
#       amd_ext_rdna3_emu, amd_ext_rdna3_small_emu (these two with the matrix intrinsics emulated, for the check on WARP)
#     and in each of these unet_first.dxil, step 0 on a tensor instead of XeFG's texture, for a part of the size
#       linalg          (SM 6.10 dx::linalg, cs_6_10 -DLINALG=1, requires DXC 1.10.2611+)

param(
    [Parameter(Mandatory = $true)]
    [string]$Output,

    [Parameter(Mandatory = $true)]
    [string]$DxcPath,

    [string]$HlslIncludeDir = "",

    [ValidateSet("amd_ext", "amd_ext_rdna4", "amd_ext_rdna4_emu", "amd_ext_rdna3", "amd_ext_rdna3_emu", "linalg", "both")]
    [string]$Backend = "amd_ext",

    [switch]$IncludeRdna3Emu
)

$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "Sha256Helper.ps1")

$srcDir     = Join-Path $PSScriptRoot "..\src\MfgPort\Wmma\unet_chain"
$convSrc    = Join-Path $srcDir "PortUNetConv.hlsl"
$upSrc      = Join-Path $srcDir "PortUNetUp.hlsl"
$coarseSrc  = Join-Path $srcDir "PortCoarse.hlsl"
$selfSrc    = Join-Path $srcDir "WaveMatrixSelfTest.hlsl"
$scaleDir   = Join-Path $PSScriptRoot "..\src\MfgPort\Dp4aShaders\src"
$downSrc    = Join-Path $scaleDir "PortUNetDown.hlsl"
$upscaleSrc = Join-Path $scaleDir "PortUNetUpscale.hlsl"

foreach ($f in @($convSrc, $upSrc, $coarseSrc, $selfSrc, $downSrc, $upscaleSrc)) {
    if (-not (Test-Path $f)) { throw "Missing U-Net chain HLSL source: $f" }
}

$unetRoot = Join-Path $Output "unet_chain"
New-Item -ItemType Directory -Path $unetRoot -Force | Out-Null

function Invoke-Dxc {
    param([string]$Profile, [string[]]$ExtraArgs, [string]$OutFile, [string]$InFile)
    $argsList = @("-nologo", "-T", $Profile, "-E", "main", "-O3", "-HV", "2021",
                  "-Qstrip_debug", "-Qstrip_reflect", "-I", $srcDir) + $ExtraArgs + @("-Fo", $OutFile, $InFile)
    & $DxcPath @argsList
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $OutFile)) {
        throw "dxc.exe failed compiling $OutFile (exit code $LASTEXITCODE)"
    }
}

# 1. Shared cs_6_6 helper shaders (repack + separate up + self-tests)
$helpers = @(
    @{ Name="PortRepackUNet.dxil";           Src=$coarseSrc; Args=@("-DKIND=16") },
    @{ Name="PortRepackUNetParams.dxil";     Src=$coarseSrc; Args=@("-DKIND=17") },
    @{ Name="PortUNetUp.dxil";               Src=$upSrc;     Args=@("-DSKIP_TEX=0", "-DQUAD=0") },
    @{ Name="PortUNetUpTex.dxil";            Src=$upSrc;     Args=@("-DSKIP_TEX=1", "-DQUAD=0") },
    @{ Name="PortUNetUpQuad.dxil";           Src=$upSrc;     Args=@("-DSKIP_TEX=0", "-DQUAD=1") },
    @{ Name="PortUNetUpTexQuad.dxil";        Src=$upSrc;     Args=@("-DSKIP_TEX=1", "-DQUAD=1") },
    @{ Name="PortUNetDown.dxil";             Src=$downSrc;    Args=@() },
    @{ Name="PortUNetUpscale.dxil";          Src=$upscaleSrc; Args=@() },
    @{ Name="WaveMatrixSelfTest_rdna4.dxil"; Src=$selfSrc;   Args=@() },
    @{ Name="WaveMatrixSelfTest_rdna3.dxil"; Src=$selfSrc;   Args=@("-DRDNA3=1") },
    @{ Name="PortVerifySnapUNet.dxil";       Src=$coarseSrc; Args=@("-DKIND=18") },
    @{ Name="PortVerifyCmpUNet.dxil";        Src=$coarseSrc; Args=@("-DKIND=19") }
)
foreach ($h in $helpers) {
    $outPath = Join-Path $unetRoot $h.Name
    Invoke-Dxc -Profile "cs_6_6" -ExtraArgs $h.Args -OutFile $outPath -InFile $h.Src
    Write-Host ("ok   [unet-helper] {0,-30} ({1} bytes)" -f $h.Name, (Get-Item $outPath).Length)
}

# 2. The 12 Fusion U-Net layers (matching upstream build.py & MfgUNetChainPolicy.h)
$layers = @(
    @{ Cin=16;  Cout=16;  Kind="pool"; Lo=0    },
    @{ Cin=16;  Cout=32;  Kind="pool"; Lo=0    },
    @{ Cin=32;  Cout=64;  Kind="pool"; Lo=0    },
    @{ Cin=64;  Cout=128; Kind="pool"; Lo=0    },
    @{ Cin=128; Cout=64;  Kind="conv"; Lo=0    },
    @{ Cin=64;  Cout=64;  Kind="up";   Lo=0    },
    @{ Cin=64;  Cout=32;  Kind="conv"; Lo=-128 },
    @{ Cin=32;  Cout=32;  Kind="up";   Lo=0    },
    @{ Cin=32;  Cout=16;  Kind="conv"; Lo=-128 },
    @{ Cin=16;  Cout=16;  Kind="up";   Lo=0    },
    @{ Cin=16;  Cout=16;  Kind="conv"; Lo=-128 },
    @{ Cin=16;  Cout=16;  Kind="up";   Lo=0    }
)

$agsConfigs = @(
    "2/1/2/1 2/2/4/1 2/1/2/3 2/1/2/3 1/1/2/3 2/2/2/2 2/1/2/3 4/1/2/3 1/1/2/2 2/1/8/3 2/1/2/3 4/1/8/3",
    "2/1/2/1 2/2/2/3 2/1/2/2 2/1/4/3 1/1/2/3 2/2/2/3 2/1/2/2 4/2/4/2 4/1/2/2 4/1/4/3 2/1/2/3 4/1/4/3",
    "2/1/2/1 2/2/4/1 2/2/2/2 2/1/4/3 2/1/2/3 4/4/2/2 4/2/2/2 4/2/4/1 2/1/8/3 4/1/2/3 4/1/4/3 F12/1/2/3"
)

# FakeMichau's second set (build 33): the MT/NT/WAVES of $agsConfigs, so either set's kernel can stand in for the other's, with
# other BATCHes, BLOCKS in every layer, and per layer 4: LOAD4, r: POOL_REGS, w: WT_BASE, x: LANE_XOR (see PortUNetConv.hlsl)
$agsEarlyConfigs = @(
    "2/1/2/1 2/2/4/3 2/1/2/3 2/1/2/3 1/1/2/3 2/2/2/3 2/1/2/3 4/1/2/1 1/1/2/3 2/1/8/3 2/1/2/3 4/1/8/3",
    "2/1/2/1 2/2/2/3 2/1/2/3 2/1/4/3 1/1/2/3 2/2/2/3 2/1/2/3 4/2/4/1 4/1/2/1 4/1/4/3 2/1/2/3 4/1/4/3",
    "2/1/2/1 2/2/4/3 2/2/2/1 2/1/4/3 2/1/2/3 4/4/2/1 4/2/2/1 4/2/4/1 2/1/8/3 4/1/2/3 4/1/4/3 F12/1/2/3"
)
$agsEarlyFlags = @(
    "4rw 4r - - 4 4 - - 4 - - 4x",
    "4rw 4r - - 4 4 - 4 - 4 - 4x",
    "4rw 4r - - - 4 4 4 - 4 4 4xw"
)

# RDNA 3 in small tiles: a matrix multiply takes it 32 cycles and RDNA 4 8, so what counts there is how many waves the registers leave room for, not how
# much one wave gets through. FakeMichau's for its layout on Vulkan (dlssg-to-xefg-linux, 1a0c593, unet_configs["CoopRdna3"]), which he picked on an RX 9070 XT whose
# multiplies were slowed down to RDNA 3's. No RDNA 3 card has timed them: the mod does, in the game. 4 and r as above, b: BLOCKS
$smallConfigs = @(
    "2/1/2/3 2/1/2/3 2/1/4/1 2/1/4/2 1/1/2/1 2/1/4/1 1/1/4/1 1/2/4/1 1/1/8/1 2/1/4/1 2/1/4/1 2/1/4/1",
    "2/1/2/1 2/2/4/1 2/1/4/1 2/1/4/2 1/1/4/1 1/1/4/1 1/1/4/1 2/1/4/1 2/1/2/2 2/1/2/1 4/1/2/1 4/1/4/1",
    "2/1/2/1 2/1/2/1 2/1/4/1 2/1/4/2 1/1/4/1 1/1/4/1 1/2/8/1 2/1/4/2 2/1/4/2 4/1/4/1 2/1/2/1 4/1/2/1"
)
$smallFlags = @("4r 4r 4r 4r b - b - - - - -") * 3

$linAlgConfigs = @(
    "2/1/2/3 2/1/2/3 2/2/2/1 2/1/2/3 1/1/2/3 2/2/2/2 2/1/2/3 1/2/4/3 1/1/2/1 2/1/2/3 2/1/2/3 1/1/2/3",
    "2/1/2/3 2/1/2/3 2/2/2/2 2/1/2/2 1/1/8/3 2/2/2/3 1/2/2/3 2/1/2/3 2/1/2/3 2/1/2/3 2/1/2/1 1/1/2/1",
    "2/1/2/3 2/1/8/1 2/2/2/2 2/1/8/3 1/2/2/2 2/2/2/2 1/2/8/2 2/2/2/2 2/1/8/3 2/1/4/3 2/1/2/3 1/1/2/3"
)

function Build-UNetBackend {
    param(
        [string]$SubDir,
        [string]$Label,
        [string]$Profile,
        [int]$LinAlgFlag,
        [string[]]$Configs,
        [string[]]$ExtraArgs,
        [string[]]$Early = @(),
        [switch]$Small # $Early has b where BLOCKS belongs, which the other second set has in every layer
    )
    $outDir = Join-Path $unetRoot $SubDir
    New-Item -ItemType Directory -Path $outDir -Force | Out-Null

    $compiled = @{} # definesKey -> @{ File=...; Bytes=...; Hash=... }
    $tsvLines = @("size_class`tstep`tfile`tmt`tnt`twaves`tbatch`tfused`tbytes`tsha256")
    $uniqueIdx = 0

    for ($sc = 0; $sc -lt 3; $sc++) {
        $tokens = $Configs[$sc].Split(" ", [System.StringSplitOptions]::RemoveEmptyEntries)
        if ($tokens.Count -ne 12) { throw "Expected 12 layer configs for size class $sc" }
        $layerFlags = if ($Early.Count) { $Early[$sc].Split(" ") } else { @() }
        if ($Early.Count -and $layerFlags.Count -ne 12) { throw "Expected 12 layers' flags for size class $sc" }
        for ($i = 0; $i -lt 12; $i++) {
            $tok = $tokens[$i]
            $fused = $tok.StartsWith("F")
            $nums = $tok.TrimStart("F").Split("/")
            $mt = [int]$nums[0]; $nt = [int]$nums[1]; $waves = [int]$nums[2]; $batch = [int]$nums[3]
            $l = $layers[$i]
            $isPool = if ($l.Kind -eq "pool") { 1 } else { 0 }
            $inTex  = if ($i -eq 0) { 1 } else { 0 }
            $outTex = if ($i -eq 11) { 1 } else { 0 }
            $upFlag = if ($fused) { 1 } else { 0 }
            $skipTex = if ($fused -and $i -eq 11) { 1 } else { 0 }

            $defArgs = @(
                "-DCIN=$($l.Cin)", "-DCOUT=$($l.Cout)", "-DPOOL=$isPool",
                "-DIN_TEX=$inTex", "-DOUT_TEX=$outTex", "-DUP=$upFlag", "-DSKIP_TEX=$skipTex",
                "-DLO=$($l.Lo)", "-DLINALG=$LinAlgFlag",
                "-DMT=$mt", "-DNT=$nt", "-DWAVES=$waves", "-DKSPLIT=1", "-DBATCH=$batch"
            ) + $ExtraArgs
            if ($layerFlags.Count) {
                if (-not $Small) { $defArgs += "-DBLOCKS=1" }
                foreach ($c in $layerFlags[$i].ToCharArray()) {
                    switch ([string]$c) {
                        "b" { $defArgs += "-DBLOCKS=1" }
                        "4" { $defArgs += "-DLOAD4=1" }
                        "r" { $defArgs += "-DPOOL_REGS=1" }
                        "w" { $defArgs += "-DWT_BASE=1" }
                        "x" { $defArgs += "-DLANE_XOR=1" }
                    }
                }
            }
            $key = $defArgs -join " "

            if (-not $compiled.ContainsKey($key)) {
                $fname = "unet_$uniqueIdx.dxil"
                $uniqueIdx++
                $outPath = Join-Path $outDir $fname
                Invoke-Dxc -Profile $Profile -ExtraArgs $defArgs -OutFile $outPath -InFile $convSrc
                $bytes = (Get-Item $outPath).Length
                $hash  = Get-FileSha256Hex $outPath
                $compiled[$key] = @{ File=$fname; Bytes=$bytes; Hash=$hash }
            }
            $info = $compiled[$key]
            $fusedInt = if ($fused) { 1 } else { 0 }
            $tsvLines += "$sc`t$i`t$($info.File)`t$mt`t$nt`t$waves`t$batch`t$fusedInt`t$($info.Bytes)`t$($info.Hash)"
        }
    }

    Set-Content -Path (Join-Path $outDir "unet_chain.tsv") -Value ($tsvLines -join "`n") -Encoding UTF8

    # The tiles are UNetFirstTiles' (MfgUNetChainPolicy.h), one kernel for all size classes, after Valarck's TunedUNetFirst (v22.1).
    # Whole tap rows, as the other pooled layers that load from a buffer. LinAlg has none: its chain only runs whole
    if ($LinAlgFlag -eq 0) {
        $firstArgs = @(
            "-DCIN=16", "-DCOUT=16", "-DPOOL=1", "-DIN_TEX=0", "-DOUT_TEX=0", "-DUP=0", "-DSKIP_TEX=0", "-DLO=0", "-DLINALG=0",
            "-DMT=2", "-DNT=1", "-DWAVES=2", "-DKSPLIT=1", "-DBATCH=3"
        ) + $ExtraArgs
        if ($Early.Count -and -not $Small) { $firstArgs += @("-DBLOCKS=1", "-DLOAD4=1", "-DPOOL_REGS=1") }
        if ($Small) { $firstArgs += @("-DLOAD4=1", "-DPOOL_REGS=1") }
        Invoke-Dxc -Profile $Profile -ExtraArgs $firstArgs -OutFile (Join-Path $outDir "unet_first.dxil") -InFile $convSrc
    }
    Write-Host "Built $uniqueIdx unique U-Net chain shaders (3x12 manifest) [$Label] into $outDir"
}

if ($Backend -eq "amd_ext" -or $Backend -eq "amd_ext_rdna4" -or $Backend -eq "both") {
    Build-UNetBackend -SubDir "amd_ext" -Label "unet-amd-ext-rdna4" -Profile "cs_6_6" -LinAlgFlag 0 -Configs $agsConfigs -ExtraArgs @()
    Build-UNetBackend -SubDir "amd_ext_early" -Label "unet-amd-ext-rdna4-early" -Profile "cs_6_6" -LinAlgFlag 0 -Configs $agsEarlyConfigs -ExtraArgs @() -Early $agsEarlyFlags
}

if ($Backend -eq "amd_ext_rdna4_emu") {
    $emu = @("-DEMULATE_RDNA4=1")
    Build-UNetBackend -SubDir "amd_ext_emu" -Label "unet-amd-ext-rdna4-emu" -Profile "cs_6_6" -LinAlgFlag 0 -Configs $agsConfigs -ExtraArgs $emu
    Build-UNetBackend -SubDir "amd_ext_early_emu" -Label "unet-amd-ext-rdna4-early-emu" -Profile "cs_6_6" -LinAlgFlag 0 -Configs $agsEarlyConfigs -ExtraArgs $emu -Early $agsEarlyFlags
}

if ($Backend -eq "amd_ext" -or $Backend -eq "amd_ext_rdna3" -or $Backend -eq "both") {
    Build-UNetBackend -SubDir "amd_ext_rdna3" -Label "unet-amd-ext-rdna3" -Profile "cs_6_6" -LinAlgFlag 0 -Configs $agsConfigs -ExtraArgs @("-DRDNA3=1")
    Build-UNetBackend -SubDir "amd_ext_rdna3_small" -Label "unet-amd-ext-rdna3-small" -Profile "cs_6_6" -LinAlgFlag 0 -Configs $smallConfigs -ExtraArgs @("-DRDNA3=1") -Early $smallFlags -Small
}

if ($Backend -eq "amd_ext_rdna3_emu" -or $IncludeRdna3Emu) {
    Build-UNetBackend -SubDir "amd_ext_rdna3_emu" -Label "unet-amd-ext-rdna3-emu" -Profile "cs_6_6" -LinAlgFlag 0 -Configs $agsConfigs -ExtraArgs @("-DRDNA3=1", "-DEMULATE_RDNA3=1")
    Build-UNetBackend -SubDir "amd_ext_rdna3_small_emu" -Label "unet-amd-ext-rdna3-small-emu" -Profile "cs_6_6" -LinAlgFlag 0 -Configs $smallConfigs -ExtraArgs @("-DRDNA3=1", "-DEMULATE_RDNA3=1") -Early $smallFlags -Small
}

if ($Backend -eq "linalg" -or $Backend -eq "both") {
    $extra = if ($HlslIncludeDir) { @("-I", $HlslIncludeDir) } else { @() }
    Build-UNetBackend -SubDir "linalg" -Label "unet-linalg" -Profile "cs_6_10" -LinAlgFlag 1 -Configs $linAlgConfigs -ExtraArgs $extra
}
