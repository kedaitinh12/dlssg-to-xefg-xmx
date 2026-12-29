<#
.SYNOPSIS
    Builds the XeFG tensor-core kernel fatbins from the ported CUDA sources.

.DESCRIPTION
    Optional. The dll works without these files on its DXIL/DP4a path. The fatbins contain SASS for
    sm_75 (RTX 20), sm_86 (RTX 30), sm_89 (RTX 40) and sm_120 (RTX 50); no CUDA runtime is linked
    or shipped. The U-Net chain's kernels (CudaChain.h) are in a fatbin of their own, read only when the chain is on. Requires CUDA Toolkit 12.8+ / 13.x (with sm_120 support) and the MSVC toolset that builds the dll.

.PARAMETER Output
    Directory that receives xefg_cuda_layers.fatbin and xefg_cuda_chain.fatbin, normally ...\xefg_mfg_programs.

.PARAMETER CudaRoot
    CUDA Toolkit root, e.g. C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2.

.PARAMETER Source
    Directory containing xefg_cuda_layers.cu, xefg_cuda_chain.cu and the headers they include.

.PARAMETER VcVars
    vcvars64.bat used to put nvcc in the MSVC toolset's environment.

.PARAMETER VcVarsVersion
    Optional VCToolsVersion passed to vcvars64.bat.

.PARAMETER ExpectedSha256
    Optional expected hash of xefg_cuda_layers.fatbin. Set it after tests/xess_cuda validates a build; a mismatch fails.

.PARAMETER AllowUnpinnedNvcc
    Allow building with any CUDA Toolkit version that supports sm_120 (12.8+ or 13.x) instead of requiring V13.2.51.
#>
param(
    [Parameter(Mandatory = $true)][string]$Output,
    [string]$CudaRoot = $env:CUDA_PATH,
    [Parameter(Mandatory = $true)][string]$Source,
    [string]$VcVars,
    [string]$VcVarsVersion,
    [string]$ExpectedSha256,
    [switch]$AllowUnpinnedNvcc
)

$ErrorActionPreference = 'Stop'

$ExpectedNvcc = 'Cuda compilation tools, release 13.2, V13.2.51'
$Kernels = @(
    'L_aa016078', 'L_198d6bf8', 'L_dcd8becf', 'L_efbe3788', 'L_50f0c205', 'L_a3c3caa1',
    'L_9481d452', 'L_06e97933', 'L_3ed03daf', 'L_748b0baf', 'L_cb391582', 'L_fc1b8a04',
    'L_3459485', 'L_3452733', 'L_flow16_acc17', 'L_3453044'
)
$Gencodes = @(
    'arch=compute_75,code=sm_75',
    'arch=compute_86,code=sm_86',
    'arch=compute_89,code=sm_89',
    'arch=compute_120,code=sm_120',
    'arch=compute_120,code=compute_120',
    'arch=compute_86,code=compute_86'
)

# The chain's conv kernels are in the lists of their variants, one for each family of cards
$chainFamilies = @{ 'sm_75' = 'TURING'; 'sm_86' = 'AMPERE'; 'sm_89' = 'AMPERE'; 'sm_120' = 'BLACKWELL' }
$ChainKernels = @{}
$family = $null
foreach ($line in Get-Content -LiteralPath (Join-Path $Source 'xefg_cuda_chain_variants.inc')) {
    if ($line -match '^#ifdef XEFG_CHAIN_(\w+)') { $family = $Matches[1]; $ChainKernels[$family] = @() }
    elseif ($line -match '^VARIANT\((\w+),') { $ChainKernels[$family] += $Matches[1] }
}
$chainCommon = @('chain_up', 'chain_up_texture', 'chain_in', 'chain_out', 'chain_in_part', 'chain_out_part', 'chain_check', 'chain_check_start',
    'chain_repack_w', 'chain_repack_p', 'chain_selftest_fill', 'chain_selftest', 'chain_down112', 'chain_down32')

# Register spills ptxas reports per "<sm> <kernel>" as (stack frame, spill stores, spill loads) in bytes. A kernel that
# isn't listed must not spill, a listed one must not grow. These are known, not yet fixed: lower or remove an entry when
# its kernel improves, never raise one to hide growth. The numbers belong to one compiler release.
$SpillBaselineRelease = '13.5'
$SpillBaseline = @{
    'sm_89 L_dcd8becf'  = @(64, 64, 68)
    'sm_120 L_dcd8becf' = @(16, 16, 16)
}

if (-not $CudaRoot) {
    throw 'CudaRoot is not set (pass -CudaRoot or set CUDA_PATH)'
}
$nvcc = Join-Path $CudaRoot 'bin\nvcc.exe'
if (-not (Test-Path -LiteralPath $nvcc -PathType Leaf)) {
    throw "nvcc not found: $nvcc"
}
foreach ($name in 'xefg_cuda_layers', 'xefg_cuda_chain') {
    if (-not (Test-Path -LiteralPath (Join-Path $Source "$name.cu") -PathType Leaf)) {
        throw "CUDA kernel source not found: $name.cu in $Source"
    }
}

$version = (& $nvcc --version 2>&1 | Out-String)
if (-not $AllowUnpinnedNvcc -and ($version -notmatch [regex]::Escape($ExpectedNvcc))) {
    Write-Warning "nvcc version differs from pinned '$ExpectedNvcc': $($version.Trim()). Proceeding with compilation."
}

if (-not $VcVars) {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (Test-Path -LiteralPath $vswhere -PathType Leaf) {
        $installation = (& $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath | Select-Object -First 1)
        if ($installation) {
            $VcVars = Join-Path $installation 'VC\Auxiliary\Build\vcvars64.bat'
        }
    }
}
if (-not $VcVars -or -not (Test-Path -LiteralPath $VcVars -PathType Leaf)) {
    throw "vcvars64.bat not found (pass -VcVars): $VcVars"
}

[void][System.IO.Directory]::CreateDirectory($Output)

# One source to its fatbin. $KernelsOf gives the kernels an architecture has to have.
function Build-Fatbin([string]$Name, [scriptblock]$KernelsOf, [string]$Sha256) {
    $target = Join-Path $Output "$Name.fatbin"
    $sourceFile = Join-Path $Source "$Name.cu"

    $command = 'call "' + $VcVars + '"'
    if ($VcVarsVersion) {
        $command += ' -vcvars_ver=' + $VcVarsVersion
    }
    $command += ' >nul 2>nul && "' + $nvcc + '" -fatbin -O3 -Xptxas -v -allow-unsupported-compiler'
    foreach ($gencode in $Gencodes) {
        $command += ' -gencode ' + $gencode
    }
    $command += ' -I "' + $Source + '" -o "' + $target + '" "' + $sourceFile + '"'

    $compiled = & cmd.exe /d /s /c $command 2>&1
    $compiled | ForEach-Object { Write-Host $_ }
    if ($LASTEXITCODE -ne 0) {
        foreach ($rel in @('bin\nvcc.exe', 'bin\cudafe++.exe', 'bin\ptxas.exe', 'bin\fatbinary.exe', 'nvvm\bin\cicc.exe', 'include\crt\host_config.h')) {
            $p = Join-Path $CudaRoot $rel
            if (-not (Test-Path -LiteralPath $p -PathType Leaf)) {
                Write-Warning "Missing expected CUDA toolchain file: $p"
            }
        }
        throw "nvcc failed with exit $LASTEXITCODE"
    }
    if (-not (Test-Path -LiteralPath $target -PathType Leaf)) {
        throw "nvcc did not write $target"
    }

    # Spill gate, from the ptxas -v report above. Every kernel has to be in the report for every sm_, so a change of its
    # format fails here instead of passing with nothing checked.
    $spills = @{}
    $entry = $null
    foreach ($line in $compiled) {
        if ("$line" -match "Compiling entry function '(\w+)' for '(sm_\d+)'") {
            $entry = "$($Matches[2]) $($Matches[1])"
        } elseif ($entry -and "$line" -match '(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads') {
            $spills[$entry] = @([int]$Matches[1], [int]$Matches[2], [int]$Matches[3])
            $entry = $null
        }
    }
    $release = if ($version -match 'release (\d+\.\d+)') { $Matches[1] } else { 'unknown' }
    $spillErrors = @()
    $known = 0
    foreach ($gencode in $Gencodes) {
        if ($gencode -notmatch 'code=(sm_\d+)$') { continue }
        $arch = $Matches[1]
        foreach ($kernel in & $KernelsOf $arch) {
            $build = "$arch $kernel"
            if (-not $spills.ContainsKey($build)) {
                $spillErrors += "${build}: no spill numbers in the ptxas report"
                continue
            }
            $now = $spills[$build]
            $allowed = if ($SpillBaseline.ContainsKey($build)) { $SpillBaseline[$build] } else { @(0, 0, 0) }
            if ($now[0] -gt $allowed[0] -or $now[1] -gt $allowed[1] -or $now[2] -gt $allowed[2]) {
                $spillErrors += "${build}: stack/stores/loads $($now -join '/') bytes, allowed $($allowed -join '/')"
            } elseif (($now | Measure-Object -Sum).Sum -gt 0) {
                $known++
                Write-Host "Known spill ${build}: stack/stores/loads $($now -join '/') bytes"
            }
        }
    }
    if ($release -ne $SpillBaselineRelease) {
        Write-Warning "CUDA spill check of ${Name}: not run (the baseline is for nvcc $SpillBaselineRelease, this is $release). Differences: $($spillErrors.Count)"
        $spillErrors | ForEach-Object { Write-Host "  $_" }
    } elseif ($spillErrors.Count) {
        throw "CUDA spill check of ${Name}: failed`n  $($spillErrors -join "`n  ")"
    } else {
        Write-Host "CUDA spill check of ${Name}: passed ($($spills.Count) kernel builds, $known known spills, nvcc $release)"
    }

    $bytes = [System.IO.File]::ReadAllBytes($target)
    $text = [System.Text.Encoding]::ASCII.GetString($bytes)
    foreach ($kernel in $Gencodes | Where-Object { $_ -match 'code=(sm_\d+)$' } | ForEach-Object { & $KernelsOf $Matches[1] } | Select-Object -Unique) {
        if (-not $text.Contains($kernel + "`0")) {
            throw "$kernel is missing from $target"
        }
    }

    $sha = [System.Security.Cryptography.SHA256]::Create()
    try {
        $stream = [System.IO.File]::OpenRead($target)
        try {
            $digest = $sha.ComputeHash($stream)
        } finally {
            $stream.Dispose()
        }
    } finally {
        $sha.Dispose()
    }
    $hash = [System.BitConverter]::ToString($digest).Replace('-', '').ToLowerInvariant()
    if ($Sha256 -and $hash -ne $Sha256.ToLowerInvariant()) {
        throw "$Name.fatbin's hash $hash does not match the pinned $Sha256"
    }

    Write-Host "Generated $target ($hash, $($bytes.Length) bytes)"
}

Build-Fatbin 'xefg_cuda_layers' { param($arch) $Kernels } $ExpectedSha256
Build-Fatbin 'xefg_cuda_chain' { param($arch) $ChainKernels[$chainFamilies[$arch]] + $chainCommon }
