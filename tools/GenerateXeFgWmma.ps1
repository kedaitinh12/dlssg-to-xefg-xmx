# SPDX-License-Identifier: MIT
#
# Compiles the 16 unique D3D12 WMMA / dot4add_i8packed compute shaders (and 17 <program>.dxbc files)
# from src\MfgPort\Wmma\xefg_wmma_layers.hlsl using dxc.exe (-T cs_6_6 -O3) into <Output>\<program>.dxbc.
#
# Usage:
#   ./tools/GenerateXeFgWmma.ps1 -Output bin\Release\xefg_mfg_programs\wmma

param(
    [Parameter(Mandatory = $true)]
    [string]$Output,

    [string]$Source = "",

    [string]$DxcPath = ""
)

$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "Sha256Helper.ps1")

function Get-StringSha256Hex([string]$Text) {
    $sha = [System.Security.Cryptography.SHA256]::Create()
    try {
        $bytes = [System.Text.Encoding]::UTF8.GetBytes($Text)
        $digest = $sha.ComputeHash($bytes)
    } finally {
        $sha.Dispose()
    }
    return [System.BitConverter]::ToString($digest).Replace('-', '').ToLowerInvariant()
}

function Get-HlslIncludeFiles([string]$EntryPath) {
    $visited = @{}
    $queue = New-Object System.Collections.Queue
    $resolvedEntry = (Resolve-Path $EntryPath).Path
    $queue.Enqueue($resolvedEntry)
    while ($queue.Count -gt 0) {
        $cur = $queue.Dequeue()
        $key = $cur.ToLowerInvariant()
        if ($visited.ContainsKey($key)) { continue }
        $visited[$key] = $cur
        $dir = Split-Path $cur -Parent
        foreach ($line in (Get-Content -Path $cur -ErrorAction SilentlyContinue)) {
            if ($line -match '^\s*#\s*include\s*"([^"]+)"') {
                $inc = Join-Path $dir $Matches[1]
                if (Test-Path $inc) {
                    $queue.Enqueue((Resolve-Path $inc).Path)
                }
            }
        }
    }
    return @($visited.Values | Sort-Object)
}

if (-not $Source) {
    $Source = Join-Path $PSScriptRoot "..\src\MfgPort\Wmma\xefg_wmma_layers.hlsl"
}

if (-not (Test-Path $Source)) {
    throw "WMMA HLSL shader source not found: $Source"
}

function Find-Dxc {
    param([string]$ExplicitPath)
    if ($ExplicitPath -and (Test-Path $ExplicitPath)) {
        return (Resolve-Path $ExplicitPath).Path
    }
    $cmd = Get-Command dxc.exe -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }

    $kitsRoot = "${env:ProgramFiles(x86)}\Windows Kits\10\bin"
    if (Test-Path $kitsRoot) {
        $found = Get-ChildItem -Path $kitsRoot -Recurse -Filter "dxc.exe" -ErrorAction SilentlyContinue |
            Where-Object { $_.FullName -match "\\x64\\dxc\.exe$" } |
            Sort-Object FullName -Descending |
            Select-Object -First 1
        if ($found) { return $found.FullName }
    }
    if ($env:VULKAN_SDK) {
        $vkDxc = Join-Path $env:VULKAN_SDK "Bin\dxc.exe"
        if (Test-Path $vkDxc) { return $vkDxc }
    }
    return $null
}

$dxc = Find-Dxc -ExplicitPath $DxcPath
if (-not $dxc) {
    throw "dxc.exe not found in PATH, Windows Kits, or VULKAN_SDK."
}

New-Item -ItemType Directory -Path $Output -Force | Out-Null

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

$splatVariants = @(
    @{ Name = "splat_motion_aware";                 Defines = @() },
    @{ Name = "splat_motion_aware_inverted";        Defines = @("-DSPLAT_INVERTED_DEPTH=1") },
    @{ Name = "splat_motion_aware_padded";          Defines = @("-DSPLAT_PADDED=1") },
    @{ Name = "splat_motion_aware_inverted_padded"; Defines = @("-DSPLAT_INVERTED_DEPTH=1", "-DSPLAT_PADDED=1") }
)

# Compute deterministic inputs SHA-256 (HLSL + includes, script, kernel/splat tables, dxc --version)
$hlslFiles = Get-HlslIncludeFiles -EntryPath $Source
$prevPref = $ErrorActionPreference
$ErrorActionPreference = "Continue"
$dxcVersion = (& $dxc --version 2>&1 | Out-String).Trim()
$ErrorActionPreference = $prevPref

$hashParts = @()
foreach ($hf in $hlslFiles) {
    $hashParts += "file:$(Split-Path $hf -Leaf)=$(Get-FileSha256Hex $hf)"
}
$hashParts += "script:$(Get-FileSha256Hex $PSCommandPath)"
$hashParts += "helper:$(Get-FileSha256Hex (Join-Path $PSScriptRoot 'Sha256Helper.ps1'))"
foreach ($k in $kernels) {
    $hashParts += "kernel:$($k.Name)|$($k.Family)|$($k.In)|$($k.Out)|$($k.Bias)|$($k.Pool)|$($k.Relu)|$($k.TileH)|$($k.ZSplit)|$($k.AccBits)|$($k.Nt)|$($k.Programs -join ',')"
}
foreach ($sv in $splatVariants) {
    $hashParts += "splat:$($sv.Name)|$($sv.Defines -join ',')"
}
$hashParts += "dxc:$dxcVersion"
$inputsHash = Get-StringSha256Hex ($hashParts -join "`n")

# Fast-path no-op when all 17 <program>.dxbc files and wmma_layers.tsv exist across all 3 dirs and match inputs hash (or mtime locally)
$manifestPath = Join-Path $Output "wmma_layers.tsv"
$splitOutDir = Join-Path $Output "dot4_split"
$splitManifestPath = Join-Path $splitOutDir "wmma_layers.tsv"
$wave64OutDir = Join-Path $Output "wave64"
$wave64ManifestPath = Join-Path $wave64OutDir "wmma_layers.tsv"
$inputsStampPath = Join-Path $Output ".inputs.sha256"

$scriptTime = (Get-Item $PSCommandPath).LastWriteTimeUtc
$srcTime = $scriptTime
foreach ($hf in $hlslFiles) {
    $t = (Get-Item $hf).LastWriteTimeUtc
    if ($t -gt $srcTime) { $srcTime = $t }
}

$expectedProgs = @("aa016078","198d6bf8","dcd8becf","efbe3788","50f0c205","a3c3caa1","9481d452","06e97933","3ed03daf","748b0baf","cb391582","fc1b8a04","3459485","3452733","55e5d6b9","34517926","3453044")
$allFilesExist = (Test-Path $manifestPath) -and (Test-Path $splitManifestPath) -and (Test-Path $wave64ManifestPath)
if ($allFilesExist) {
    foreach ($dirCheck in @($Output, $splitOutDir, $wave64OutDir)) {
        foreach ($prog in $expectedProgs) {
            if (-not (Test-Path (Join-Path $dirCheck "$prog.dxbc"))) {
                $allFilesExist = $false
                break
            }
        }
        if (-not $allFilesExist) { break }
    }
}

$allCurrent = $false
if ($allFilesExist) {
    if ((Test-Path $inputsStampPath) -and ((Get-Content -Path $inputsStampPath -Raw).Trim() -eq $inputsHash)) {
        $allCurrent = $true
    } elseif (((Get-Item $manifestPath).LastWriteTimeUtc -ge $srcTime) -and
              ((Get-Item $splitManifestPath).LastWriteTimeUtc -ge $srcTime) -and
              ((Get-Item $wave64ManifestPath).LastWriteTimeUtc -ge $srcTime)) {
        $mtimeOk = $true
        foreach ($dirCheck in @($Output, $splitOutDir, $wave64OutDir)) {
            foreach ($prog in $expectedProgs) {
                if ((Get-Item (Join-Path $dirCheck "$prog.dxbc")).LastWriteTimeUtc -lt $srcTime) {
                    $mtimeOk = $false
                    break
                }
            }
            if (-not $mtimeOk) { break }
        }
        if ($mtimeOk) { $allCurrent = $true }
    }
}

if ($allCurrent) {
    Write-Host "D3D12 WMMA shaders up-to-date (sha256=$($inputsHash.Substring(0, 12))...)"
} else {
    $sets = @(
        @{ OutDir = $Output;       Label = "dot4-acc";    ExtraDefines = @() },
        @{ OutDir = $splitOutDir;  Label = "dot4-split";  ExtraDefines = @("-DDOT4_SPLIT=1") },
        @{ OutDir = $wave64OutDir; Label = "dot4-wave64"; ExtraDefines = @("-DWAVE_SIZE=64") }
    )
    foreach ($s in $sets) {
        New-Item -ItemType Directory -Path $s.OutDir -Force | Out-Null
    }

    $logDir = Join-Path ([System.IO.Path]::GetTempPath()) ("xefg_wmma_" + [System.Guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Path $logDir -Force | Out-Null

    try {
        $jobs = New-Object System.Collections.ArrayList
        $jobIdx = 0
        foreach ($s in $sets) {
            foreach ($k in $kernels) {
                $kernelOut = Join-Path $s.OutDir "$($k.Name).dxbc"
                $argsList = @(
                    "-T", "cs_6_6",
                    "-E", "main",
                    "-O3",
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
                ) + $s.ExtraDefines + @("-Fo", "`"$kernelOut`"", "`"$Source`"")

                $outLog = Join-Path $logDir "job_${jobIdx}.out"
                $errLog = Join-Path $logDir "job_${jobIdx}.err"
                [void]$jobs.Add(@{
                    Label      = $s.Label
                    Name       = $k.Name
                    KernelOut  = $kernelOut
                    ArgsString = ($argsList -join " ")
                    OutLog     = $outLog
                    ErrLog     = $errLog
                    Proc       = $null
                })
                $jobIdx++
            }
        }

        $maxWorkers = [Math]::Max(1, [Environment]::ProcessorCount)
        $running = New-Object System.Collections.ArrayList
        $nextIdx = 0
        while ($nextIdx -lt $jobs.Count -or $running.Count -gt 0) {
            while ($running.Count -lt $maxWorkers -and $nextIdx -lt $jobs.Count) {
                $j = $jobs[$nextIdx]
                $j.Proc = Start-Process -FilePath $dxc -ArgumentList $j.ArgsString -NoNewWindow -PassThru -RedirectStandardOutput $j.OutLog -RedirectStandardError $j.ErrLog
                # Windows PowerShell 5.1: ExitCode stays null unless the handle is opened while the process runs
                $null = $j.Proc.Handle
                [void]$running.Add($j)
                $nextIdx++
            }
            if ($running.Count -gt 0) {
                Start-Sleep -Milliseconds 25
                for ($i = $running.Count - 1; $i -ge 0; $i--) {
                    $item = $running[$i]
                    if ($item.Proc.HasExited) {
                        $item.Proc.WaitForExit()
                        $code = $item.Proc.ExitCode
                        $running.RemoveAt($i)
                        if ($code -ne 0 -or -not (Test-Path $item.KernelOut)) {
                            $errText = if (Test-Path $item.ErrLog) { (Get-Content -Path $item.ErrLog -Raw -ErrorAction SilentlyContinue) } else { "" }
                            $outText = if (Test-Path $item.OutLog) { (Get-Content -Path $item.OutLog -Raw -ErrorAction SilentlyContinue) } else { "" }
                            if ($outText) { Write-Host $outText.TrimEnd() }
                            if ($errText) { Write-Host $errText.TrimEnd() }
                            throw "dxc.exe failed compiling [$($item.Label)] $($item.Name) (exit code $code)"
                        }
                    }
                }
            }
        }
    } finally {
        if (Test-Path $logDir) {
            Remove-Item -Path $logDir -Recurse -Force -ErrorAction SilentlyContinue
        }
    }

    # Emit manifests, program copies, and logs sequentially in exact $kernels order
    foreach ($s in $sets) {
        $tsvLines = @("program`tkernel`tfamily`tin`tout`ttile_h`tgrid_z`tbytes`tsha256")
        foreach ($k in $kernels) {
            $kernelOut = Join-Path $s.OutDir "$($k.Name).dxbc"
            $bytes = (Get-Item $kernelOut).Length
            $hash = Get-FileSha256Hex $kernelOut

            foreach ($prog in $k.Programs) {
                $progOut = Join-Path $s.OutDir "$prog.dxbc"
                Copy-Item -Path $kernelOut -Destination $progOut -Force
                $tsvLines += "$prog`t$($k.Name)`t$($k.Family)`t$($k.In)`t$($k.Out)`t$($k.TileH)`t$($k.ZSplit)`t$bytes`t$hash"
            }
            Write-Host ("ok   [{0}] {1,-18} ({2} bytes, sha256={3}...)" -f $s.Label, "$($k.Name).dxbc", $bytes, $hash.Substring(0, 12))
        }
        Set-Content -Path (Join-Path $s.OutDir "wmma_layers.tsv") -Value ($tsvLines -join "`n") -Encoding UTF8
        Write-Host "Built 16 unique D3D12 dot4 kernels (17 layer overrides) [$($s.Label)] into $($s.OutDir)"
    }

    Set-Content -Path $inputsStampPath -Value $inputsHash -NoNewline -Encoding ASCII
}

# Also build byte-identical motion-aware splat DXIL replacements (splat.1 / splat.2) into <Output>\..\replacements
$splatSource = Join-Path $PSScriptRoot "..\src\MfgPort\splat_motion_aware.hlsl"
if (Test-Path $splatSource) {
    $replOut = Join-Path (Split-Path -Path $Output -Parent) "replacements"
    New-Item -ItemType Directory -Path $replOut -Force | Out-Null
    foreach ($sv in $splatVariants) {
        $dxilOut = Join-Path $replOut "$($sv.Name).dxil"
        if ((Test-Path $dxilOut) -and
            ((Get-Item $dxilOut).LastWriteTimeUtc -ge (Get-Item $splatSource).LastWriteTimeUtc) -and
            ((Get-Item $dxilOut).LastWriteTimeUtc -ge $scriptTime)) { continue }
        $splatArgs = @(
            "-nologo",
            "-T", "cs_6_0",
            "-E", "main",
            "-O3",
            "-Qstrip_reflect",
            "-Qstrip_debug"
        ) + $sv.Defines + @("-Fo", $dxilOut, $splatSource)

        & $dxc @splatArgs
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path $dxilOut)) {
            throw "dxc.exe failed compiling $($sv.Name) (exit code $LASTEXITCODE)"
        }
        $sBytes = (Get-Item $dxilOut).Length
        $sHash = Get-FileSha256Hex $dxilOut
        Write-Host ("ok   {0,-28} ({1} bytes, sha256={2}...)" -f "$($sv.Name).dxil", $sBytes, $sHash.Substring(0, 12))
    }
}
