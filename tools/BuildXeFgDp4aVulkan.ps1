param(
    [Parameter(Mandatory = $true)][string]$Output,
    [string]$Dxc = "",
    [string]$SpirvToolsDir = ""
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot "Sha256Helper.ps1")

$root = Split-Path $PSScriptRoot -Parent
$glslang = Join-Path $root 'third_party/glslang/glslang.exe'
$pin = Join-Path $root 'third_party/glslang/SHA256.txt'
if (-not (Test-Path $glslang -PathType Leaf)) { throw "Required compiler missing: $glslang" }
$expected = ((Get-Content $pin -Raw).Trim() -split '\s+')[0]
if ($expected -notmatch '^[0-9a-fA-F]{64}$') { throw 'Invalid glslang SHA-256 pin' }
if ((Get-FileSha256Hex $glslang) -ne $expected.ToLowerInvariant()) { throw 'glslang SHA-256 mismatch' }

if (-not $Dxc) { $Dxc = $env:DXC110 }
if (-not $Dxc) { $Dxc = (Get-Command dxc.exe -ErrorAction SilentlyContinue).Source }
if (-not $Dxc) {
    $Dxc = Get-ChildItem -Path "${env:ProgramFiles(x86)}\Windows Kits\10\bin" -Recurse -Filter dxc.exe -ErrorAction SilentlyContinue |
        Where-Object { $_.FullName -match "\\x64\\dxc\.exe$" } | Sort-Object FullName -Descending | Select-Object -First 1 -ExpandProperty FullName
}
if (-not $Dxc -or -not (Test-Path $Dxc -PathType Leaf)) { throw "dxc.exe not found for Vulkan DP4A build" }

$searchDirs = @()
if ($SpirvToolsDir) { $searchDirs += $SpirvToolsDir }
if ($env:SPIRV_TOOLS_BIN) { $searchDirs += $env:SPIRV_TOOLS_BIN }
if ($env:VULKAN_SDK) { $searchDirs += (Join-Path $env:VULKAN_SDK "Bin") }

function Resolve-SpirvTool([string]$exeName) {
    foreach ($d in $searchDirs) {
        if ($d) {
            $cand = Join-Path $d $exeName
            if (Test-Path $cand -PathType Leaf) { return $cand }
        }
    }
    $cmd = Get-Command $exeName -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    throw "$exeName not found (checked SpirvToolsDir, SPIRV_TOOLS_BIN, VULKAN_SDK\Bin, PATH)"
}

$spirvOpt = Resolve-SpirvTool 'spirv-opt.exe'
$spirvVal = Resolve-SpirvTool 'spirv-val.exe'

Write-Host "Vulkan DP4A tools:"
Write-Host "  glslang:   $glslang"
Write-Host "  dxc:       $Dxc"
Write-Host "  spirv-opt: $spirvOpt"
Write-Host "  spirv-val: $spirvVal"

python (Join-Path $PSScriptRoot 'BuildXeFgDp4aVulkan.py') `
    --glslang $glslang `
    --dxc $Dxc `
    --spirv-opt $spirvOpt `
    --spirv-val $spirvVal `
    --output $Output
if ($LASTEXITCODE -ne 0) { throw "Vulkan DP4A SPIR-V build failed (exit code $LASTEXITCODE)" }

python (Join-Path $root 'tests/vulkan_runtime/check_dp4a_vulkan_manifest.py') --output $Output
if ($LASTEXITCODE -ne 0) { throw "Vulkan DP4A manifest verification failed (exit code $LASTEXITCODE)" }
