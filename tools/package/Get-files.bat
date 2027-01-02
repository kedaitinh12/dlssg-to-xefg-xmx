@echo off
rem SPDX-License-Identifier: GPL-3.0-or-later
rem
rem Gets the files that XeMFG may not hand on itself, from NVIDIA's and Intel's own pages on GitHub, and puts them where they belong.
rem Double-click it and choose. Or from a console: Get-files.bat streamline | dlss | xefg | all | remove | arc
rem
rem The rest of this file is the PowerShell script that does it. It starts only what is in this file, and checks every download by its SHA-256.
setlocal
set "XEMFG_SELF=%~f0"
set "XEMFG_ASK=%~1"
rem From a newer PowerShell this one would look for its commands in the wrong folders
set "PSModulePath="
powershell -NoLogo -NoProfile -ExecutionPolicy Bypass -Command "$t = [IO.File]::ReadAllText($env:XEMFG_SELF); & ([ScriptBlock]::Create($t.Substring($t.LastIndexOf('#SCRIPT#') + 8)))"
set "XEMFG_CODE=%ERRORLEVEL%"
if "%XEMFG_ASK%"=="" pause
exit /b %XEMFG_CODE%
#SCRIPT#

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue' # the bar makes Windows PowerShell many times slower
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
$edition = '@EDITION@' # OptiScaler or Standalone: the package's maker puts it here
$here = [IO.Path]::GetDirectoryName($env:XEMFG_SELF)
$mod = Join-Path $here 'custom\XeMFG XMX\dlssg'
$list = Join-Path $here 'Get-files.list.txt' # what was downloaded, for "remove"

# NVIDIA's DLSS SDK 310.9.16 and Intel's XeSS SDK 3.0.2, each at one commit, so that they are always the same files
$dlss = 'https://raw.githubusercontent.com/NVIDIA/DLSS/9981c6350dc58c0ce21f024fd65e31e851c31689/lib/Windows_x86_64/rel'
$xess = 'https://raw.githubusercontent.com/intel/xess/8fe81bdbbaf00b3c1b733fd0d830c333dc84e6f0'

function Say([string]$text, [string]$color = 'Gray') { Write-Host $text -ForegroundColor $color }

# By .NET, as some of PowerShell's own commands take the brackets in "a game [2024]" for a pattern
function Get-File([string]$url, [string]$to) {
    $client = New-Object Net.WebClient
    $client.Headers['User-Agent'] = 'XeMFG'
    try { $client.DownloadFile($url, $to) } finally { $client.Dispose() }
}
function Add-ToList([string]$name) { [IO.File]::AppendAllText($list, "$name`r`n") }

function Get-Sha256([string]$file) {
    $stream = [IO.File]::OpenRead($file)
    $sha = [Security.Cryptography.SHA256]::Create()
    try { [BitConverter]::ToString($sha.ComputeHash($stream)) -replace '-', '' } finally { $stream.Dispose(); $sha.Dispose() }
}

# A file that somebody else has put there stays as it is
function Get-One([string]$url, [string]$to, [string]$sha256) {
    $name = [IO.Path]::GetFileName($to)
    $mine = (Test-Path -LiteralPath $list) -and (@(Get-Content -LiteralPath $list) -contains $to.Substring($here.Length + 1))
    if (Test-Path -LiteralPath $to) {
        if ($sha256 -and (Get-Sha256 $to) -eq $sha256) { Say "  $name is there already"; return }
        if (-not $mine) { Say "  There is a $name already, another version. It stays. Delete it first if you want this one"; return }
    }
    Say "  $name ..."
    [IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($to)) | Out-Null
    $part = "$to.part"
    Get-File $url $part
    $is = Get-Sha256 $part
    if ($sha256 -and $is -ne $sha256) { Remove-Item -LiteralPath $part; throw "$name isn't the file that it should be (SHA-256 $is). Nothing was changed." }
    if (Test-Path -LiteralPath $to) { Remove-Item -LiteralPath $to -Force }
    [IO.File]::Move($part, $to)
    if (-not $mine) { Add-ToList $to.Substring($here.Length + 1) }
    Say "  $name is there" 'Green'
}

function Get-Dlss {
    Say "NVIDIA DLSS 310.9.16, from github.com/NVIDIA/DLSS. By downloading it you accept NVIDIA's license, which is put beside it." 'Cyan'
    $to = if ($edition -eq 'Standalone') { Join-Path $here 'XeMFG-SR' } else { $mod }
    Get-One "$dlss/nvngx_dlss.dll" (Join-Path $to 'nvngx_dlss.dll') 'D00B5B0AB29C3CA101B70C3A5ECB3A01B7EF33766A3383A28A18623083E6123E'
    if ($edition -ne 'Standalone') { Get-One "$dlss/nvngx_dlssd.dll" (Join-Path $to 'nvngx_dlssd.dll') 'B49435AE346F227FEAFE7BBE937D88277EA0EE7323975EC06488F377FDB46CEE' }
    Get-One 'https://raw.githubusercontent.com/NVIDIA/DLSS/9981c6350dc58c0ce21f024fd65e31e851c31689/LICENSE.txt' (Join-Path $here 'XeMFG-Guide\licenses\NVIDIA-DLSS.txt') ''
}

# What the package has for the matrix units of Intel's Arc graphics, with the files of NVIDIA's that it reads the networks from
function Copy-One([string]$from, [string]$to) {
    $name = [IO.Path]::GetFileName($to)
    $source = Join-Path $here $from
    if (-not (Test-Path -LiteralPath $source)) { throw "$from isn't here. Copy it from the package first." }
    if (Test-Path -LiteralPath $to) {
        if ((Get-Sha256 $to) -eq (Get-Sha256 $source)) { Say "  $name is there already" } else { Say "  There is a $name already, another version. It stays. Delete it first if you want this one" }
        return
    }
    [IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($to)) | Out-Null
    [IO.File]::Copy($source, $to)
    Add-ToList $to.Substring($here.Length + 1)
    Say "  $name is there" 'Green'
}

function Get-Arc {
    Say "For Intel Arc: NVIDIA DLSS 310.9.16 and 310.9.1, from github.com/NVIDIA/DLSS. By downloading it you accept NVIDIA's license, which is put beside it." 'Cyan'
    $to = if ($edition -eq 'Standalone') { Join-Path $here 'XeMFG-SR\arc' } else { Join-Path $here 'custom\Arc\dlss' }
    if ($edition -ne 'Standalone') {
        Copy-One 'Intel-Arc\dlss\nvngx.dll' (Join-Path $to 'nvngx.dll')
        Copy-One 'Intel-Arc\dlssd\nvngx_dlssd.dll' (Join-Path $here 'custom\Arc\dlssd\nvngx_dlssd.dll')
        # Ray reconstruction asks for this version, and for this name beside it
        Get-One 'https://raw.githubusercontent.com/NVIDIA/DLSS/374959484e79a640feaba44c93ac8cfb0a03f5b5/lib/Windows_x86_64/rel/nvngx_dlssd.dll' (Join-Path $here 'custom\Arc\dlssd\dlssd-def.dll') '4BC7EA5FCB2F32CF86BC2CB072E8D2860914A0BE511CBDCB2FC206C1D9D83B80'
    }
    Get-One "$dlss/nvngx_dlss.dll" (Join-Path $to 'nvngx_dlss.dll') 'D00B5B0AB29C3CA101B70C3A5ECB3A01B7EF33766A3383A28A18623083E6123E'
    Get-One 'https://raw.githubusercontent.com/NVIDIA/DLSS/9981c6350dc58c0ce21f024fd65e31e851c31689/LICENSE.txt' (Join-Path $here 'XeMFG-Guide\licenses\NVIDIA-DLSS.txt') ''
}

function Get-XeFg {
    Say "Intel XeFG 1.3.1, from github.com/intel/xess. By downloading it you accept Intel's license, which is put beside it." 'Cyan'
    Get-One "$xess/bin/libxess_fg.dll" (Join-Path $here 'libxess_fg.dll') 'EC5E0C65E075570C6EDE72618BB666D0BE0C2E10B2EA9762C0FE8CB8E375AB27'
    Get-One "$xess/LICENSE.txt" (Join-Path $here 'XeMFG-Guide\licenses\Intel-XeFG.txt') '784BE42C39A4A4D03CF85D88E15E59D75828FCA773CE45B8DBFFFBD7EAF208DF'
}

# Its newest release. GitHub's API also has the hash, but answers an address only so often an hour
function Find-Streamline {
    try {
        $release = Invoke-RestMethod -UseBasicParsing -Uri 'https://api.github.com/repos/NVIDIA-RTX/Streamline/releases/latest' -Headers @{ 'User-Agent' = 'XeMFG' }
        $asset = $release.assets | Where-Object { $_.name -match '^streamline-sdk-v[0-9.]+\.zip$' } | Select-Object -First 1
        if ($asset) { return @{ Tag = $release.tag_name; Name = $asset.name; Url = $asset.browser_download_url; Sha256 = "$($asset.digest)" -replace '^sha256:', '' } }
    } catch { Say "  GitHub's API doesn't answer ($($_.Exception.Message)), so the page is asked" }
    $request = [Net.WebRequest]::Create('https://github.com/NVIDIA-RTX/Streamline/releases/latest')
    $request.AllowAutoRedirect = $false
    $request.UserAgent = 'XeMFG'
    $answer = $request.GetResponse()
    $tag = ("$($answer.Headers['Location'])" -split '/')[-1]
    $answer.Close()
    if ($tag -notmatch '^v[0-9.]+$') { throw "Streamline's newest release can't be found" }
    @{ Tag = $tag; Name = "streamline-sdk-$tag.zip"; Url = "https://github.com/NVIDIA-RTX/Streamline/releases/download/$tag/streamline-sdk-$tag.zip"; Sha256 = '' }
}

function Get-Streamline {
    Say "NVIDIA Streamline, the newest release of github.com/NVIDIA-RTX/Streamline, into the folder streamline" 'Cyan'
    $found = Find-Streamline
    $zip = Join-Path ([IO.Path]::GetTempPath()) ('xemfg-' + [Guid]::NewGuid().ToString('N') + '.zip')
    try {
        Say "  $($found.Name), nearly 300 MB ..."
        Get-File $found.Url $zip
        if ($found.Sha256 -and (Get-Sha256 $zip) -ne $found.Sha256) { throw "$($found.Name) didn't arrive whole. Try again." }
        Add-Type -AssemblyName System.IO.Compression, System.IO.Compression.FileSystem
        $archive = [IO.Compression.ZipFile]::OpenRead($zip)
        try {
            # Only the dlls for games, which are in bin\x64, and the licenses
            $files = @($archive.Entries | Where-Object { ($_.FullName -replace '\\', '/') -match '(^|/)bin/x64/[^/]+\.(dll|license\.txt)$|(^|/)bin/x64/[^/]*license[^/]*\.txt$|^[^/]*license[^/]*\.txt$' })
            if (-not ($files.Name -contains 'sl.interposer.dll')) { throw "$($found.Name) hasn't got its dlls where they used to be" }
            $to = Join-Path $here 'streamline'
            [IO.Directory]::CreateDirectory($to) | Out-Null
            foreach ($file in $files) {
                [IO.Compression.ZipFileExtensions]::ExtractToFile($file, (Join-Path $to $file.Name), $true)
                Add-ToList "streamline\$($file.Name)"
            }
        } finally { $archive.Dispose() }
        Say "  Streamline $($found.Tag): $(@($files | Where-Object { $_.Name -like '*.dll' }).Count) dlls are there" 'Green'
    } finally { if (Test-Path -LiteralPath $zip) { Remove-Item -LiteralPath $zip -Force } }
}

# Only what is on the list, and nothing outside of this folder
function Remove-All {
    if (-not (Test-Path -LiteralPath $list)) { Say 'Nothing was downloaded here.'; return }
    $root = [IO.Path]::GetFullPath($here).TrimEnd('\', '/') + [IO.Path]::DirectorySeparatorChar
    foreach ($line in (Get-Content -LiteralPath $list | Sort-Object -Unique)) {
        $file = [IO.Path]::GetFullPath((Join-Path $here $line))
        if ($file.StartsWith($root, [StringComparison]::OrdinalIgnoreCase) -and (Test-Path -LiteralPath $file -PathType Leaf)) { Remove-Item -LiteralPath $file -Force; Say "  deleted $line" }
    }
    Remove-Item -LiteralPath $list
    foreach ($folder in 'streamline', 'custom\Arc\dlss', 'custom\Arc\dlssd', 'custom\Arc') {
        $empty = Join-Path $here $folder
        if ((Test-Path -LiteralPath $empty) -and -not (Get-ChildItem -LiteralPath $empty)) { Remove-Item -LiteralPath $empty }
    }
}

$choices = if ($edition -eq 'Standalone') { [ordered]@{ '1' = 'xefg'; '2' = 'dlss'; '3' = 'all'; '4' = 'remove'; '5' = 'arc' } } else { [ordered]@{ '1' = 'streamline'; '2' = 'dlss'; '3' = 'xefg'; '4' = 'all'; '5' = 'remove'; '6' = 'arc' } }
$says = @{
    streamline = "NVIDIA Streamline    for games with DLSS Frame Generation by Streamline"
    dlss       = if ($edition -eq 'Standalone') { "NVIDIA DLSS          for super resolution by DLSS: RTX cards, and a Radeon with OpenSR" } else { "NVIDIA DLSS          to change a game's DLSS, and for OpenRR" }
    xefg       = if ($edition -eq 'Standalone') { "Intel XeFG           makes the frames. Take this one" } else { "Intel XeFG           only if libxess_fg.dll is missing beside OptiScaler" }
    all        = "All of the above"
    arc        = if ($edition -eq 'Standalone') { "Intel Arc            what DLSS needs on an Arc" } else { "Intel Arc            FSR 4, DLSS and ray reconstruction on an Arc, for OptiScaler's menu. Not for other cards" }
    remove     = "Delete what was downloaded here"
}
$ask = "$env:XEMFG_ASK".ToLowerInvariant()
if (-not $ask) {
    Say "XeMFG, $edition edition: files of NVIDIA and Intel" 'Cyan'
    Say ''
    foreach ($c in $choices.GetEnumerator()) { Say "  [$($c.Key)] $($says[$c.Value])" 'White' }
    Say ''
    $ask = $choices["$(Read-Host 'Your choice, or Enter to leave')".Trim()]
    if (-not $ask) { return }
}
try {
    if ($ask -notin $choices.Values) { throw "There is no choice '$ask'. There are: $($choices.Values -join ', ')" }
    if ($ask -eq 'remove') { Remove-All }
    if ($ask -in 'xefg', 'all') { Get-XeFg }
    if ($ask -in 'dlss', 'all') { Get-Dlss }
    if ($ask -eq 'arc') { Get-Arc }
    if ($ask -in 'streamline', 'all' -and $edition -ne 'Standalone') { Get-Streamline }
    Say 'Done.' 'Green'
} catch {
    Say "It didn't work: $($_.Exception.Message)" 'Red'
    exit 1
}
