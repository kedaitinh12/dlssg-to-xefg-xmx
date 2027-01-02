@echo off
rem SPDX-License-Identifier: GPL-3.0-only
rem
rem Puts XeMFG into a game, looks whether everything is there, and takes it out again.
rem Double-click it and choose, or drag the game's folder onto it. Or from a console: Setup.bat install | driver | check | undo ["the game's folder"]
rem
rem How OptiScaler.ini is changed (only what has to be, what the player chose stays, a backup, a record for the way back) and how OptiScaler is found are after d4r,
rem packaging/windows/optiscaler_plugin.ps1, plugin.settings and d4r-check.ps1, Copyright 2026 countervolts and the d4r contributors, GPL-3.0-only.
rem
rem The rest of this file is the PowerShell script that does it. It starts only what is in this file, and downloads nothing.
setlocal
set "XEMFG_SELF=%~f0"
set "XEMFG_ASK=%~1"
set "XEMFG_GAME=%~2"
rem From a newer PowerShell this one would look for its commands in the wrong folders
set "PSModulePath="
powershell -NoLogo -NoProfile -ExecutionPolicy Bypass -Command "$t = [IO.File]::ReadAllText($env:XEMFG_SELF); & ([ScriptBlock]::Create($t.Substring($t.LastIndexOf('#SCRIPT#') + 8)))"
set "XEMFG_CODE=%ERRORLEVEL%"
if "%XEMFG_ASK%"=="" pause
if exist "%XEMFG_ASK%" pause
exit /b %XEMFG_CODE%
#SCRIPT#

$ErrorActionPreference = 'Stop'
$edition = '@EDITION@' # OptiScaler or Standalone: the package's maker puts it here
$alone = $edition -eq 'Standalone'
$here = [IO.Path]::GetDirectoryName($env:XEMFG_SELF)
$name = 'XeMFG XMX' # the folder in custom, by which OptiScaler knows the mod
$mod = "custom\$name\dlssg"
$dll = 'dlssg_to_xefg_intel_is_better.dll'
$loader = 'plugins\dlssg_to_xefg_loader.asi'
$packList = 'XeMFG-Guide\files.txt'  # the package's own files: size, tab, name. make_packages.sh writes it
$got = 'Get-files.list.txt'          # what Get-files.bat has downloaded
$record = 'XeMFG-Setup.txt'          # beside OptiScaler.ini: key, what Setup wrote, what was there before
$none = '<none>'
$bytes = [Text.Encoding]::GetEncoding(28591) # every byte is one character, so that the ini is written back as it was, whatever its encoding
$utf8 = New-Object Text.UTF8Encoding $false
$script:missing = 0

function Say([string]$text, [string]$color = 'Gray') { Write-Host $text -ForegroundColor $color }
function Ok([string]$text) { Say "  ok       $text" }
function Bad([string]$text) { Say "  MISSING  $text" 'Yellow'; $script:missing++ }
function Note([string]$text) { Say "  note     $text" }
# By .NET, as some of PowerShell's own commands take the brackets in "a game [2024]" for a pattern
function At([string]$dir, [string]$path) { [IO.Path]::GetFullPath([IO.Path]::Combine($dir, $path)) }
function Is-File([string]$path) { [IO.File]::Exists($path) }
function Is-Dir([string]$path) { [IO.Directory]::Exists($path) }
function Is-Same([string]$a, [string]$b) { $a.TrimEnd('\') -eq $b.TrimEnd('\') }
function Is-Inside([string]$path, [string]$dir) { $path.StartsWith($dir.TrimEnd('\') + '\', [StringComparison]::OrdinalIgnoreCase) }

# ---- OptiScaler.ini

function Read-Ini([string]$file) {
    $data = [IO.File]::ReadAllBytes($file)
    if ($data.Length -ge 2 -and ($data[0] -eq 0xFF -or $data[0] -eq 0xFE)) { throw 'OptiScaler.ini is saved as UTF-16, which OptiScaler cannot read. Save it as UTF-8 and try again' }
    , [Collections.Generic.List[string]]($bytes.GetString($data) -split "`n")
}
function Find-Key($lines, [string]$id) { # the key's line, the last line of its section, and its value
    $section, $key = $id -split '\.', 2
    $in = ''
    $found = @{ Line = -1; After = -1; Value = $null }
    for ($i = 0; $i -lt $lines.Count; $i++) {
        $line = $lines[$i].TrimStart([char]0xEF, [char]0xBB, [char]0xBF).Trim()
        if (-not $line -or $line[0] -eq ';' -or $line[0] -eq '#') { continue }
        if ($line[0] -eq '[') { $in = $line.Substring(1).Split(']')[0].Trim() } elseif ($in -eq $section) {
            $at = $line.IndexOf('=')
            if ($at -gt 0 -and $line.Substring(0, $at).Trim() -eq $key) { $found.Line = $i; $found.Value = $utf8.GetString($bytes.GetBytes($line.Substring($at + 1).Trim())) }
        }
        if ($in -eq $section) { $found.After = $i }
    }
    $found
}
function Get-Key($lines, [string]$id) { (Find-Key $lines $id).Value }
function Is-Auto([string]$value) { -not $value -or $value -eq 'auto' } # also a key that isn't there
function Set-Key($lines, [string]$id, [string]$value) {
    $section, $key = $id -split '\.', 2
    $found = Find-Key $lines $id
    $value = $bytes.GetString($utf8.GetBytes($value))
    $end = if ($lines[0].EndsWith("`r")) { "`r" } else { '' }
    if ($found.Line -ge 0) {
        if ($value -eq $none) { $lines.RemoveAt($found.Line) } else { $lines[$found.Line] = [regex]::Match($lines[$found.Line], '^[^=]*=[ \t]*').Value + $value + $(if ($lines[$found.Line].EndsWith("`r")) { "`r" } else { '' }) }
    } elseif ($value -ne $none) {
        $at = $found.After + 1
        $new = @("$key=$value")
        if ($found.After -lt 0) { $at = $lines.Count; $new = @("[$section]") + $new }
        if ($at -eq $lines.Count) { # the last line has no end of its own, and is empty after a line that has one
            if ($lines[$at - 1] -eq '') { $at-- } else { $lines[$at - 1] += $end; $lines.Add('') }
        }
        for ($i = 0; $i -lt $new.Count; $i++) { $lines.Insert($at + $i, $new[$i] + $end) }
    }
}
function Write-Ini([string]$file, $lines) {
    $was = [IO.File]::GetAttributes($file)
    if ($was -band [IO.FileAttributes]::ReadOnly) { [IO.File]::SetAttributes($file, [IO.FileAttributes]::Normal) }
    try { [IO.File]::WriteAllBytes($file, $bytes.GetBytes($lines -join "`n")) } finally { [IO.File]::SetAttributes($file, $was) }
}
function Read-Record([string]$game) {
    $file = At $game $record
    if (Is-File $file) { foreach ($line in [IO.File]::ReadAllLines($file)) { $key, $ours, $before = $line -split "`t", 3; if ($before) { @{ Key = $key; Ours = $ours; Before = $before } } } }
}
# Takes back what Setup wrote. What has been changed since is the player's, and stays
function Undo-Keys($lines, [string]$game, [bool]$tell) {
    foreach ($row in @(Read-Record $game)) {
        $is = Get-Key $lines $row.Key
        if ($is -eq $row.Ours) { Set-Key $lines $row.Key $row.Before; if ($tell) { Say "  $($row.Key): $is -> $($row.Before)" } }
        elseif ($tell -and -not (Is-Auto $is)) { Say "  $($row.Key)=$is stays, it was changed after Setup" }
    }
}

# ---- The game, OptiScaler and the package

$optiNames = 'dxgi.dll', 'winmm.dll', 'version.dll', 'dbghelp.dll', 'd3d12.dll', 'wininet.dll', 'winhttp.dll', 'OptiScaler.asi', 'OptiScaler.dll'
function Read-Text([string]$file) {
    $stream = [IO.File]::Open($file, 'Open', 'Read', 'ReadWrite, Delete')
    try { $data = New-Object byte[] $stream.Length; $read = 0; while ($read -lt $data.Length) { $n = $stream.Read($data, $read, $data.Length - $read); if ($n -le 0) { break }; $read += $n } } finally { $stream.Dispose() }
    $bytes.GetString($data)
}
function Has([string]$text, [string]$what) { $text.IndexOf($what, [StringComparison]::Ordinal) -ge 0 }
# It is only read. What it knows is seen by the names in it: OptiPluginInit is what it looks for in a plugin, the others are names in its ini
function Find-OptiScaler([string]$dir) {
    $old = $null
    foreach ($file in $optiNames) {
        $file = At $dir $file
        if (-not (Is-File $file)) { continue }
        $text = Read-Text $file
        if (-not (Has $text 'OptiScaler')) { continue }
        $is = @{ File = $file; Plugins = ((Has $text 'OptiPluginInit') -and (Has $text 'FGNvngxReplacement')); Nvngx = (Has $text 'NvngxFG'); FlipMeter = (Has $text 'FlipMeter') }
        if ($is.Plugins) { return $is }
        if (-not $old) { $old = $is }
    }
    $old
}
# As OptiScaler does it: [Libraries] OptiDllPath, or the folder OptiScaler. If that isn't there, the folder that OptiScaler is in
function Find-Main([string]$game, $lines) {
    $value = Get-Key $lines 'Libraries.OptiDllPath'
    if (Is-Auto $value) { $value = 'OptiScaler' }
    $dir = At $game $value
    if (Is-Dir $dir) { $dir.TrimEnd('\') } else { $game }
}
function Find-Exe([string]$dir) { # the biggest one is the game
    [IO.Directory]::GetFiles($dir, '*.exe') | Where-Object { [IO.Path]::GetFileName($_) -notmatch '^(XeMFG-|unins|setup|install|vc_?redist|dxsetup|crash)|crash(handler|report|pad)|launcher' } |
        Sort-Object { (New-Object IO.FileInfo $_).Length } -Descending | Select-Object -First 1
}
function Get-Bits([string]$exe) {
    $stream = [IO.File]::Open($exe, 'Open', 'Read', 'ReadWrite, Delete')
    try {
        $reader = New-Object IO.BinaryReader $stream
        $stream.Position = 0x3C
        $stream.Position = $reader.ReadUInt32() + 4
        switch ($reader.ReadUInt16()) { 0x8664 { 64 } 0x14C { 32 } default { 0 } }
    } catch [IO.EndOfStreamException] { 0 } finally { $stream.Dispose() }
}
function Is-Game([string]$dir) { if ($alone) { [bool](Find-Exe $dir) } else { Is-File (At $dir 'OptiScaler.ini') } }
function Find-Game {
    $what = if ($alone) { "game's .exe" } else { 'OptiScaler.ini' }
    $path = $given
    while ($true) {
        if ($path) {
            $path = At (Get-Location -PSProvider FileSystem).ProviderPath $path.Trim([char[]]" `"")
            if (Is-File $path) { $path = [IO.Path]::GetDirectoryName($path) }
            if ((Is-Dir $path) -and (Is-Game $path)) { return $path.TrimEnd('\') }
            if (-not $alone -and (Is-Dir $path)) {
                $found = @(Get-ChildItem -LiteralPath $path -Recurse -Depth 6 -Filter 'OptiScaler.ini' -File -Force -ErrorAction SilentlyContinue)
                if ($found.Count -eq 1) { return $found[0].DirectoryName }
            }
            $why = "There is no $what in $path"
        } else {
            foreach ($dir in $here, [IO.Path]::GetDirectoryName($here)) { if ($dir -and (Is-Game $dir) -and ($dir -eq $here -or -not $alone)) { return $dir.TrimEnd('\') } }
            $why = "There is no $what beside this file"
        }
        if (-not $alone) { $why += '. Install OptiScaler into the game first, and start the game once' }
        if (-not $asks) { throw $why }
        Say "  $why" 'Yellow'
        $path = Read-Host "Drag the folder with the $what into this window and press Enter, or only Enter to leave"
        if (-not $path) { exit 1 }
    }
}
# Does the game bring DLSS Frame Generation? OptiScaler's own Streamline, and what belongs to the mod, don't count
function Has-OwnFg([string]$game, [string]$main) {
    $root = $game
    if ($game -match '\\Binaries\\(Win64|WinGDK)$') { # Unreal: its plugins are beside Binaries, and in Engine
        $root = [IO.Path]::GetDirectoryName([IO.Path]::GetDirectoryName($game))
        $above = [IO.Path]::GetDirectoryName($root)
        if ($above -and (Is-Dir (At $above 'Engine'))) { $root = $above }
    }
    $ours = foreach ($dir in $main, $game, $here) { foreach ($sub in 'streamline', 'custom', 'plugins', 'OptiScaler') { At $dir $sub } }
    foreach ($file in 'nvngx_dlssg.dll', 'sl.dlss_g.dll') {
        foreach ($found in @(Get-ChildItem -LiteralPath $root -Recurse -Filter $file -File -Force -ErrorAction SilentlyContinue)) {
            if (-not ($ours | Where-Object { Is-Inside $found.FullName $_ })) { return $true }
        }
    }
    $false
}
function Read-Pack([string]$dir) {
    $file = At $dir $packList
    if (Is-File $file) { foreach ($line in [IO.File]::ReadAllLines($file)) { $size, $path = $line -split "`t", 2; if ($path) { @{ Size = [long]$size; Path = $path } } }; @{ Size = -1; Path = $packList } }
}
function Assert-Closed([string]$to) {
    foreach ($file in "$mod\$dll", $loader, 'XeMFG-Host.exe', 'XeMFG-Standalone64.asi', 'XeMFG-Standalone32.asi') {
        $file = At $to $file
        if (-not (Is-File $file)) { continue }
        [IO.File]::SetAttributes($file, [IO.FileAttributes]::Normal)
        try { [IO.File]::Open($file, 'Open', 'ReadWrite', 'None').Dispose() } catch [IO.IOException] { throw "$([IO.Path]::GetFileName($file)) is in use. Close the game, and try again" }
    }
}
function Remove-Empty([string]$root, $paths) { # the folders of these files, where nothing is left in them
    $dirs = @{}
    foreach ($path in $paths) { for ($d = [IO.Path]::GetDirectoryName($path); $d; $d = [IO.Path]::GetDirectoryName($d)) { $dirs[$d] = 1 } }
    foreach ($d in $dirs.Keys | Sort-Object Length -Descending) { $d = At $root $d; if ((Is-Dir $d) -and -not [IO.Directory]::GetFileSystemEntries($d).Length) { [IO.Directory]::Delete($d) } }
}
# The package to where the game or OptiScaler looks for it. Out of the game's own folder it is moved, so that it isn't there twice
function Copy-Pack($pack, [string]$to, [string]$game, [string[]]$not) {
    if (Is-Same $here $to) { return }
    if (-not (Is-File (At $here "$mod\$dll"))) { if (Is-File (At $to "$mod\$dll")) { return }; throw 'The mod is missing beside this file. Unpack the whole zip, and start Setup.bat from there' }
    if (-not $pack) { throw "$packList is missing. Unpack the whole zip, and start Setup.bat from there" }
    $move = Is-Same $here $game
    $paths = @($pack | ForEach-Object { $_.Path }) + @(if (Is-File (At $here $got)) { [IO.File]::ReadAllLines((At $here $got)); $got })
    $n = 0
    foreach ($path in $paths | Sort-Object -Unique) {
        $from = At $here $path
        $file = At $to $path
        if ($path -in $not -or -not (Is-Inside $from $here) -or -not (Is-File $from)) { continue }
        if ($path -eq 'XeMFG-Standalone.ini' -and (Is-File $file)) { continue } # the player's settings
        [IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($file)) | Out-Null
        if (Is-File $file) { [IO.File]::SetAttributes($file, [IO.FileAttributes]::Normal) }
        if ($move -and $path -ne 'Setup.bat') { if (Is-File $file) { [IO.File]::Delete($file) }; [IO.File]::Move($from, $file) } else { [IO.File]::Copy($from, $file, $true) }
        $n++
    }
    if ($move) { Remove-Empty $here $paths }
    Say "  $n files $(if ($move) { 'moved' } else { 'copied' }) to $to"
}
function Remove-Pack($pack, [string]$to) {
    $downloads = Is-File (At $to $got)
    $n = 0
    foreach ($path in $pack | ForEach-Object { $_.Path }) {
        $file = At $to $path
        if (-not (Is-Inside $file $to) -or -not (Is-File $file) -or $file -eq $env:XEMFG_SELF -or $path -eq 'XeMFG-Standalone.ini' -or ($downloads -and $path -eq 'Get-files.bat')) { continue }
        [IO.File]::SetAttributes($file, [IO.FileAttributes]::Normal)
        [IO.File]::Delete($file)
        $n++
    }
    Remove-Empty $to ($pack | ForEach-Object { $_.Path })
    Say "  $n files of XeMFG deleted in $to"
    if ($downloads) { Say "  What Get-files.bat downloaded is still there. Its choice 'remove' deletes it" }
    foreach ($left in "custom\$name", 'XeMFG-Standalone.ini') { $left = At $to $left; if ((Is-Dir $left) -or (Is-File $left)) { Say "  Left for you: $left, with your own files and settings" } }
}
function Test-Pack($pack, [string]$to, [string[]]$not) {
    if (-not $pack) { Note "$packList is missing, so it can't be seen whether every file is there"; return }
    $wrong = @(foreach ($file in $pack) {
        if ($file.Path -in $not) { continue }
        $is = New-Object IO.FileInfo (At $to $file.Path)
        if (-not $is.Exists -or ($is.Length -ne $file.Size -and $file.Size -ge 0 -and $file.Path -notlike '*.ini')) { $file.Path }
    })
    if (-not $wrong) { Ok "all of the package's $(@($pack).Count) files" } else {
        Bad "$($wrong.Count) of the package's files are missing or not whole: $(($wrong | Select-Object -First 4) -join ', ')$(if ($wrong.Count -gt 4) { ' ...' }). Unpack the zip again. If they vanish, look into the antivirus program's quarantine"
    }
}

# ---- The edition for OptiScaler

function Install-Plugin([string]$game, [bool]$driver) {
    $opti = Find-OptiScaler $game
    if (-not $opti) { throw "There is an OptiScaler.ini in $game, but no OptiScaler. Install OptiScaler 0.10 or a nightly build first" }
    if (-not $opti.Plugins) { throw "$([IO.Path]::GetFileName($opti.File)) is an OptiScaler that is too old for this mod. Get version 0.10 or a nightly build of 2026-11-04 or later" }
    if ($driver -and -not $opti.FlipMeter) { throw "This OptiScaler doesn't have the output Flip Meter yet. Get the newest nightly build" }
    $ini = At $game 'OptiScaler.ini'
    $lines = Read-Ini $ini
    $main = Find-Main $game $lines
    Assert-Closed $main
    $pack = @(Read-Pack $here)
    if (-not $pack) { $pack = @(Read-Pack $main) }
    Copy-Pack $pack $main $game @()

    $old = @(Read-Record $game)
    Undo-Keys $lines $game $false # so that another choice starts from what was there first
    $set = [ordered]@{ 'Plugins.LoadAsiPlugins' = 'true' } # the one that has to be: older nightly builds take auto for false
    if (Is-Auto (Get-Key $lines 'FrameGen.FGNvngxReplacement')) { $set['FrameGen.FGNvngxReplacement'] = $name }
    $free = -not ('FGInput', 'FGOutput' | Where-Object { $is = Get-Key $lines "FrameGen.$_"; -not (Is-Auto $is) -and $is -ne 'nofg' })
    if ($driver) { # asked for, so it goes over what was there
        $set['FrameGen.FGNvngxReplacement'] = $name
        $set['FrameGen.FGInput'] = 'dlssg'
        $set['FrameGen.FGOutput'] = 'flipmeter'
        $set['FrameGen.Enabled'] = 'auto'
        $set['fakenvapi.LowLatencyOutput'] = '3'
    } elseif (-not $free) { Say '  The frame generation that is chosen in OptiScaler stays' }
    elseif (Has-OwnFg $game $main) {
        if ($opti.Nvngx) { Say '  The game has DLSS Frame Generation: XeMFG takes its place'; $set['FrameGen.FGInput'] = 'nvngxfg'; $set['FrameGen.FGOutput'] = 'nofg' }
        else { Say "  The game has DLSS Frame Generation. Choose it in OptiScaler's menu, guide 00 says how" }
    } else {
        Say "  No DLSS Frame Generation was found in the game: XeMFG gets its pictures from the game's upscaler"
        $set['FrameGen.FGInput'] = 'upscaler'
        $set['FrameGen.FGOutput'] = 'dlssg'
        $set['FrameGen.Enabled'] = 'true'
    }
    $rows = @(foreach ($key in $set.Keys) {
        $before = Get-Key $lines $key
        if ($null -eq $before) { $before = $none } elseif ($before -eq '') { $before = 'auto' }
        if ($before -eq $set[$key] -or ($set[$key] -in 'auto', 'nofg' -and ((Is-Auto $before) -or $before -eq $none))) { continue }
        Set-Key $lines $key $set[$key]
        Say "  OptiScaler.ini: $key=$($set[$key]) (was $before)"
        "$key`t$($set[$key])`t$before"
    })
    if (-not $old) { [IO.File]::Copy($ini, "$ini.before-XeMFG", $true); [IO.File]::SetAttributes("$ini.before-XeMFG", [IO.FileAttributes]::Normal) }
    Write-Ini $ini $lines
    if ($rows) { Say '  OptiScaler.ini as it was before is OptiScaler.ini.before-XeMFG' }
    if ($rows) { [IO.File]::WriteAllLines((At $game $record), [string[]]$rows) } elseif (Is-File (At $game $record)) { [IO.File]::Delete((At $game $record)) }
    Say "XeMFG is in $main" 'Green'
}

function Test-Plugin([string]$game) {
    Say "XeMFG in $game" 'Cyan'
    $opti = Find-OptiScaler $game
    if (-not $opti) { Bad 'OptiScaler itself' } elseif (-not $opti.Plugins) { Bad 'an OptiScaler that knows plugins: version 0.10 or a nightly build of 2026-11-04 or later' } else { Ok "OptiScaler ($([IO.Path]::GetFileName($opti.File)))" }
    $lines = Read-Ini (At $game 'OptiScaler.ini')
    $main = Find-Main $game $lines
    $folder = Get-Key $lines 'FrameGen.FGNvngxReplacement'
    if (Is-File (At $main "$mod\$dll")) { Ok "the mod, $(At $main $mod)" } else {
        $there = @($game, $here | Where-Object { Is-File (At $_ "$mod\$dll") })
        if ($there) { Bad "the mod in $(At $main 'custom'), where OptiScaler looks for it. It is in $(At $there[0] 'custom'): start Setup.bat there and choose install" } else { Bad "the mod, $(At $main $mod)" }
    }
    $dir = At $main $mod
    if (Is-Dir $dir) {
        $first = [IO.Directory]::GetFiles($dir, '*.dll') | ForEach-Object { [IO.Path]::GetFileName($_) } | Sort-Object | Select-Object -First 1
        if ($first -and $first -ne $dll) { Bad "the mod as the first dll in $dir. OptiScaler takes the first one, and that is $first. Move it away" }
        $pack = @(Read-Pack $main)
        Test-Pack $pack $main @('Setup.bat', 'Get-files.bat', 'Get-files.sh')
    }
    if ($folder -eq $name) { Ok "FGNvngxReplacement=$name" } else { Bad "FGNvngxReplacement=$name in [FrameGen]. It is '$folder', so OptiScaler takes another mod, or none" }
    $plugins = Get-Key $lines 'Plugins.Path'
    if (-not (Is-Auto $plugins) -and (Is-Dir (At $game $plugins)) -and -not (Is-Same (At $game $plugins) (At $main 'plugins'))) { Bad "the loader where OptiScaler looks: [Plugins] Path is $plugins. Set it to auto" }
    elseif (Is-File (At $main $loader)) { Ok 'the loader for Vulkan games and the output XeFG' } else { Bad "$loader in $main" }
    if ((Get-Key $lines 'Plugins.LoadAsiPlugins') -ne 'true') { Bad 'LoadAsiPlugins=true in [Plugins]. Vulkan games and the output XeFG need it' }

    $in = "$(Get-Key $lines 'FrameGen.FGInput')".ToLowerInvariant()
    $out = "$(Get-Key $lines 'FrameGen.FGOutput')".ToLowerInvariant()
    $streamline = $in -eq 'upscaler' -and $out -eq 'dlssg'
    if ($in -eq 'nvngxfg') { Ok "the game's own DLSS Frame Generation (FGInput=nvngxfg). Turn it on in the game" }
    elseif ($out -eq 'flipmeter') {
        if ($in -eq 'dlssg') { Ok "AMD's driver times the frames (FGOutput=flipmeter). Guide 05 has the rest" } else { Bad 'FGInput=dlssg, which the output Flip Meter needs' }
        if ((Get-Key $lines 'fakenvapi.LowLatencyOutput') -ne '3') { Bad 'LowLatencyOutput=3 (Anti-Lag 2) in [fakenvapi]. The output Flip Meter needs it' }
        $cards = @(try { Get-CimInstance Win32_VideoController | ForEach-Object { $_.Name } } catch { })
        if ($cards -and -not ($cards -match 'RX 90\d\d')) { Note "the output Flip Meter needs a Radeon RX 9000. Here is: $($cards -join ', ')" }
    } elseif (((Is-Auto $in) -or $in -eq 'nofg') -and ((Is-Auto $out) -or $out -eq 'nofg')) { Bad 'a frame generation. None is chosen, install chooses one' }
    else { Ok "FGInput=$in, FGOutput=$out" }
    if ($streamline) {
        $lost = @('sl.interposer.dll', 'sl.common.dll', 'sl.dlss_g.dll' | Where-Object { -not (Is-File (At $main "streamline\$_")) })
        if ($lost) { Bad "NVIDIA Streamline ($($lost -join ', ')) in $(At $main 'streamline'). Start $(At $main 'Get-files.bat') and choose NVIDIA Streamline" } else { Ok 'NVIDIA Streamline' }
    }
    if (@($main, $game | Where-Object { Is-File (At $_ 'libxess_fg.dll') })) { Ok 'libxess_fg.dll' } else { Bad "Intel's libxess_fg.dll. Start $(At $main 'Get-files.bat') and choose Intel XeFG" }
    $log = At $dir 'dlssg_to_xefg_intel_is_better.log'
    if (Is-File $log) { Note "the mod ran last at $([IO.File]::GetLastWriteTime($log).ToString('yyyy-MM-dd HH:mm')), its log is $log" } else { Note "the mod hasn't run in this game yet" }
}

function Undo-Plugin([string]$game) {
    $ini = At $game 'OptiScaler.ini'
    $lines = Read-Ini $ini
    $main = Find-Main $game $lines
    Assert-Closed $main
    $before = $lines -join "`n"
    Undo-Keys $lines $game $true
    if ((Get-Key $lines 'FrameGen.FGNvngxReplacement') -eq $name) { Set-Key $lines 'FrameGen.FGNvngxReplacement' 'auto'; Say "  FrameGen.FGNvngxReplacement: $name -> auto" }
    if (($lines -join "`n") -ne $before) { Write-Ini $ini $lines }
    if (Is-File (At $game $record)) { [IO.File]::Delete((At $game $record)) }
    $pack = @(Read-Pack $main)
    if ($pack) { Remove-Pack $pack $main } else { Say "  XeMFG isn't in $main" }
    Say 'XeMFG is out of the game. OptiScaler is still there' 'Green'
}

# ---- The edition without OptiScaler

function Get-Wrong([string]$game) { if ((Get-Bits (Find-Exe $game)) -eq 32) { 'XeMFG-Standalone64.asi' } else { 'XeMFG-Standalone32.asi' } } # the one that isn't for this game

function Install-Alone([string]$game) {
    Assert-Closed $game
    $wrong = Get-Wrong $game
    Copy-Pack @(Read-Pack $here) $game $game @($wrong)
    if (Is-File (At $game $wrong)) { [IO.File]::Delete((At $game $wrong)); Say "  $wrong isn't for this game, and was deleted" }
    Say "XeMFG is in $game" 'Green'
}

function Test-Alone([string]$game) {
    $exe = Find-Exe $game
    $bits = Get-Bits $exe
    $wrong = Get-Wrong $game
    $right = if ($wrong -like '*64*') { 'XeMFG-Standalone32.asi' } else { 'XeMFG-Standalone64.asi' }
    Say "XeMFG in $game, for $([IO.Path]::GetFileName($exe)) ($bits bits)" 'Cyan'
    if (Is-File (At $game $right)) { Ok $right } else { Bad "$right, which is the one for this game" }
    if (Is-File (At $game $wrong)) { Note "$wrong isn't for this game and can be deleted" }
    if (Find-OptiScaler $game) { Bad 'a game without OptiScaler. The two don''t go together: take the edition for OptiScaler' }
    $asi = "$([char]0x2A)$([char]0).$([char]0)a$([char]0)s$([char]0)i" # *.asi in UTF-16, which every ASI loader looks for
    $loads = $null
    foreach ($file in 'dinput8.dll', 'version.dll', 'winmm.dll', 'winhttp.dll', 'dxgi.dll', 'd3d9.dll', 'd3d11.dll', 'd3d12.dll', 'dsound.dll', 'wininet.dll', 'xinput1_3.dll', 'xinput1_4.dll', 'xinput9_1_0.dll', 'binkw64.dll', 'bink2w64.dll') {
        $at = At $game $file
        if (-not (Is-File $at)) { continue }
        $info = [Diagnostics.FileVersionInfo]::GetVersionInfo($at)
        if ("$($info.FileDescription) $($info.ProductName) $($info.OriginalFilename)" -match 'asi.?loader' -or (Has (Read-Text $at) $asi)) { $loads = $at; break }
    }
    if (-not $loads) { Bad 'an ASI loader, for example Ultimate ASI Loader as dinput8.dll. Guide 00 says where it is' } else {
        $is = Get-Bits $loads
        if ($is -and $bits -and $is -ne $bits) { Bad "an ASI loader with $bits bits. $([IO.Path]::GetFileName($loads)) has $is" } else { Ok "the ASI loader ($([IO.Path]::GetFileName($loads)))" }
    }
    Test-Pack @(Read-Pack $game) $game @($wrong, 'Setup.bat', 'Get-files.bat', 'Get-files.sh')
    if (Is-File (At $game 'libxess_fg.dll')) { Ok 'libxess_fg.dll' } else { Note "Intel's libxess_fg.dll isn't there, so Frayxel makes the frames. Get-files.bat gets it" }
}

function Undo-Alone([string]$game) {
    Assert-Closed $game
    $pack = @(Read-Pack $game)
    if ($pack) { Remove-Pack $pack $game } else { Say "  XeMFG isn't in $game" }
    Say 'XeMFG is out of the game. The ASI loader is yours, and stays' 'Green'
}

# ---- What is asked for

$ask = "$env:XEMFG_ASK"
$given = "$env:XEMFG_GAME"
if ($ask -and -not $given -and ((Is-Dir $ask) -or (Is-File $ask))) { $given = $ask; $ask = '' } # dragged onto it
$asks = -not $ask
$choices = if ($alone) { [ordered]@{ '1' = 'install'; '2' = 'check'; '3' = 'undo' } } else { [ordered]@{ '1' = 'install'; '2' = 'driver'; '3' = 'check'; '4' = 'undo' } }
$says = @{
    install = if ($alone) { 'Install      put XeMFG beside the game' } else { 'Install      put XeMFG where OptiScaler looks for it, and set OptiScaler.ini' }
    driver  = "Install, and let AMD's driver time the frames: Radeon RX 9000, Direct3D 12 games with DLSS Frame Generation (guide 05)"
    check   = 'Check        is everything there? It only looks'
    undo    = if ($alone) { 'Undo         take XeMFG out of the game' } else { 'Undo         take XeMFG out, and set OptiScaler.ini back' }
}
if ($asks) {
    Say "XeMFG, $edition edition: setup" 'Cyan'
    Say ''
    foreach ($c in $choices.GetEnumerator()) { Say "  [$($c.Key)] $($says[$c.Value])" 'White' }
    Say ''
    $ask = $choices["$(Read-Host 'Your choice, or Enter to leave')".Trim()]
    if (-not $ask) { return }
}
try {
    if ($ask -notin $choices.Values) { throw "There is no choice '$ask'. There are: $($choices.Values -join ', ')" }
    $game = Find-Game
    if ($ask -in 'install', 'driver') { if ($alone) { Install-Alone $game } else { Install-Plugin $game ($ask -eq 'driver') }; Say '' }
    if ($ask -eq 'undo') { if ($alone) { Undo-Alone $game } else { Undo-Plugin $game }; return }
    if ($alone) { Test-Alone $game } else { Test-Plugin $game }
    if (-not $script:missing) { Say 'Nothing is missing.' 'Green' } else { Say "Still missing: $($script:missing)." 'Yellow'; if ($ask -eq 'check') { exit 1 } }
} catch [UnauthorizedAccessException] {
    Say "Windows doesn't let this be written: $($_.Exception.Message) Right-click Setup.bat and choose 'Run as administrator'." 'Red'
    exit 1
} catch {
    Say "It didn't work: $($_.Exception.Message)" 'Red'
    exit 1
}
