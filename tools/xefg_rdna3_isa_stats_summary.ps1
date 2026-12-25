# Summarizes the Vulkan coopmat ISA statistics (XEFG_VK_ISA_STATS=1) of one dlssg_to_xefg log.
# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File xefg_rdna3_isa_stats_summary.ps1 <log> <summary.txt>
# Output: the coopmat_route_vk line, one line per kernel (VGPRs, scratch/spill values), and a verdict.
param([Parameter(Mandatory = $true)][string]$Log, [Parameter(Mandatory = $true)][string]$Out)

$lines = Get-Content -LiteralPath $Log -ErrorAction Stop
$route = $lines | Where-Object { $_ -match 'coopmat_route_vk ' } | Select-Object -Last 1
# Only lines with statistics: the driver-unsupported line ("status":"unsupported") has none
$isa = $lines | Where-Object { $_ -match 'coopmat_isa ' -and $_ -match '"stats":"' }

$rows = @()
$seen = @{}
foreach ($l in $isa) {
    $kernel = if ($l -match '"kernel":"([^"]*)"') { $Matches[1] } else { '?' }
    $wave = if ($l -match '"wave":(\d+)') { $Matches[1] } else { '?' }
    $flow = if ($l -match '"flow_lds":"([^"]*)"') { $Matches[1] } else { '' }
    $stats = if ($l -match '"stats":"([^"]*)"') { $Matches[1] } else { '' }
    # One kernel can be built per layer with different stride/local_x/tile_h; keep every variant
    $program = if ($l -match '"program":"([^"]*)"') { $Matches[1] } else { '?' }
    $shape = if ($l -match '"stride":(\d+),"local_x":(\d+),"tile_h":(\d+)') { "s$($Matches[1]) x$($Matches[2]) h$($Matches[3])" } else { '' }
    $key = "$program|$kernel|$shape|$wave|$flow"
    if ($seen.ContainsKey($key)) { continue }
    $seen[$key] = $true
    $vgpr = '?'; $spill = 0; $spillText = @()
    foreach ($pair in ($stats -split ', ')) {
        $kv = $pair -split ':', 2
        if ($kv.Count -ne 2) { continue }
        $name = $kv[0].Trim(); $value = $kv[1].Trim()
        if ($name -match 'VGPR' -and $name -notmatch '(?i)spill|avail|max' -and $vgpr -eq '?') { $vgpr = $value }
        if ($name -match '(?i)scratch|spill') {
            $spillText += "$($name)=$($value)"
            $n = 0.0
            if ([double]::TryParse($value, [System.Globalization.NumberStyles]::Float, [System.Globalization.CultureInfo]::InvariantCulture, [ref]$n) -and $n -gt 0) { $spill++ }
        }
    }
    $rows += [pscustomobject]@{ Kernel = "$kernel $shape"; Wave = $wave; Flow = $flow; Vgpr = $vgpr; Spills = $spill; Detail = ($spillText -join ' ') }
}

$report = @()
$report += "route : " + $(if ($route) { $route } else { 'NO coopmat_route_vk line' })
$report += "kernels with stats : $($rows.Count)"
foreach ($r in $rows) {
    $flag = if ($r.Spills -gt 0) { 'SPILL' } else { 'ok' }
    $report += ("{0,-5} {1,-36} wave={2,-3} vgpr={3,-4} {4} {5}" -f $flag, $r.Kernel, $r.Wave, $r.Vgpr, $r.Flow, $r.Detail)
}
$spilling = @($rows | Where-Object { $_.Spills -gt 0 }).Count
if (-not $route) { $report += 'VERDICT: the Vulkan coopmat route did not start (no WMMA model 16 on Vulkan?)' }
elseif ($route -notmatch '"isa_stats":true') { $report += 'VERDICT: the driver did not expose pipeline statistics (isa_stats false)' }
elseif ($rows.Count -eq 0) { $report += 'VERDICT: no coopmat_isa lines (variable not seen by the game?)' }
else { $report += "VERDICT: $spilling of $($rows.Count) kernels use scratch/spill" }
$report | Set-Content -LiteralPath $Out -Encoding UTF8
$report | ForEach-Object { Write-Host $_ }
