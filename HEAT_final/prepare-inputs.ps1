param(
    [Parameter(Mandatory = $true)]
    [string]$MobilityDirectory
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$mobility = (Resolve-Path -LiteralPath $MobilityDirectory).Path
$inputs = Join-Path $PSScriptRoot 'inputs'
$reference = Join-Path $inputs 'reference'
$references = [ordered]@{
    'data/processed/gapfill/release_calendar.csv'       = 'release_calendar.csv'
    'data/processed/gapfill/subway_weekly.csv.gz'        = 'subway_weekly.csv.gz'
    'data/processed/transfers/transfers.csv'             = 'transfers.csv'
    'reports/gt_midterm/tables/t11_search_by_dong.csv'   = 't11_search_by_dong.csv'
    'data/processed/diagnose_source_change.json'         = 'diagnose_source_change.json'
    'data/processed/types/cause_types_by_origin.csv'     = 'cause_types_by_origin.csv'
    'data/processed/mobility/target_2023_2025_s4.csv'     = 'target_2023_2025_s4.csv'
}
$copyPaths = [ordered]@{}
foreach ($path in $references.Keys) {
    $copyPaths[(Join-Path $repo $path)] = Join-Path $reference $references[$path]
}
$dongCodes = @(Get-ChildItem -LiteralPath (Join-Path $repo 'data/processed/nametags') -File -Filter '01_*.csv')
if ($dongCodes.Count -ne 1) {
    throw "Expected one administrative dong code table, found $($dongCodes.Count)."
}
$copyPaths[$dongCodes[0].FullName] = Join-Path $reference 'dong_codes.csv'
foreach ($file in @('target_2023_2026_s4.csv', 'target_2023_2026_site_s4.csv')) {
    $copyPaths[(Join-Path $mobility $file)] = Join-Path $inputs $file
}

$missing = @($copyPaths.Keys | Where-Object { -not (Test-Path -LiteralPath $_ -PathType Leaf) })
if ($missing.Count -gt 0) {
    throw ("Missing input files:" + [Environment]::NewLine + ($missing -join [Environment]::NewLine))
}
New-Item -ItemType Directory -Path $reference -Force | Out-Null
foreach ($path in $copyPaths.Keys) {
    Copy-Item -LiteralPath $path -Destination $copyPaths[$path]
}
Write-Output "Prepared $($copyPaths.Count) local files in $inputs."
