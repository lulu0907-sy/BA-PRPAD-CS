# ============================================================================
# BA-PRPAD data junction setup for Windows (fixed version).
#
# Fixes:
# 1. Empty/unconfigured future dataset paths are skipped safely.
# 2. Package placeholder folders containing only .gitkeep are treated as empty.
# 3. Existing junctions pointing to the wrong source are recreated.
# 4. Real non-empty directories are never deleted automatically.
#
# Run from the project root:
# powershell -ExecutionPolicy Bypass -File .\setup_data_junctions_fixed.ps1
# ============================================================================

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path

# ---------------------------------------------------------------------------
# Edit only these source paths.
# Leave datasets that have not been downloaded as an empty string "".
# ---------------------------------------------------------------------------
$Sen4SourceMap = [ordered]@{
    "2019_TCG" = "C:\BA_PRPAD\downloads\Sen4AgriNet\2019\31TCG"
    "2019_TCF" = "C:\BA_PRPAD\downloads\Sen4AgriNet\2019\31TCF"
    "2019_TDG" = "C:\BA_PRPAD\downloads\Sen4AgriNet\2019\31TDG"

    "2020_TCG" = "C:\BA_PRPAD\downloads\Sen4AgriNet\2020\31TCG"
    "2020_TCF" = ""
    "2020_TDG" = ""
}

# Leave empty until AI4Boundaries has been downloaded.
# This directory must eventually contain:
#   ai4boundaries_parcels_vector_sampled.gpkg
#   ai4boundaries_sampling.gpkg
$AI4BSource = ""

function Test-PlaceholderOnlyDirectory {
    param([Parameter(Mandatory = $true)][string]$Path)

    if (-not (Test-Path -LiteralPath $Path)) {
        return $false
    }

    $Item = Get-Item -LiteralPath $Path -Force
    if (-not $Item.PSIsContainer -or $Item.LinkType -eq "Junction") {
        return $false
    }

    $RealChildren = @(
        Get-ChildItem -LiteralPath $Path -Force -ErrorAction SilentlyContinue |
        Where-Object {
            $_.Name -notin @(".gitkeep", ".keep") -and
            $_.Name -notlike "README*"
        }
    )

    return ($RealChildren.Count -eq 0)
}

function Ensure-Junction {
    param(
        [AllowEmptyString()][string]$Source,
        [Parameter(Mandatory = $true)][string]$Target,
        [Parameter(Mandatory = $true)][string]$Label
    )

    if ([string]::IsNullOrWhiteSpace($Source)) {
        Write-Host "[SKIP-UNCONFIGURED] $Label" -ForegroundColor DarkYellow
        return $false
    }

    $Source = [System.IO.Path]::GetFullPath($Source)
    $Target = [System.IO.Path]::GetFullPath($Target)

    if (-not (Test-Path -LiteralPath $Source)) {
        Write-Host "[SKIP-MISSING-SOURCE] $Label : $Source" -ForegroundColor Yellow
        return $false
    }

    $SourceItem = Get-Item -LiteralPath $Source -Force
    if (-not $SourceItem.PSIsContainer) {
        throw "Source for $Label is not a directory: $Source"
    }

    $Parent = Split-Path -Parent $Target
    New-Item -ItemType Directory -Force -Path $Parent | Out-Null

    if (Test-Path -LiteralPath $Target) {
        $TargetItem = Get-Item -LiteralPath $Target -Force

        if ($TargetItem.LinkType -eq "Junction") {
            $CurrentTarget = [string]$TargetItem.Target
            $CurrentFull = [System.IO.Path]::GetFullPath($CurrentTarget)

            if ($CurrentFull.TrimEnd('\') -ieq $Source.TrimEnd('\')) {
                Write-Host "[EXISTS-JUNCTION] $Target -> $CurrentTarget" -ForegroundColor Cyan
                return $true
            }

            Write-Host "[REPLACE-JUNCTION] $Target" -ForegroundColor Yellow
            Write-Host "                   old -> $CurrentTarget"
            Write-Host "                   new -> $Source"
            Remove-Item -LiteralPath $Target -Force
        }
        elseif (Test-PlaceholderOnlyDirectory -Path $Target) {
            Write-Host "[REMOVE-PLACEHOLDER] $Target" -ForegroundColor DarkGray
            Remove-Item -LiteralPath $Target -Recurse -Force
        }
        else {
            Write-Host "[EXISTS-REAL-DIRECTORY] $Target (not changed)" -ForegroundColor Red
            Write-Host "  Move or rename this directory manually before creating the junction."
            return $false
        }
    }

    New-Item -ItemType Junction -Path $Target -Target $Source | Out-Null
    Write-Host "[CREATED] $Target -> $Source" -ForegroundColor Green
    return $true
}

function Show-Sen4Status {
    param(
        [Parameter(Mandatory = $true)][string]$Year,
        [Parameter(Mandatory = $true)][string]$Region,
        [Parameter(Mandatory = $true)][string]$Target
    )

    if (-not (Test-Path -LiteralPath $Target)) {
        return
    }

    $Files = @(
        Get-ChildItem -LiteralPath $Target -Filter "*.nc" -File -ErrorAction SilentlyContinue
    )
    $SizeBytes = ($Files | Measure-Object Length -Sum).Sum
    if ($null -eq $SizeBytes) { $SizeBytes = 0 }
    $SizeGB = [math]::Round($SizeBytes / 1GB, 2)

    if ($Files.Count -eq 0) {
        Write-Host "         $Year`_$Region : 0 NC files, 0 GB" -ForegroundColor Red
    }
    else {
        Write-Host "         $Year`_$Region : $($Files.Count) NC files, $SizeGB GB" -ForegroundColor Green
    }
}

Write-Host "Project root: $ProjectRoot" -ForegroundColor White
Write-Host "===== Sen4AgriNet junctions =====" -ForegroundColor White

foreach ($Key in $Sen4SourceMap.Keys) {
    $Parts = $Key.Split("_")
    $Year = $Parts[0]
    $Region = $Parts[1]
    $Source = [string]$Sen4SourceMap[$Key]
    $Target = Join-Path $ProjectRoot "data\Sen4AgriNet\$Year\$Region"

    $Configured = Ensure-Junction -Source $Source -Target $Target -Label $Key
    if ($Configured) {
        Show-Sen4Status -Year $Year -Region $Region -Target $Target
    }
}

Write-Host "`n===== AI4Boundaries junction =====" -ForegroundColor White
$AI4BTarget = Join-Path $ProjectRoot "data\AI4Boundaries"
$AI4BConfigured = Ensure-Junction -Source $AI4BSource -Target $AI4BTarget -Label "AI4Boundaries"

if ($AI4BConfigured) {
    foreach ($Name in @(
        "ai4boundaries_parcels_vector_sampled.gpkg",
        "ai4boundaries_sampling.gpkg"
    )) {
        $Path = Join-Path $AI4BTarget $Name
        if (Test-Path -LiteralPath $Path) {
            $SizeGB = [math]::Round((Get-Item -LiteralPath $Path).Length / 1GB, 3)
            Write-Host "[FOUND] $Name ($SizeGB GB)" -ForegroundColor Green
        }
        else {
            Write-Host "[MISSING] $Path" -ForegroundColor Red
        }
    }
}

Write-Host "`nFinished." -ForegroundColor White