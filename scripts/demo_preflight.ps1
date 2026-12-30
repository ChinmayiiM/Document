<#
.SYNOPSIS
    Read-only preflight check for the Document Q&A with Citations demo.
.DESCRIPTION
    Verifies Docker availability, Compose services, backend health/readiness,
    frontend HTTP availability, NIST corpus files, Experiment 1 & 2 reports,
    and presence of a non-empty GEMINI_API_KEY in .env (without displaying it).
    Does NOT modify files, touch volumes, restart containers, or call Gemini.
#>

[CmdletBinding()]
param(
    [string]$RepoRoot = (Split-Path -Parent $PSScriptRoot),
    [string]$BackendUrl = "http://localhost:8003",
    [string]$FrontendUrl = "http://localhost:5173"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$results = [System.Collections.Generic.List[PSCustomObject]]::new()
$hasCriticalFailure = $false

function Add-CheckResult {
    param(
        [string]$Name,
        [bool]$Passed,
        [string]$Details,
        [bool]$Critical = $true
    )
    $status = if ($Passed) { "PASS" } else { "FAIL" }
    $results.Add([PSCustomObject]@{
        Check   = $Name
        Status  = $status
        Details = $Details
    })
    if (-not $Passed -and $Critical) {
        $script:hasCriticalFailure = $true
    }
}

Write-Host "=== Document Q&A with Citations - Demo Preflight ===" -ForegroundColor Cyan
Write-Host "Repository : $RepoRoot"
Write-Host "Backend    : $BackendUrl"
Write-Host "Frontend   : $FrontendUrl"
Write-Host ""

# 1. Docker CLI & Engine availability
$dockerOk = $false
try {
    $dockerVer = & docker version --format '{{.Server.Version}}' 2>&1
    if ($LASTEXITCODE -eq 0 -and -not [string]::IsNullOrWhiteSpace(($dockerVer | Out-String))) {
        $dockerOk = $true
        Add-CheckResult -Name "Docker Engine" -Passed $true -Details "Server version $(($dockerVer | Out-String).Trim())"
    } else {
        Add-CheckResult -Name "Docker Engine" -Passed $false -Details "Docker daemon unreachable: $(($dockerVer | Out-String).Trim())"
    }
} catch {
    Add-CheckResult -Name "Docker Engine" -Passed $false -Details $_.Exception.Message
}

# 2. Required Docker Compose services running
if ($dockerOk) {
    try {
        Push-Location $RepoRoot
        $psJson = & docker compose ps --format json 2>&1
        if ($LASTEXITCODE -ne 0) {
            Add-CheckResult -Name "Compose Services" -Passed $false -Details "docker compose ps failed: $(($psJson | Out-String).Trim())"
        } else {
            $lines = @($psJson | Where-Object { $_ -and $_.Trim().StartsWith("{") })
            $services = @{}
            foreach ($line in $lines) {
                $obj = $line | ConvertFrom-Json
                $services[$obj.Service] = $obj.State
            }
            $required = @("db", "backend", "frontend")
            $missingOrDown = @()
            foreach ($svc in $required) {
                if (-not $services.ContainsKey($svc) -or $services[$svc] -ne "running") {
                    $state = if ($services.ContainsKey($svc)) { $services[$svc] } else { "missing" }
                    $missingOrDown += "${svc}=${state}"
                }
            }
            if ($missingOrDown.Count -eq 0) {
                Add-CheckResult -Name "Compose Services" -Passed $true -Details "db, backend, and frontend are running"
            } else {
                Add-CheckResult -Name "Compose Services" -Passed $false -Details "Not running: $($missingOrDown -join ', ')"
            }
        }
    } catch {
        Add-CheckResult -Name "Compose Services" -Passed $false -Details $_.Exception.Message
    } finally {
        Pop-Location
    }
} else {
    Add-CheckResult -Name "Compose Services" -Passed $false -Details "Skipped because Docker Engine is unreachable"
}

# 3. Backend liveness
try {
    $live = Invoke-RestMethod -Uri "$BackendUrl/health/live" -Method Get -TimeoutSec 5
    if ($live.status -eq "ok") {
        Add-CheckResult -Name "Backend Liveness" -Passed $true -Details "GET /health/live -> status=ok"
    } else {
        Add-CheckResult -Name "Backend Liveness" -Passed $false -Details "Unexpected status: $($live.status)"
    }
} catch {
    Add-CheckResult -Name "Backend Liveness" -Passed $false -Details $_.Exception.Message
}

# 4. Backend readiness (DB + pgvector + schema + storage)
try {
    $ready = Invoke-RestMethod -Uri "$BackendUrl/health/ready" -Method Get -TimeoutSec 5
    if ($ready.status -eq "ready") {
        Add-CheckResult -Name "Backend Readiness" -Passed $true -Details "GET /health/ready -> status=ready (DB, pgvector, schema, storage OK)"
    } else {
        Add-CheckResult -Name "Backend Readiness" -Passed $false -Details "Readiness returned status=$($ready.status)"
    }
} catch {
    Add-CheckResult -Name "Backend Readiness" -Passed $false -Details $_.Exception.Message
}

# 5. Frontend HTTP availability
try {
    $resp = Invoke-WebRequest -Uri $FrontendUrl -Method Get -UseBasicParsing -TimeoutSec 5
    if ($resp.StatusCode -eq 200) {
        Add-CheckResult -Name "Frontend HTTP" -Passed $true -Details "GET $FrontendUrl -> HTTP 200"
    } else {
        Add-CheckResult -Name "Frontend HTTP" -Passed $false -Details "Unexpected HTTP status $($resp.StatusCode)"
    }
} catch {
    Add-CheckResult -Name "Frontend HTTP" -Passed $false -Details $_.Exception.Message
}

# 6. NIST corpus PDF and manifest
$pdfPath = Join-Path $RepoRoot "backend\evaluation_datasets\corpus_v1\documents\NIST.SP.800-207.pdf"
$manifestPath = Join-Path $RepoRoot "backend\evaluation_datasets\corpus_v1\manifest.json"
$corpusOk = (Test-Path -LiteralPath $pdfPath -PathType Leaf) -and (Test-Path -LiteralPath $manifestPath -PathType Leaf)
Add-CheckResult -Name "NIST Corpus & Manifest" -Passed $corpusOk -Details $(if ($corpusOk) { "NIST.SP.800-207.pdf and manifest.json present" } else { "Missing PDF or manifest.json under backend/evaluation_datasets/corpus_v1/" })

# 7. Experiment 1 & Experiment 2 reports
$reportFiles = @("summary.json", "per_query_results.csv", "chunk_statistics.csv", "comparison_report.md")
$missingReports = @()
foreach ($expDir in @("corpus_v1", "corpus_v1_controlled")) {
    foreach ($rf in $reportFiles) {
        $full = Join-Path $RepoRoot "backend\evaluation_results\$expDir\$rf"
        if (-not (Test-Path -LiteralPath $full -PathType Leaf)) {
            $missingReports += "$expDir/$rf"
        }
    }
}
$reportsOk = ($missingReports.Count -eq 0)
Add-CheckResult -Name "Evaluation Reports (Exp 1 & 2)" -Passed $reportsOk -Details $(if ($reportsOk) { "All 8 report files present in corpus_v1 and corpus_v1_controlled" } else { "Missing: $($missingReports -join ', ')" })

# 8. .env contains a non-empty GEMINI_API_KEY (never display or log value)
$envPath = Join-Path $RepoRoot ".env"
try {
    if (-not (Test-Path -LiteralPath $envPath -PathType Leaf)) {
        Add-CheckResult -Name "GEMINI_API_KEY Configured" -Passed $false -Details "Root .env file not found"
    } else {
        $configured = $false
        foreach ($line in Get-Content -LiteralPath $envPath -Encoding UTF8) {
            if ($line -match '^\s*GEMINI_API_KEY\s*=\s*(.+)$') {
                $val = $Matches[1].Trim().Trim('"').Trim("'")
                if (-not [string]::IsNullOrWhiteSpace($val) -and $val -ne "your_actual_gemini_api_key_here") {
                    $configured = $true
                    break
                }
            }
        }
        Add-CheckResult -Name "GEMINI_API_KEY Configured" -Passed $configured -Details $(if ($configured) { "Non-empty key present in .env (value hidden)" } else { "GEMINI_API_KEY is missing, empty, or placeholder in .env" })
    }
} catch {
    Add-CheckResult -Name "GEMINI_API_KEY Configured" -Passed $false -Details "Unable to inspect .env safely: $($_.Exception.Message)"
}

# Print summary
$results | Format-Table -AutoSize
if ($hasCriticalFailure) {
    Write-Host "OVERALL: FAIL - Resolve the failed checks above before starting the demo." -ForegroundColor Red
    exit 1
} else {
    Write-Host "OVERALL: PASS - Environment is ready for the live demo." -ForegroundColor Green
    exit 0
}
