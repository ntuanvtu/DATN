# ============================================================
# Batch runner: Wind Farm A + B + C (all datasets)
# Usage: .\run_batch_bc.ps1
# Optional: .\run_batch_bc.ps1 -SkipExisting   (skip datasets that already have results)
# ============================================================
param(
    [switch]$SkipExisting
)

$PYTHON   = "d:\Personal Projects\Showcase\.venv\Scripts\python.exe"
$SCRIPT   = "run_fault_detector2.py"
$BASE_DIR = "d:\Personal Projects\Showcase\Scratch 2"

Set-Location $BASE_DIR

$datasets = @(
    # Wind Farm A (22 datasets)
    # @{ farm="Wind Farm A"; id=0  },
    # @{ farm="Wind Farm A"; id=3  },
    # @{ farm="Wind Farm A"; id=10 },
    # @{ farm="Wind Farm A"; id=13 },
    # @{ farm="Wind Farm A"; id=14 },
    # @{ farm="Wind Farm A"; id=17 },
    # @{ farm="Wind Farm A"; id=22 },
    # @{ farm="Wind Farm A"; id=24 },
    # @{ farm="Wind Farm A"; id=25 },
    # @{ farm="Wind Farm A"; id=26 },
    # @{ farm="Wind Farm A"; id=38 },
    # @{ farm="Wind Farm A"; id=40 },
    # @{ farm="Wind Farm A"; id=42 },
    # @{ farm="Wind Farm A"; id=45 },
    # @{ farm="Wind Farm A"; id=51 },
    # @{ farm="Wind Farm A"; id=68 },
    # @{ farm="Wind Farm A"; id=69 },
    # @{ farm="Wind Farm A"; id=71 },
    # @{ farm="Wind Farm A"; id=72 },
    # @{ farm="Wind Farm A"; id=73 },
    # @{ farm="Wind Farm A"; id=84 },
    # @{ farm="Wind Farm A"; id=92 }

    # Wind Farm B (15 datasets)
    # @{ farm="Wind Farm B"; id=2  },
    # @{ farm="Wind Farm B"; id=7  },
    # @{ farm="Wind Farm B"; id=19 },
    # @{ farm="Wind Farm B"; id=21 },
    # @{ farm="Wind Farm B"; id=23 },
    # @{ farm="Wind Farm B"; id=27 },
    # @{ farm="Wind Farm B"; id=34 },
    # @{ farm="Wind Farm B"; id=52 },
    # @{ farm="Wind Farm B"; id=53 },
    # @{ farm="Wind Farm B"; id=74 },
    # @{ farm="Wind Farm B"; id=77 },
    # @{ farm="Wind Farm B"; id=82 },
    # @{ farm="Wind Farm B"; id=83 },
    # @{ farm="Wind Farm B"; id=86 },
    # @{ farm="Wind Farm B"; id=87 },

    # # Wind Farm C (58 datasets)
    @{ farm="Wind Farm C"; id=1  },
    @{ farm="Wind Farm C"; id=4  },
    @{ farm="Wind Farm C"; id=5  },
    @{ farm="Wind Farm C"; id=6  },
    @{ farm="Wind Farm C"; id=8  },
    @{ farm="Wind Farm C"; id=9  },
    @{ farm="Wind Farm C"; id=11 },
    @{ farm="Wind Farm C"; id=12 },
    @{ farm="Wind Farm C"; id=15 },
    @{ farm="Wind Farm C"; id=16 },
    @{ farm="Wind Farm C"; id=18 },
    @{ farm="Wind Farm C"; id=20 },
    @{ farm="Wind Farm C"; id=28 },
    @{ farm="Wind Farm C"; id=29 },
    @{ farm="Wind Farm C"; id=30 },
    @{ farm="Wind Farm C"; id=31 },
    @{ farm="Wind Farm C"; id=32 },
    @{ farm="Wind Farm C"; id=33 },
    @{ farm="Wind Farm C"; id=35 },
    @{ farm="Wind Farm C"; id=36 },
    @{ farm="Wind Farm C"; id=37 },
    @{ farm="Wind Farm C"; id=39 },
    @{ farm="Wind Farm C"; id=41 },
    @{ farm="Wind Farm C"; id=43 },
    @{ farm="Wind Farm C"; id=44 },
    @{ farm="Wind Farm C"; id=46 },
    @{ farm="Wind Farm C"; id=47 },
    @{ farm="Wind Farm C"; id=48 },
    @{ farm="Wind Farm C"; id=49 },
    @{ farm="Wind Farm C"; id=50 },
    @{ farm="Wind Farm C"; id=54 },
    @{ farm="Wind Farm C"; id=55 },
    @{ farm="Wind Farm C"; id=56 },
    @{ farm="Wind Farm C"; id=57 },
    @{ farm="Wind Farm C"; id=58 },
    @{ farm="Wind Farm C"; id=59 },
    @{ farm="Wind Farm C"; id=60 },
    @{ farm="Wind Farm C"; id=61 },
    @{ farm="Wind Farm C"; id=62 },
    @{ farm="Wind Farm C"; id=63 },
    @{ farm="Wind Farm C"; id=64 },
    @{ farm="Wind Farm C"; id=65 },
    @{ farm="Wind Farm C"; id=66 },
    @{ farm="Wind Farm C"; id=67 },
    @{ farm="Wind Farm C"; id=70 },
    @{ farm="Wind Farm C"; id=75 },
    @{ farm="Wind Farm C"; id=76 },
    @{ farm="Wind Farm C"; id=78 },
    @{ farm="Wind Farm C"; id=79 },
    @{ farm="Wind Farm C"; id=80 },
    @{ farm="Wind Farm C"; id=81 },
    @{ farm="Wind Farm C"; id=85 },
    @{ farm="Wind Farm C"; id=88 },
    @{ farm="Wind Farm C"; id=89 },
    @{ farm="Wind Farm C"; id=90 },
    @{ farm="Wind Farm C"; id=91 },
    @{ farm="Wind Farm C"; id=93 },
    @{ farm="Wind Farm C"; id=94 }
)

$total     = $datasets.Count
$succeeded = @()
$failed    = @()
$skipped   = @()
$startTime = Get-Date

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host " Batch run: Wind Farm A ($( ($datasets | Where-Object { $_.farm -eq 'Wind Farm A' }).Count ) datasets) + Wind Farm B ($( ($datasets | Where-Object { $_.farm -eq 'Wind Farm B' }).Count ) datasets) + Wind Farm C ($( ($datasets | Where-Object { $_.farm -eq 'Wind Farm C' }).Count ) datasets)" -ForegroundColor Cyan
Write-Host " Total: $total datasets" -ForegroundColor Cyan
if ($SkipExisting) { Write-Host " Mode: Skip already-completed datasets" -ForegroundColor Yellow }
Write-Host "============================================================" -ForegroundColor Cyan

$i = 0
foreach ($ds in $datasets) {
    $i++
    $farm    = $ds.farm
    $id      = $ds.id
    $csvPath = "data/CARE_To_Compare/$farm/datasets/$id.csv"

    # Derive result folder name e.g. WindFarmB_dataset2
    $farmTag = ($farm -replace " ", "") -replace "Farm", "Farm"
    $farmShort = $farmTag -replace "Wind", "Wind"  # WindFarmB
    $resultDir = "$BASE_DIR\results2\${farmShort}_dataset${id}"

    Write-Host ""
    Write-Host "[$i/$total] $farm / dataset $id" -ForegroundColor White

    # Skip if results already exist
    if ($SkipExisting -and (Test-Path "$resultDir\predicted_anomalies.csv")) {
        Write-Host "  -> SKIPPED (results already exist)" -ForegroundColor DarkGray
        $skipped += "$farm/dataset$id"
        continue
    }

    $proc = Start-Process -FilePath $PYTHON `
        -ArgumentList "$SCRIPT `"$csvPath`" --c2c_example" `
        -NoNewWindow -PassThru -Wait `
        -RedirectStandardError "$BASE_DIR\results2\${farmShort}_dataset${id}_stderr.txt"

    if ($proc.ExitCode -eq 0 -or (Test-Path "$resultDir\predicted_anomalies.csv")) {
        Write-Host "  -> OK" -ForegroundColor Green
        $succeeded += "$farm/dataset$id"
        # Clean up stderr log if run succeeded
        Remove-Item "$BASE_DIR\results2\${farmShort}_dataset${id}_stderr.txt" -ErrorAction SilentlyContinue
    } else {
        Write-Host "  -> FAILED (exit code $($proc.ExitCode))" -ForegroundColor Red
        $failed += "$farm/dataset$id"
        Write-Host "     stderr saved to: results2\${farmShort}_dataset${id}_stderr.txt" -ForegroundColor DarkRed
    }

    $elapsed = (Get-Date) - $startTime
    $rate    = $i / $elapsed.TotalSeconds
    $remaining = if ($rate -gt 0) { [int](($total - $i) / $rate) } else { 0 }
    Write-Host "  Elapsed: $([int]$elapsed.TotalMinutes)m $([int]($elapsed.Seconds % 60))s | Est. remaining: $([int]($remaining/60))m $([int]($remaining%60))s"
}

# ── Summary ─────────────────────────────────────────────────────────────────
$totalElapsed = (Get-Date) - $startTime
Write-Host ""
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host " DONE  |  Total time: $([int]$totalElapsed.TotalMinutes)m $([int]($totalElapsed.Seconds % 60))s" -ForegroundColor Cyan
Write-Host " Succeeded : $($succeeded.Count)" -ForegroundColor Green
Write-Host " Skipped   : $($skipped.Count)"   -ForegroundColor DarkGray
Write-Host " Failed    : $($failed.Count)"    -ForegroundColor Red
if ($failed.Count -gt 0) {
    Write-Host ""
    Write-Host " Failed datasets:" -ForegroundColor Red
    $failed | ForEach-Object { Write-Host "   - $_" -ForegroundColor Red }
}
Write-Host "============================================================" -ForegroundColor Cyan
