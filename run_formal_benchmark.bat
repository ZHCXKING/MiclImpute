@echo off
rem ================================================================
rem  MICL formal benchmark launcher (Option B - full rerun)
rem  Grid : 14 methods x 10 datasets x 3 mechanisms x 5 seeds
rem  Cost : ~31 h total (resumable - safe to close and re-run)
rem
rem  First launch : moves the existing v3.1 results CSV to
rem                 baselines_raw_v31_formal.csv (formal record kept)
rem  Later launch : resumes the new grid, skipping finished rows.
rem  Keep this window open while the run is in progress.
rem  Do NOT launch two copies at the same time.
rem ================================================================
cd /d "%~dp0"

where uv >nul 2>&1
if errorlevel 1 (
    echo [error] 'uv' not found in PATH. Open a terminal, run "uv --version"
    echo         to verify, then launch this file again.
    pause
    exit /b 1
)

set "RESULTS=experiments\results\baselines_raw.csv"
set "BACKUP=experiments\results\baselines_raw_v31_formal.csv"

if exist "%RESULTS%" (
    if exist "%BACKUP%" (
        echo [resume] v3.1 backup already saved - continuing the new grid.
    ) else (
        move "%RESULTS%" "%BACKUP%" >nul
        echo [backup] v3.1 formal results saved as baselines_raw_v31_formal.csv
    )
) else (
    echo [start] fresh grid - no existing results CSV found.
)

echo.
echo Formal grid: 14 methods x 30 combos x 5 seeds
echo Rows append to %RESULTS%  - resumable and resume-safe.
echo Estimated total ~31 h. You can close this window at any time;
echo running this file again continues from where it stopped.
echo.

uv run python experiments/run_baselines.py --seeds 0 1 2 3 4 --methods Median Mode Zero Mean KNN MICE_NB MICE_RF GAIN MIWAE OTImpute ReMasker DiffPuter MissDDIM MICL

echo.
echo ============================= DONE =============================
echo Results CSV : experiments\results\baselines_raw.csv   2100 rows expected
echo v3.1 record: experiments\results\baselines_raw_v31_formal.csv
echo.
pause
