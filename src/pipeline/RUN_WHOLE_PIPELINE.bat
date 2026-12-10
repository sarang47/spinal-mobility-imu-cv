@echo off
REM Reprocesses the whole study and opens the supervisor dashboard.
cd /d "%~dp0"
py run_whole_pipeline.py %*
pause
