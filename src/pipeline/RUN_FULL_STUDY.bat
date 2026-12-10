@echo off
REM Runs the whole study and opens the supervisor dashboard.
cd /d "%~dp0"
py run_full_study.py %*
pause
