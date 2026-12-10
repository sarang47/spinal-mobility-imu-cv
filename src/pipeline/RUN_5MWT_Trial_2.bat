@echo off
REM Double-click, or run from a terminal. Installs packages on first run, then runs the full comparison.
cd /d "%~dp0"
py -m pip install --quiet numpy pandas scipy matplotlib opencv-python rtmlib onnxruntime openpyxl
py run_all_5MWT_trial2.py %*
pause
