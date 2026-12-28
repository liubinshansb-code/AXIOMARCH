@echo off
setlocal
cd /d "%~dp0"
for %%s in (train gate evaluate stress fresh multi validate) do (
  python -B %%s.py
  if errorlevel 1 goto failed
)
echo All experiments completed
pause
exit /b 0
:failed
echo Experiment failed
pause
exit /b 1
