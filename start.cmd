@echo off
setlocal
cd /d "%~dp0"
echo AXIOMARCH
echo Beyond Transformers, Back to Human
python -B -X utf8 mathai.py demo
if errorlevel 1 goto failed
python -B -X utf8 mathai.py inspect
if errorlevel 1 goto failed
exit /b 0
:failed
echo Check Python and install dependencies with python -m pip install -r requirements.txt
pause
exit /b 1
