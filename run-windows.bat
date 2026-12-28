@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3 -m venv .venv
  if errorlevel 1 goto fail
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto fail
echo Opening EvidenceDesk at http://127.0.0.1:8766
".venv\Scripts\python.exe" -m evidencedesk.server --open
goto end
:fail
echo Setup failed. Ensure Python 3.10-3.12 is installed and pip can download requirements.
pause
:end
