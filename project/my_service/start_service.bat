@echo off
rem Start the risk service for the whole room: double-click this file on the computer that serves the model.
rem Other computers then use  http://ADDRESS-OF-THIS-COMPUTER:8000  (find the address with: ipconfig).
cd /d "%~dp0"
call conda activate mltot 2>nul || call "%USERPROFILE%\miniforge3\Scripts\activate.bat" mltot
python -m uvicorn app4_batch:app --host 0.0.0.0 --port 8000
pause
