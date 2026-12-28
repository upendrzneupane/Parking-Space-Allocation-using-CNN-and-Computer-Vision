@echo off
REM Parking Space Allocation using CNN and Computer Vision - quick launcher (Windows)
REM Double-click this file, or run it from the project folder.
cd /d "%~dp0"
set TF_ENABLE_ONEDNN_OPTS=0
set TF_CPP_MIN_LOG_LEVEL=3

if not exist venv\Scripts\activate.bat (
  echo [setup] Creating virtual environment and installing libraries - first time only...
  python -m venv venv
  call venv\Scripts\activate.bat
  pip install -r requirements.txt
) else (
  call venv\Scripts\activate.bat
)

:menu
echo.
echo ===========================================================
echo   Parking Space Allocation using CNN and Computer Vision
echo ===========================================================
echo   1. Start web dashboard (demo videos)
echo   2. Start web dashboard with WEBCAM (Live Tracking - show your paper)
echo   3. Draw parking slots for my webcam (slot picker)
echo   4. Desktop detection window - Lot A video
echo   5. Desktop detection window - Lot B video
echo   6. Show model accuracy (evaluate on test set)
echo   7. Full real-time pipeline evaluation on videos
echo   8. Start web dashboard with WEBCAM (old way: fixed Lot A layout)
echo   0. Exit
echo.
set /p choice=Choose an option:

if "%choice%"=="1" (
  start "" http://127.0.0.1:5000
  python app.py
)
if "%choice%"=="2" (
  start "" http://127.0.0.1:5000/?lot=a4_camera
  python app.py
)
if "%choice%"=="8" (
  start "" http://127.0.0.1:5000
  python app.py --source lot_a=0
)
if "%choice%"=="3" python -m tools.slot_picker --source 0 --out config/my_camera.json --name "My Camera"
if "%choice%"=="4" python -m tools.detect --lot config/lot_a.json
if "%choice%"=="5" python -m tools.detect --lot config/lot_b.json
if "%choice%"=="6" python -m tools.evaluate
if "%choice%"=="7" python -m tools.evaluate_video
if "%choice%"=="0" exit /b
goto menu
