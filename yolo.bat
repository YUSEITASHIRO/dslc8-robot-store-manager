@echo off
setlocal

title G1 yolo check (PC / USB camera)

REM yolo.bat - check the buchou detector on a real person with a PC or USB camera.
REM Same parts as run_robot.bat (camera receiver, detector, user estimator 5569, bridge.py);
REM only the camera source differs. No dialogue starts. The WebUI opens /?view=yolo, which
REM shows only gaze information: video + box, detection numbers, user estimate, camera
REM switch, and a VLM button (VLM is called only when the button is pressed).
REM
REM   yolo.bat              asks the camera (1 = PC / 2 = USB) and the detector
REM   yolo.bat pc           PC camera without asking (detector is still asked)
REM   yolo.bat usb coco     USB camera, COCO person model, nothing asked
REM   (stops if USB is chosen and no USB camera is found)
REM   yolo.bat robot pose [IP]  the robot's camera through the organizer PC (default 192.0.2.222). Read only:
REM   the robot does not move. Stop run_robot.bat first. Images go to data\eval\frames; test.bat calib reads them.
REM Detector: 1 = avatar = data\models\avatar_orient_yolov8n.pt (run_all sim default, sim avatar only,
REM does not detect real people), 2 = coco = data\models\yolov8n.pt (COCO person). Both set the same
REM variable run_robot.bat reads (ROBOT_YOLO_MODEL); a ROBOT_YOLO_MODEL set beforehand wins.
REM 3 = pose = what run_robot uses on the real robot: yolo11n-pose + YuNet + SFace, boss lock-on
REM with face re-id, position continuity and the front/facing condition, in the user estimator too.
REM   yolo.bat pc pose      PC camera, pose detector, nothing asked
REM Every run saves one image per second to data\eval\frames_yolo_<pc|usb>\<date_time>; test.bat calib pc|usb reads it.
REM Ctrl+C stops everything. ASCII only in this file - cmd.exe reads .bat as cp932.

if not defined MJLAB_REPO set "MJLAB_REPO=%~dp0..\_backup\mobile-robot-dialogue-system-20261104"

set "BASH=C:\Program Files\Git\bin\bash.exe"
if not exist "%BASH%" set "BASH=C:\Program Files (x86)\Git\bin\bash.exe"
if not exist "%BASH%" (
    echo Git Bash not found.
    pause
    exit /b 1
)

set "WHICH=%~1"
if /i "%WHICH%"=="pc" goto det
if /i "%WHICH%"=="usb" goto det
if /i "%WHICH%"=="robot" goto det
echo Which camera?
echo   1 = PC camera (built-in)
echo   2 = USB camera
echo   3 = robot camera (through the organizer PC, read only)
choice /c 123 /n /m "Press 1, 2 or 3: "
if errorlevel 3 (set "WHICH=robot") else if errorlevel 2 (set "WHICH=usb") else (set "WHICH=pc")

:det
if defined ROBOT_YOLO_MODEL goto run
set "DET=%~2"
if /i "%DET%"=="avatar" goto setdet
if /i "%DET%"=="coco" goto setdet
if /i "%DET%"=="pose" goto setdet
echo Which detector?
echo   1 = avatar (run_all sim default; sim avatar only, does not see real people. run_robot uses the pose model)
echo   2 = coco   (yolov8n.pt, COCO person)
echo   3 = pose   (run_robot real-robot detector: boss lock-on, face re-id)
choice /c 123 /n /m "Press 1, 2 or 3: "
if errorlevel 3 (set "DET=pose") else if errorlevel 2 (set "DET=coco") else (set "DET=avatar")

:setdet
if /i "%DET%"=="pose" (
    set "ROBOT_DETECT_BACKEND=pose"
    set "ROBOT_YOLO_MODEL="
    goto run
)
if /i "%DET%"=="coco" (set "ROBOT_YOLO_MODEL=%~dp0data\models\yolov8n.pt") else (set "ROBOT_YOLO_MODEL=%~dp0data\models\avatar_orient_yolov8n.pt")
if not exist "%ROBOT_YOLO_MODEL%" (
    echo Detector file not found: %ROBOT_YOLO_MODEL%
    pause
    exit /b 1
)

:run
cd /d "%~dp0"
echo Camera: %WHICH%
echo Detector: %DET% %ROBOT_YOLO_MODEL%
"%BASH%" scripts/core/run_yolo.sh %WHICH% %3

pause
