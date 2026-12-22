@echo off
setlocal

title G1 Real Robot (run_robot)


set "ORGANIZER_IP=192.0.2.222"

if not defined MJLAB_REPO set "MJLAB_REPO=%~dp0..\_backup\mobile-robot-dialogue-system-20261104"

if not defined ROBOT_DIALOGUE_BACKEND set "ROBOT_DIALOGUE_BACKEND=live"

set "TARGET=%~1"
if "%TARGET%"=="" set "TARGET=%ORGANIZER_IP%"

set "BASH=C:\Program Files\Git\bin\bash.exe"
if not exist "%BASH%" set "BASH=C:\Program Files (x86)\Git\bin\bash.exe"
if not exist "%BASH%" (
    echo Git Bash not found.
    pause
    exit /b 1
)

cd /d "%~dp0"

if "%~1"=="--setup" (
    "%BASH%" scripts/core/setup_client_venv.sh
    pause
    exit /b 0
)

if "%~1"=="--check" (
    if "%~2"=="" (
        "%BASH%" scripts/core/preflight_realrobot.sh "%ORGANIZER_IP%"
    ) else (
        "%BASH%" scripts/core/preflight_realrobot.sh %2
    )
    pause
    exit /b 0
)

echo ==== Version going onto the robot ====
"%BASH%" -c "git log -1 --date=format:'%%Y-%%m-%%d %%H:%%M' --format='commit %%h  %%ad  %%s'; echo 'uncommitted / untracked (empty = none):'; git status --short"
echo ======================================
echo Connecting to organizer PC: %TARGET%
if "%~1"=="" (
    "%BASH%" scripts/core/run_realrobot.sh "%TARGET%"
) else (
    "%BASH%" scripts/core/run_realrobot.sh %*
)

pause
