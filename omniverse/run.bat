@echo off
setlocal

:: ============================================================
:: AIDA Flight Simulator — Quick Start
:: Launches Omniverse Kit with the Cessna 172 flight scene
:: ============================================================

:: Kit 107.3 — required for Cesium for Omniverse v0.27.0 (Python 3.11)
:: To switch back to Kit 109: uncomment the line below and comment out 107.3
:: Kit 109 alternative: set KIT_DIR to your kit-kernel 109.x folder if you are not using Cesium.
:: Point KIT_DIR at your local Omniverse Kit install (Kit 107.3 is required for Cesium for Omniverse v0.27.0).
if not defined KIT_DIR set KIT_DIR=%USERPROFILE%\packman-repo\chk\kit-kernel\107.3.0+feature.199947.b0a86421.gl.windows-x86_64.release
set KIT_EXE=%KIT_DIR%\kit.exe
set KIT_APP=%KIT_DIR%\apps\omni.app.full.kit
set OMNIVERSE_ROOT=%~dp0
if "%OMNIVERSE_ROOT:~-1%"=="\" set OMNIVERSE_ROOT=%OMNIVERSE_ROOT:~0,-1%
set EXT_DIR=%OMNIVERSE_ROOT%\extensions
set SCENE=%OMNIVERSE_ROOT%\assets\environments\flight_scene.usd

echo ============================================================
echo   AIDA Flight Simulator — Cessna 172
echo   Route: SN65 (Lake Waltanna) -^> KHUT (Hutchinson)
echo   Terrain: Cesium World Terrain + Bing Maps Aerial
echo ============================================================
echo.
echo   Kit:       %KIT_EXE%
echo   Scene:     %SCENE%
echo   Extensions: aida.flight, cesium.omniverse
echo.

if not exist "%KIT_EXE%" (
    echo ERROR: Kit executable not found at %KIT_EXE%
    echo Set the KIT_DIR environment variable to your Omniverse Kit folder and run again.
    pause
    exit /b 1
)

if not exist "%SCENE%" (
    echo WARNING: Scene file not found. Regenerating...
    echo Running: python create_flight_scene.py
    python "%OMNIVERSE_ROOT%\assets\environments\create_flight_scene.py"
    echo.
)

:: Kill any stale proxy instances from previous runs
for /f "tokens=5" %%p in ('netstat -ano ^| findstr "LISTENING" ^| findstr ":8899"') do (
    powershell -Command "Stop-Process -Id %%p -Force -ErrorAction SilentlyContinue" 2>nul
)

:: Start local HTTPS proxy to work around libcurl 8.2.1 DNS bug in Cesium
echo Starting Cesium DNS proxy on localhost:8899...
echo   Log: %OMNIVERSE_ROOT%\cesium_proxy.log
start /b python "%OMNIVERSE_ROOT%\cesium_proxy.py"
set HTTPS_PROXY=http://127.0.0.1:8899
set HTTP_PROXY=http://127.0.0.1:8899
set NO_PROXY=localhost,127.0.0.1
:: Give proxy a moment to bind
timeout /t 1 /nobreak > nul

echo Starting Omniverse Kit...
echo Press Play in the viewport to begin the flight.
echo.

"%KIT_EXE%" "%KIT_APP%" ^
    --ext-folder "%EXT_DIR%" ^
    --enable aida.flight ^
    --enable cesium.omniverse ^
    --/app/useFabricSceneDelegate=true ^
    "%SCENE%"

:: Clean up proxy on exit
taskkill /f /im python.exe /fi "WINDOWTITLE eq cesium_proxy*" > nul 2>&1

endlocal
