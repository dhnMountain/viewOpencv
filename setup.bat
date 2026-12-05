@echo off
rem npm/Vite 输出 UTF-8（含 ✓、│ 等符号），默认 936 代码页会显示成乱码
chcp 65001 >nul
cd /d "%~dp0"
title Vision Node - Setup

echo.
echo   Vision Node  /  Environment Setup
echo   ----------------------------------------
echo.

REM 1. Frontend deps (the setup window itself is Electron, install it first)
if not exist "frontend\node_modules\electron\dist\electron.exe" (
  echo [1/3] Electron missing, installing frontend deps ...
  pushd frontend
  call npm install
  popd
  if errorlevel 1 goto :fail
) else (
  echo [1/3] Electron ready
)

REM 2. Build the frontend (produces web/setup.html for the setup window)
if not exist "web\setup.html" (
  echo [2/3] setup.html missing, building frontend ...
  pushd frontend
  call npm run build
  popd
  if errorlevel 1 goto :fail
) else (
  echo [2/3] Setup window page ready
)

REM 3. Launch the setup window in setup mode (does not spawn the backend)
echo [3/3] Launching setup window ...
set "VN_SETUP=1"
set "ELECTRON_RUN_AS_NODE="
start "" /d "%~dp0frontend" "%~dp0frontend\node_modules\electron\dist\electron.exe" .
exit /b 0

:fail
echo.
echo [x] Frontend deps failed. Check the npm output above and retry.
pause
exit /b 1
