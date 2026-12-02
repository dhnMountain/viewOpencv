@echo off
chcp 65001 >nul
cd /d "%~dp0"
title Vision Node - 环境配置

echo.
echo   Vision Node  /  环境与依赖配置
echo   ----------------------------------------
echo.

REM 1. 前端依赖（配置窗口本身就是 Electron，必须先装）
if not exist "frontend\node_modules\electron\dist\electron.exe" (
  echo [1/3] 未检测到 Electron，正在安装前端依赖...
  pushd frontend
  call npm install
  popd
  if errorlevel 1 goto :fail
) else (
  echo [1/3] Electron 已就绪
)

REM 2. 构建前端（setup.html 配置窗口在此步产出）
if not exist "web\setup.html" (
  echo [2/3] 未检测到配置窗口页面，正在构建前端...
  pushd frontend
  call npm run build
  popd
  if errorlevel 1 goto :fail
) else (
  echo [2/3] 配置窗口页面已就绪
)

REM 3. 以 setup 模式启动配置窗口（不拉起后端）
echo [3/3] 启动配置窗口...
set "VN_SETUP=1"
set "ELECTRON_RUN_AS_NODE="
start "" /d "%~dp0frontend" "%~dp0frontend\node_modules\electron\dist\electron.exe" .
exit /b 0

:fail
echo.
echo [x] 前端依赖准备失败，请检查上方的 npm 报错
pause
exit /b 1
