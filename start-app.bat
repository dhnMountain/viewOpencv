@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "PATH=D:\opencv\build\x64\vc16\bin;%PATH%"
set "ELECTRON_RUN_AS_NODE="

if not exist "build\bin\vision_node.exe" (
  echo [x] 未找到 build\bin\vision_node.exe，请先构建后端
  pause
  exit /b 1
)
if not exist "web\index.html" (
  echo [x] 未找到前端产物 web\index.html，请先在 frontend 目录执行 npm install 与 npm run build
  pause
  exit /b 1
)
if not exist "frontend\node_modules\electron\dist\electron.exe" (
  echo [x] 未安装 Electron，请先在 frontend 目录执行 npm install
  pause
  exit /b 1
)

start "" /d "%~dp0frontend" "%~dp0frontend\node_modules\electron\dist\electron.exe" .
