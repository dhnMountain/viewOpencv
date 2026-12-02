@echo off
chcp 65001 >nul
cd /d "%~dp0"

rem 读取配置窗口生成的依赖路径（优先），否则退回环境变量 OpenCV_DIR
if exist "data\build-env.cmd" (
  call "data\build-env.cmd"
) else if defined OpenCV_DIR (
  set "PATH=%OpenCV_DIR%\x64\vc16\bin;%OpenCV_DIR%\x64\vc17\bin;%PATH%"
)
set "ELECTRON_RUN_AS_NODE="

if not exist "build\bin\vision_node.exe" (
  echo [x] 未找到 build\bin\vision_node.exe，请先运行 setup.bat 构建后端
  pause
  exit /b 1
)
if not exist "web\index.html" (
  echo [x] 未找到前端产物 web\index.html，请先运行 setup.bat 构建前端
  pause
  exit /b 1
)
if not exist "frontend\node_modules\electron\dist\electron.exe" (
  echo [x] 未安装 Electron，请先运行 setup.bat
  pause
  exit /b 1
)

start "" /d "%~dp0frontend" "%~dp0frontend\node_modules\electron\dist\electron.exe" .
