@echo off
chcp 65001 >nul
cd /d "%~dp0"

rem 读取配置窗口生成的依赖路径（优先），否则退回环境变量 OpenCV_DIR
if exist "data\build-env.cmd" (
  call "data\build-env.cmd"
) else if defined OpenCV_DIR (
  set "PATH=%OpenCV_DIR%\x64\vc16\bin;%OpenCV_DIR%\x64\vc17\bin;%PATH%"
)

if not exist "build\bin\vision_node.exe" (
  echo [x] 未找到 build\bin\vision_node.exe，请先运行 setup.bat 构建后端
  pause
  exit /b 1
)

echo.
echo   Vision Node  ·  http://127.0.0.1:8848
echo   关闭此窗口即停止服务
echo.
start "" cmd /c "timeout /t 2 >nul & start http://127.0.0.1:8848"
build\bin\vision_node.exe --port 8848 --web web
pause
