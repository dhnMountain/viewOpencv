@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "PATH=D:\opencv\build\x64\vc16\bin;%PATH%"
echo.
echo   Vision Node  ·  http://127.0.0.1:8848
echo   关闭此窗口即停止服务
echo.
start "" cmd /c "timeout /t 2 >nul & start http://127.0.0.1:8848"
build\bin\vision_node.exe --port 8848 --web web
pause
