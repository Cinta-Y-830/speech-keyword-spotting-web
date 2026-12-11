@echo off
chcp 65001 >nul
cd /d "%~dp0"

if not exist "checkpoints\kws_cnn.pt" (
  echo [提示] 未找到模型权重，开始训练（约 3-8 分钟）...
  py -m src.train --arch cnn --epochs 12
)

echo.
echo [启动] 网页 Demo: http://127.0.0.1:8000
start "" http://127.0.0.1:8000
py -m uvicorn app.main:app --host 0.0.0.0 --port 8000
pause
