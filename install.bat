@echo off
cd /d %~dp0
title Installing Sky Fighter Detector dependencies
echo Installing numpy, Pillow, OpenCV and ultralytics (YOLOv8)...
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
echo.
echo Done. Double-click run.bat to start.
echo First webcam run downloads yolov8n.pt automatically.
pause
