@echo off
cd /d %~dp0
title Advanced Sky Fighter Jet and Drone Detector
python main.py %*
if errorlevel 1 (
  echo.
  echo Something went wrong. If packages are missing, run install.bat first.
  pause
)
