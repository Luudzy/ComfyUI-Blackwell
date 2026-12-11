@echo off
setlocal
rem Usage: blackwell_profile.bat [QUALITY|BALANCED]
rem QUALITY keeps bf16 math. BALANCED adds fp16 accumulation and Comfy Kitchen INT8 attention (approximate, E2).
set "PROFILE=%~1"
if "%PROFILE%"=="" set "PROFILE=BALANCED"
set "FLAGS="
if /I "%PROFILE%"=="BALANCED" set "FLAGS=--fast fp16_accumulation --use-ck-attention"
if /I not "%PROFILE%"=="BALANCED" if /I not "%PROFILE%"=="QUALITY" (
    echo Unknown profile %PROFILE%. Use QUALITY or BALANCED.
    exit /b 1
)
cd /d "%~dp0"
echo Profile: %PROFILE% %FLAGS%
".venv\Scripts\python.exe" main.py --listen 127.0.0.1 --port 8189 --auto-launch %FLAGS%
