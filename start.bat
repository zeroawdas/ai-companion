@echo off
cd /d "%~dp0"

rem Skip Streamlit first-run email prompt (otherwise a fresh machine blocks on it)
if not exist "%USERPROFILE%\.streamlit\credentials.toml" (
  if not exist "%USERPROFILE%\.streamlit" mkdir "%USERPROFILE%\.streamlit"
  > "%USERPROFILE%\.streamlit\credentials.toml" echo [general]
  >> "%USERPROFILE%\.streamlit\credentials.toml" echo email = ""
)

rem Optional: if .env defines LIVE2D_DIR, start the Live2D avatar server in background
set "LIVE2D_DIR="
if exist ".env" for /f "usebackq tokens=1,* delims==" %%a in ('findstr /b "LIVE2D_DIR=" .env 2^>nul') do set "LIVE2D_DIR=%%b"
if defined LIVE2D_DIR if exist "%LIVE2D_DIR%\package.json" start "XiaomanLive2D" /min cmd /c "cd /d "%LIVE2D_DIR%" && npm run dev"

echo.
echo  ============================================
echo    AI Companion (Xiaoman) starting...
echo    Browser will open http://localhost:8501
echo    Close this window to stop the service
echo  ============================================
echo.

python -m streamlit run app.py
pause
