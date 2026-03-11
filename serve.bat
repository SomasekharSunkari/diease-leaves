@echo off
echo =====================================================
echo   PLANT DISEASE AI - STARTING SERVER
echo =====================================================
echo.

REM Check if model exists
if not exist "models\model.onnx" (
    echo WARNING: No trained model found!
    echo Run train.bat first to train the model.
    echo The server will still start but predictions will be unavailable.
    echo.
)

echo Starting FastAPI server on http://localhost:8000
echo Press Ctrl+C to stop the server.
echo.

REM Open browser after 3 seconds in background
start /b cmd /c "timeout /t 3 /nobreak >nul && start http://localhost:8000"

REM Start the server (foreground)
uvicorn api.app:app --host 0.0.0.0 --port 8000 --reload

pause
