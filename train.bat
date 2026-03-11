@echo off
echo =====================================================
echo   PLANT DISEASE AI - TRAINING SETUP
echo =====================================================
echo.

REM ---- Step 1: Install CPU-only PyTorch (saves ~2GB) ----
echo [1/3] Installing PyTorch (CPU edition)...
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu --quiet

REM ---- Step 2: Install other dependencies ----
echo [2/3] Installing other dependencies...
pip install onnxruntime fastapi uvicorn[standard] python-multipart Pillow numpy scikit-learn matplotlib aiofiles --quiet

REM ---- Step 3: Start training ----
echo [3/3] Starting training...
echo.
echo   Epochs     : 20
echo   Batch size : 16
echo   Image size : 160x160
echo   Device     : CPU
echo.
echo   Estimated time: 1.5 - 3 hours on CPU
echo   Check progress below. Best model auto-saves to models/
echo.

python src/train.py --data_dir data/ --epochs 20 --batch_size 16 --img_size 160

echo.
echo =====================================================
echo   Training complete! Run serve.bat to start the UI.
echo =====================================================
pause
