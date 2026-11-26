@echo off
echo ============================================================================
echo   P03 Shadow Removal - Gate 3 GPU Training ^& Ablation Runner
echo ============================================================================
echo.

echo [1/4] Verifying CUDA GPU availability...
python -c "import torch; assert torch.cuda.is_available(), 'CUDA not available! Run: pip install --upgrade --force-reinstall torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130'; print('Using GPU:', torch.cuda.get_device_name(0))"
if errorlevel 1 (
    echo.
    echo [ERROR] PyTorch CUDA is not active yet.
    echo Please run:
    echo   pip install --upgrade --force-reinstall torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130
    pause
    exit /b 1
)

echo.
echo [2/4] Training Arm D: UNetIllum (Physical, Shadow L1 only, 50 epochs)...
python src/train_illum.py --epochs 50 --batch_size 8 --lambda_bound 0.0 --seed 42 --save_dir checkpoints/illum_no_bound
if errorlevel 1 goto :error

echo.
echo [3/4] Training Arm E: UNetIllum + Boundary Regularization (50 epochs)...
python src/train_illum.py --epochs 50 --batch_size 8 --lambda_bound 1.0 --seed 42 --save_dir checkpoints
if errorlevel 1 goto :error

echo.
echo [4/4] Running Full 5-Arm Ablation Study on all 540 ISTD Test Images...
python run_ablation_study.py --direct_ckpt checkpoints/direct_best.pth --illum_ckpt checkpoints/illum_no_bound/illum_best.pth --illum_bound_ckpt checkpoints/illum_best.pth --output_dir results/ablation_study
if errorlevel 1 goto :error

echo.
echo ============================================================================
echo   ALL DONE! Results saved to results\ablation_study\ablation_results.json
echo ============================================================================
pause
exit /b 0

:error
echo.
echo [FAILED] A step exited with an error. Check the output above.
pause
exit /b 1
