@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ===================================================
echo   Clarity Studio - Cai dat va Deploy len Modal
echo ===================================================
echo.

where python >nul 2>nul
if errorlevel 1 (
    echo [LOI] May ban chua cai Python!
    echo Hay tai Python 3.11+ tai https://www.python.org/downloads/
    echo (Nho tich chon "Add Python to PATH" khi cai).
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Dang tao moi truong ao (.venv) va cai thu vien...
    python -m venv .venv
    if errorlevel 1 (
        echo [LOI] Khong tao duoc .venv.
        pause
        exit /b 1
    )
    .\.venv\Scripts\python.exe -m pip install --upgrade pip
    .\.venv\Scripts\pip.exe install -r requirements-local.txt
) else (
    echo [1/3] Da co san .venv, bo qua buoc cai dat.
)

if not exist "%USERPROFILE%\.modal.toml" (
    echo.
    echo [2/3] Trinh duyet se mo ra de ban dang nhap tai khoan Modal...
    .\.venv\Scripts\python.exe -m modal setup
) else (
    echo [2/3] Da ket noi tai khoan Modal.
)

echo.
echo [3/3] Dang deploy Clarity Studio len Modal...
echo (Luu y: Mat khau mac dinh la seedvr2-1234, ban nen doi trong app_core\config.py)
echo.
.\.venv\Scripts\python.exe -m modal deploy modal_app.py
echo.
echo ===================================================
echo   XONG! Copy link https://...modal.run o tren de su dung.
echo ===================================================
pause
