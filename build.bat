@echo off
REM Builds dist\TapoCamerasSetup-<version>.exe. Needs Python 3.13 and Inno Setup 6.
setlocal
cd /d "%~dp0"

set "iscc=%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe"
if not exist "%iscc%" set "iscc=%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe"
if not exist "%iscc%" echo Install Inno Setup 6 first: https://jrsoftware.org/isdl.php & exit /b 1

if not exist ".venv\Scripts\python.exe" python -m venv .venv || goto :error
set "python=.venv\Scripts\python.exe"

REM Old installers would only pile up.
del /q dist\TapoCamerasSetup-*.exe 2>nul

echo Tools ...
"%python%" -m pip install --disable-pip-version-check --quiet -r requirements.txt -r requirements-dev.txt || goto :error
echo Program ...
"%python%" -m PyInstaller --noconfirm --clean --log-level WARN --workpath build --distpath dist installer\tapoview.spec || goto :error
echo Testing the program ...
"%python%" smoke.py --built check_built || goto :error
echo Installer ...
"%iscc%" /Q installer\installer.iss || goto :error
rmdir /s /q build
dir /b dist\*.exe
exit /b 0

:error
echo.
echo The build failed - see the messages above.
exit /b 1
