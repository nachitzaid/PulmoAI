@echo off
setlocal
cd /d "%~dp0.." || exit /b 1
if exist "PulmoAI" (
    echo PulmoAI existe deja. Aucun changement.
    pause
    exit /b 1
)
if not exist "%~dp0experiments\5500\PulmoAI_execute.ipynb" (
    echo Attendez la fin de l'entrainement et du notebook.
    pause
    exit /b 1
)
if not exist "%~dp0PulmoAI.code-workspace" exit /b 1
if /i not "%~dp0"=="%CD%\chest-xray-classifier-main\" exit /b 1
ren "chest-xray-classifier-main" "PulmoAI"
if errorlevel 1 (
    echo Fermez Streamlit, VS Code et les terminaux du projet puis reessayez.
    pause
    exit /b 1
)
echo Dossier renomme en PulmoAI.
