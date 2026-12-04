@echo off
setlocal
cd /d "%~dp0"

set "DEMO_PYTHON=python"
if exist ".venv\Scripts\python.exe" set "DEMO_PYTHON=%CD%\.venv\Scripts\python.exe"
set "DEMO_PORT=8051"
set "DEMO_URL=http://127.0.0.1:%DEMO_PORT%"

if not exist "resultados\ruta_a_v1\modelo.joblib" goto missing
if not exist "resultados\ruta_a_v1\ejemplos_demo.json" goto missing

start "FinalML - Servicio" "%DEMO_PYTHON%" -u -m aplicacion.servicio --port %DEMO_PORT%
powershell.exe -NoProfile -Command "for ($i = 0; $i -lt 20; $i++) { try { $r = Invoke-RestMethod -Uri ($env:DEMO_URL + '/api/historial') -TimeoutSec 1; if ($r.model -eq 'arbol' -and $r.manual_entry) { exit 0 }; exit 1 } catch {}; Start-Sleep -Milliseconds 500 }; exit 1"
if errorlevel 1 goto startup_failed

start "FinalML - Generador" "%DEMO_PYTHON%" -u -m aplicacion.generador --port %DEMO_PORT% --interval 5
start "" "%DEMO_URL%/"
exit /b 0

:missing
echo Faltan el modelo final o las fichas de demostracion.
pause
exit /b 1

:startup_failed
echo No se pudo verificar el servicio de FinalML en %DEMO_URL%.
echo Si hay una demo anterior, cierra sus dos ventanas antes de volver a abrir este archivo.
pause
exit /b 1
