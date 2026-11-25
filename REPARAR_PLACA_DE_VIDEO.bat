@echo off
chcp 65001 >nul
title Raio-X - ativar placa de video
cd /d "%~dp0"
echo.
echo  Este reparo faz o Raio-X usar a placa de video NVIDIA (fica muito mais rapido).
echo  Baixa cerca de 2,5 GB. Feche o Raio-X antes de continuar.
echo.
nvidia-smi >nul 2>nul
if errorlevel 1 (
  echo  Nao encontrei placa NVIDIA com driver instalado.
  echo  Atualize o driver pelo app NVIDIA ou pelo site nvidia.com e tente de novo.
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
  echo  Rode o INICIAR.bat primeiro.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m pip install --force-reinstall --no-deps torch torchaudio --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 (
  echo.
  echo  Nao deu certo. Tire um print desta janela e mande para o Claude.
  pause
  exit /b 1
)
echo.
".venv\Scripts\python.exe" -c "import torch; print('  Placa em uso:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NENHUMA - mande um print para o Claude')"
echo.
echo  Pronto. Abra o INICIAR.bat de novo.
pause
