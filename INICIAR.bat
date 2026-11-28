@echo off
chcp 65001 >nul
title Raio-X da Musica
cd /d "%~dp0"

if "%~1"=="ja_atualizado" goto POS_ATUALIZACAO

rem ---- Ja esta aberto? Entao so abre o navegador (rapido) ----
powershell -NoProfile -Command "try{Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8765/api/sistema -TimeoutSec 2 | Out-Null; exit 0}catch{exit 1}" >nul 2>nul
if not errorlevel 1 (
  start "" http://127.0.0.1:8765
  exit /b 0
)

rem ================= ATUALIZACAO AUTOMATICA (GitHub) =================
where git >nul 2>nul
if errorlevel 1 (
  echo  Instalando o Git, que traz as atualizacoes ^(so uma vez^)...
  winget install -e --id Git.Git --accept-package-agreements --accept-source-agreements
  set "PATH=%PATH%;%ProgramFiles%\Git\cmd;%LOCALAPPDATA%\Programs\Git\cmd"
)
where git >nul 2>nul
if errorlevel 1 (
  echo  Nao consegui instalar o Git: abrindo a versao atual, sem atualizar.
  goto POS_ATUALIZACAO
)
if not exist ".git" (
  echo.
  echo  Ligando o Raio-X ao GitHub ^(so uma vez^).
  echo  Se abrir o navegador pedindo login, entre com a conta jotalit7 e autorize.
  echo.
  git init -q
  git remote add origin https://github.com/jotalit7/raiox-musica.git
)
echo  Procurando atualizacao...
git fetch -q origin main
if errorlevel 1 (
  echo  Sem internet ou sem login no GitHub: abrindo a versao atual.
  goto POS_ATUALIZACAO
)
rem O bloco abaixo e lido inteiro antes de rodar, entao pode trocar este proprio arquivo.
(
  git reset -q --hard origin/main
  call "%~f0" ja_atualizado
  exit /b
)

:POS_ATUALIZACAO
if exist ".venv\instalado.txt" goto CONFERIR

echo.
echo  ==========================================================
echo   RAIO-X DA MUSICA - instalacao (so na primeira vez)
echo   Leva de 10 a 20 minutos e baixa cerca de 3 GB.
echo   Nao feche esta janela.
echo  ==========================================================
echo.

if exist ".venv\Scripts\python.exe" goto PACOTES

rem ---- 1. Achar ou instalar o Python ----
set "PYCMD="
py -3.12 -c "import sys" >nul 2>nul && set "PYCMD=py -3.12"
if not defined PYCMD py -3.13 -c "import sys" >nul 2>nul && set "PYCMD=py -3.13"
if not defined PYCMD py -3.11 -c "import sys" >nul 2>nul && set "PYCMD=py -3.11"
if defined PYCMD goto CRIAR

echo [1/4] Instalando o Python 3.12...
winget install -e --id Python.Python.3.12 --scope user --accept-package-agreements --accept-source-agreements
if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" (
  "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" -m venv .venv
  goto PACOTES
)
echo.
echo  Nao consegui instalar o Python automaticamente.
echo  Instale o Python 3.12 pelo site python.org (marque "Add to PATH")
echo  e abra este INICIAR.bat de novo.
pause
exit /b 1

:CRIAR
echo [1/4] Criando o ambiente do app...
%PYCMD% -m venv .venv

:PACOTES
set "PY=.venv\Scripts\python.exe"
"%PY%" -m pip install --upgrade pip >nul

set "GPU=0"
nvidia-smi >nul 2>nul && set "GPU=1"
if "%GPU%"=="1" (
  echo [2/4] Placa de video NVIDIA encontrada: instalando a IA com aceleracao...
  "%PY%" -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
  if errorlevel 1 "%PY%" -m pip install torch torchaudio
) else (
  echo [2/4] Sem placa NVIDIA: instalando a IA para o processador...
  "%PY%" -m pip install torch torchaudio
)
if errorlevel 1 goto FALHA

echo [3/4] Instalando o restante...
"%PY%" -m pip install -r requirements.txt
if errorlevel 1 goto FALHA

echo ok> ".venv\instalado.txt"
copy /y requirements.txt ".venv\requirements_instalado.txt" >nul
echo [4/4] Instalacao concluida!

:CONFERIR
rem ---- So instala biblioteca nova se a lista mudou ----
fc /b requirements.txt ".venv\requirements_instalado.txt" >nul 2>nul
if errorlevel 1 (
  echo Conferindo bibliotecas da versao nova...
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
  if errorlevel 1 goto FALHA
  copy /y requirements.txt ".venv\requirements_instalado.txt" >nul
)

:RODAR
rem ---- Icone na area de trabalho (so cria uma vez) ----
powershell -NoProfile -Command "$p=[Environment]::GetFolderPath('Desktop')+'\Raio-X da Musica.lnk'; if(!(Test-Path $p)){$s=(New-Object -ComObject WScript.Shell).CreateShortcut($p); $s.TargetPath='wscript.exe'; $s.Arguments='\"%~dp0Raio-X.vbs\"'; $s.WorkingDirectory='%~dp0'; $s.IconLocation='%~dp0static\raiox.ico'; $s.Description='Raio-X da Musica'; $s.Save()}" >nul 2>nul
echo.
echo  Abrindo o Raio-X no navegador...
echo  (A primeira musica baixa os modelos de IA, cerca de 500 MB. Depois fica rapido.)
echo  Para fechar o app, feche esta janela.
echo.
".venv\Scripts\python.exe" app.py
if "%RAIOX_OCULTO%"=="1" exit /b 0
pause
exit /b 0

:FALHA
if "%RAIOX_OCULTO%"=="1" (
  start "Raio-X - erro" cmd /k "echo. & echo  O Raio-X nao conseguiu abrir. Abra o INICIAR.bat da pasta RaioX para ver o erro e mande um print para o Claude."
  exit /b 1
)
echo.
echo  Algo deu errado na instalacao. Tire um print desta janela e mande para o Claude.
pause
exit /b 1
