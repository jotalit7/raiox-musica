"""Raio-X da Música - servidor local. Abra pelo INICIAR.bat."""
import json
import os
import queue
import re
import shutil
import subprocess
import threading
import time
import traceback
import uuid
import webbrowser
from pathlib import Path

import uvicorn
from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

import engine
import midi as midi_mod

BASE = Path(__file__).resolve().parent
PROJETOS = BASE / "projetos"
PROJETOS.mkdir(exist_ok=True)
PASTA_MIDI = BASE / "MIDI para o FL"
PASTA_MIDI.mkdir(exist_ok=True)
PORTA = int(os.environ.get("RAIOX_PORTA", "8765"))

app = FastAPI(title="Raio-X da Música")
TRABALHOS = {}
FILA = queue.Queue()
ID_OK = re.compile(r"^[a-f0-9]{12}$")


def _baixar_link(url, pasta):
    import yt_dlp
    base = {"quiet": True, "no_warnings": True, "noplaylist": True,
            "ffmpeg_location": str(Path(engine.FFMPEG).parent)}
    with yt_dlp.YoutubeDL(base) as y:
        info = y.extract_info(url, download=False)
    if (info.get("duration") or 0) > engine.MAX_SEGUNDOS:
        raise ValueError("Música muito longa: o limite é 10 minutos.")
    opcoes = dict(base, format="bestaudio/best", outtmpl=str(pasta / "download.%(ext)s"))
    with yt_dlp.YoutubeDL(opcoes) as y:
        info = y.extract_info(url, download=True)
        caminho = Path(y.prepare_filename(info))
    return caminho, info.get("title") or "Música do link"


def _trabalhador():
    while True:
        tid, pedido = FILA.get()
        job = TRABALHOS[tid]
        pasta = PROJETOS / tid

        def progresso(etapa, pct):
            job.update(etapa=etapa, pct=pct)

        try:
            origem, titulo = pedido.get("arquivo"), pedido.get("titulo")
            if pedido.get("link"):
                progresso("Baixando o áudio do link", 1)
                origem, titulo = _baixar_link(pedido["link"], pasta)
            engine.analisar(pasta, origem, titulo, pedido["pecas"], progresso, pedido.get("maxima", False))
            Path(origem).unlink(missing_ok=True)
            job.update(pronto=True)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            job.update(erro=str(e) or e.__class__.__name__)
            shutil.rmtree(pasta, ignore_errors=True)
        finally:
            job["fim"] = time.time()


threading.Thread(target=_trabalhador, daemon=True).start()


@app.get("/api/sistema")
def sistema():
    return {"dispositivo": engine.dispositivo(), "teste": engine.MODO_TESTE}


@app.post("/api/analisar")
async def analisar(arquivo: UploadFile | None = File(None), link: str = Form(""), pecas: str = Form("1"),
                   qualidade: str = Form("rapida")):
    link = link.strip()
    if not arquivo and not link:
        raise HTTPException(400, "Envie um arquivo de áudio ou cole um link.")
    if link and not re.match(r"^https?://", link):
        raise HTTPException(400, "O link precisa começar com http:// ou https://")
    tid = uuid.uuid4().hex[:12]
    pasta = PROJETOS / tid
    pasta.mkdir()
    pedido = {"pecas": pecas == "1", "maxima": qualidade == "maxima"}
    if arquivo and arquivo.filename:
        ext = Path(arquivo.filename).suffix.lower()[:6] or ".audio"
        destino = pasta / ("entrada" + ext)
        with open(destino, "wb") as f:
            shutil.copyfileobj(arquivo.file, f)
        pedido.update(arquivo=destino, titulo=Path(arquivo.filename).stem)
    else:
        pedido.update(link=link)
    TRABALHOS[tid] = {"etapa": "Na fila", "pct": 0, "inicio": time.time(), "pronto": False, "erro": None}
    FILA.put((tid, pedido))
    return {"id": tid}


@app.get("/api/status/{tid}")
def status(tid: str):
    job = TRABALHOS.get(tid)
    if not job:
        raise HTTPException(404, "Análise não encontrada")
    return {**{k: job.get(k) for k in ("etapa", "pct", "pronto", "erro")},
            "segundos": round((job.get("fim") or time.time()) - job["inicio"])}


@app.get("/api/projetos")
def projetos():
    itens = []
    for p in PROJETOS.iterdir():
        r = p / "resultado.json"
        if r.exists():
            d = json.loads(r.read_text(encoding="utf-8"))
            itens.append({"id": d["id"], "titulo": d["titulo"], "bpm": d["bpm"], "tom": d["tom"],
                          "duracao": d["duracao"], "faixas": len(d["faixas"]), "criadoEm": d.get("criadoEm"),
                          "mtime": r.stat().st_mtime})
    itens.sort(key=lambda x: -x["mtime"])
    return itens


@app.delete("/api/projetos/{tid}")
def apagar(tid: str):
    if not ID_OK.match(tid):
        raise HTTPException(400, "id inválido")
    shutil.rmtree(PROJETOS / tid, ignore_errors=True)
    return JSONResponse({"ok": True})


# ------------------------------------------------------------------ MIDI: copiar / arrastar
def _limpo(txt):
    txt = re.sub(r"\s*[\\/]\s*", "-", str(txt))
    return re.sub(r'[:*?"<>|]+', "", txt).strip()[:60] or "musica"


def _gerar_midi(tid, faixa, modo="trecho", ini=None, fim=None):
    if not ID_OK.match(tid):
        raise HTTPException(400, "id inválido")
    pasta = PROJETOS / tid
    r = pasta / "resultado.json"
    if not r.exists():
        raise HTTPException(404, "Análise não encontrada")
    R = json.loads(r.read_text(encoding="utf-8"))
    faixas = {f["id"]: f for f in R["faixas"]}
    bateria = [f for f in R["faixas"] if f["id"] in engine.PECAS_BATERIA or f["id"] == "drums"]
    if faixa == "kit":
        if not bateria:
            raise HTTPException(404, "Esta música não tem bateria separada")
        alvo, nome_el, eh_bateria = bateria, "Bateria completa", True
    elif faixa in faixas:
        alvo, nome_el = [faixas[faixa]], faixas[faixa]["nome"]
        eh_bateria = faixas[faixa] in bateria
    else:
        raise HTTPException(404, "Elemento não encontrado")
    n = len(R["compassos"])
    if modo == "padrao":
        notas = [x for f in alvo for x in midi_mod.notas_padrao(f.get("padrao"), f["id"])]
        if not notas:
            raise HTTPException(404, "Esse elemento não tem padrão de 16 passos")
        b0, b1, rotulo = 0.0, 4.0, "padrão 1 compasso"
    else:
        ini = max(0, int(ini or 0))
        fim = min(n, int(fim if fim is not None else n))
        notas = [x for f in alvo for x in midi_mod.ler_notas(pasta, f["id"])]
        b0, b1 = ini * 4.0, fim * 4.0
        sec = next((s for s in R["secoes"] if s["ini"] == ini and s["fim"] == fim), None)
        rotulo = "música inteira" if (ini == 0 and fim == n) else (
            f"{sec['nome']} comp {ini + 1}-{fim}" if sec else f"comp {ini + 1}-{fim}")
    nome = f"{_limpo(R['titulo'])} - {_limpo(nome_el)} - {rotulo} ({R['bpm']} BPM).mid"
    destino = PASTA_MIDI / _limpo(R["titulo"]) / nome
    _, qtd = midi_mod.salvar_midi(notas, R["bpm"], destino, f"{nome_el} (Raio-X)", eh_bateria, b0, b1)
    if qtd == 0:
        destino.unlink(missing_ok=True)
        raise HTTPException(404, "Nenhuma nota desse elemento nesse trecho")
    return destino, qtd


def _para_area_de_transferencia(caminho):
    """No Windows, coloca o arquivo .mid na área de transferência (Ctrl+V cola o arquivo)."""
    if os.name != "nt":
        return False
    lit = str(caminho).replace("'", "''")
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-STA", "-Command", f"Set-Clipboard -LiteralPath '{lit}'"],
                           capture_output=True, timeout=15, creationflags=0x08000000)
        return r.returncode == 0
    except Exception:  # noqa: BLE001
        return False


@app.post("/api/copiar")
def copiar(dados: dict = Body(...)):
    destino, qtd = _gerar_midi(str(dados.get("id", "")), str(dados.get("faixa", "")), dados.get("modo", "trecho"),
                               dados.get("ini"), dados.get("fim"))
    return {"arquivo": destino.name, "pasta": str(PASTA_MIDI), "notas": qtd,
            "areaTransferencia": _para_area_de_transferencia(destino)}


@app.get("/api/midi/{tid}/{faixa}")
def baixar_midi(tid: str, faixa: str, modo: str = "trecho", ini: int | None = None, fim: int | None = None):
    destino, _ = _gerar_midi(tid, faixa, modo, ini, fim)
    return FileResponse(destino, media_type="audio/midi", filename=destino.name)


@app.post("/api/abrir-pasta")
def abrir_pasta():
    if os.name == "nt":
        os.startfile(str(PASTA_MIDI))  # noqa: S606
        return {"ok": True}
    return {"ok": False, "pasta": str(PASTA_MIDI)}


# ------------------------------------------------------------------ abrir rápido / desligar
def _atalho_inicializacao():
    return Path(os.environ.get("APPDATA", "")) / "Microsoft/Windows/Start Menu/Programs/Startup/Raio-X da Musica.lnk"


@app.get("/api/iniciar-com-windows")
def iniciar_com_windows():
    return {"suportado": os.name == "nt", "ligado": os.name == "nt" and _atalho_inicializacao().exists()}


@app.post("/api/iniciar-com-windows")
def mudar_iniciar_com_windows(dados: dict = Body(...)):
    if os.name != "nt":
        raise HTTPException(400, "Só funciona no Windows")
    atalho = _atalho_inicializacao()
    if dados.get("ligado"):
        vbs = str(BASE / "Raio-X.vbs").replace("'", "''")
        lnk = str(atalho).replace("'", "''")
        ico = str(BASE / "static" / "raiox.ico").replace("'", "''")
        cmd = (f"$s=(New-Object -ComObject WScript.Shell).CreateShortcut('{lnk}'); $s.TargetPath='wscript.exe'; "
               f"$s.Arguments='\"{vbs}\"'; $s.WorkingDirectory='{str(BASE).replace("'", "''")}'; $s.IconLocation='{ico}'; $s.Save()")
        subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, timeout=20,
                       creationflags=0x08000000)
    else:
        atalho.unlink(missing_ok=True)
    return iniciar_com_windows()


@app.post("/api/desligar")
def desligar():
    threading.Timer(0.5, lambda: os._exit(0)).start()
    return {"ok": True}


app.mount("/projetos", StaticFiles(directory=PROJETOS), name="projetos")
app.mount("/", StaticFiles(directory=BASE / "static", html=True), name="site")

if __name__ == "__main__":
    url = f"http://127.0.0.1:{PORTA}"
    import socket
    with socket.socket() as sk:
        sk.settimeout(1)
        if sk.connect_ex(("127.0.0.1", PORTA)) == 0:  # já está aberto: só mostra
            webbrowser.open(url)
            raise SystemExit(0)
    print("\n  Raio-X da Musica rodando em", url)
    print("  Para fechar, feche esta janela.\n")
    if os.environ.get("RAIOX_SEM_NAVEGADOR") != "1":
        def _abrir_quando_pronto():
            for _ in range(240):  # espera até 60 s o servidor responder
                with socket.socket() as k:
                    k.settimeout(0.5)
                    if k.connect_ex(("127.0.0.1", PORTA)) == 0:
                        webbrowser.open(url)
                        return
                time.sleep(0.25)

        threading.Thread(target=_abrir_quando_pronto, daemon=True).start()
    uvicorn.run(app, host="127.0.0.1", port=PORTA, log_level="warning")
