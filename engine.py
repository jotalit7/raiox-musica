"""Raio-X da Música - motor de análise.

Etapas: preparar áudio -> separar instrumentos (IA) -> separar peças da bateria (IA)
-> medir ritmo, tom, acordes e estrutura -> gerar arquivos para o player.
"""
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
import librosa
import imageio_ffmpeg

import midi as midi_mod

BASE = Path(__file__).resolve().parent
MODELOS = BASE / "modelos"
TMP = BASE / ".tmp_separacao"
MODO_TESTE = os.environ.get("RAIOX_TESTE") == "1"  # usa modelos menores (só para desenvolvimento)
MAX_SEGUNDOS = 10 * 60
MODELO_VOZ_MAXIMA = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"

# ---------------------------------------------------------------- ffmpeg no PATH
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


def preparar_ambiente():
    """Garante que 'ffmpeg' e 'deno' sejam achados pelas bibliotecas."""
    pasta_bin = BASE / ".bin"
    pasta_bin.mkdir(exist_ok=True)
    nome = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    destino = pasta_bin / nome
    if not destino.exists():
        shutil.copy(FFMPEG, destino)
        os.chmod(destino, 0o755)
    scripts = Path(sys.prefix) / ("Scripts" if os.name == "nt" else "bin")
    os.environ["PATH"] = os.pathsep.join([str(pasta_bin), str(scripts), os.environ.get("PATH", "")])


preparar_ambiente()


def rodar_ffmpeg(args):
    r = subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", *map(str, args)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("Não consegui ler esse áudio: " + (r.stderr.strip()[-300:] or "erro no ffmpeg"))


def dispositivo():
    try:
        import torch
        if torch.cuda.is_available():
            return "Placa de vídeo " + torch.cuda.get_device_name(0)
    except Exception:
        pass
    if shutil.which("nvidia-smi"):
        return "Processador (CPU) — sua placa NVIDIA NÃO está sendo usada: feche o app e rode REPARAR_PLACA_DE_VIDEO.bat"
    return "Processador (CPU) — mais lento"


# arquivo que cada modelo baixa na primeira vez (para avisar o download separado do processamento)
ARQUIVO_MODELO = {
    "htdemucs_6s.yaml": ("5c90dfd2-34c22ccb.th", "separação em 6 faixas", 55),
    "MDX23C-DrumSep-aufr33-jarredou.ckpt": ("MDX23C-DrumSep-aufr33-jarredou.ckpt", "peças da bateria", 440),
    "model_bs_roformer_ep_317_sdr_12.9755.ckpt": ("model_bs_roformer_ep_317_sdr_12.9755.ckpt", "voz em qualidade máxima", 640),
}
SEGUNDOS_DOWNLOAD = [0.0]


# ---------------------------------------------------------------- catálogo de elementos
ELEMENTOS = {
    "vocals": ("Vocal", "voz", "#E879F9",
               "Voz principal e vocais de apoio juntos. Ouça isolado para perceber os efeitos (reverb, delay, autotune) e as dobras de voz. No FL: grave a voz seca e aplique os efeitos no Mixer."),
    "drums": ("Bateria", "bateria", "#F59E0B",
              "Bateria completa. Ative 'Separar peças da bateria' na próxima análise para ver kick, caixa e hi-hat separados, cada um com o padrão de 16 passos."),
    "kick": ("Kick (bumbo)", "bateria", "#F59E0B",
             "O bumbo marca o pulso da música. O padrão abaixo é exatamente o que você programaria no Channel Rack do FL."),
    "snare": ("Caixa / Clap", "bateria", "#FBBF24",
              "Caixa ou clap. Na maioria dos estilos cai nos tempos 2 e 4 (passos 5 e 13). Rolos e variações aparecem no fim das partes, anunciando a próxima."),
    "hh": ("Hi-hat", "bateria", "#FDE68A",
           "Chimbal (hi-hat). É ele que dá a sensação de velocidade e o groove. Em trap aparecem rolos rápidos; em pop/rock, colcheias constantes."),
    "toms": ("Toms", "bateria", "#D97706",
             "Tambores de afinação média/grave, muito usados em viradas entre uma parte e outra."),
    "ride": ("Ride", "bateria", "#FCD34D",
             "Prato de condução: faz a mesma função do hi-hat, com som mais aberto."),
    "crash": ("Crash / Pratos", "bateria", "#FEF3C7",
              "Prato de ataque. Normalmente marca o começo de uma parte nova (ex.: entrada do refrão)."),
    "bass": ("Baixo / 808", "grave", "#F87171",
             "Baixo, 808 ou sub. Quase sempre toca a nota fundamental do acorde e trabalha junto com o kick."),
    "guitar": ("Guitarra / Violão", "harmonia", "#60A5FA",
               "Guitarra ou violão. Ouça isolado para identificar se é base (acordes) ou riff/solo."),
    "piano": ("Piano / Teclas", "harmonia", "#93C5FD",
              "Piano, teclado ou e-piano. Normalmente carrega os acordes da música (veja a progressão abaixo)."),
    "other": ("Synths, pads e efeitos", "outros", "#34D399",
              "Tudo que não é voz, bateria, baixo, guitarra ou piano: sintetizadores, pads, cordas, metais, samples e efeitos. A IA atual junta tudo isso numa faixa só."),
}
ORDEM = ["vocals", "kick", "snare", "hh", "toms", "ride", "crash", "drums", "bass", "guitar", "piano", "other"]
PECAS_BATERIA = ["kick", "snare", "hh", "toms", "ride", "crash"]
MIDI_BATERIA = {"kick": 36, "snare": 38, "hh": 42, "toms": 45, "ride": 51, "crash": 49}
NOTAS = ["Dó", "Dó#", "Ré", "Ré#", "Mi", "Fá", "Fá#", "Sol", "Sol#", "Lá", "Lá#", "Si"]


# ---------------------------------------------------------------- separação (IA)
_separadores = {}


def _separador(modelo):
    from audio_separator.separator import Separator
    if modelo not in _separadores:
        TMP.mkdir(exist_ok=True)
        s = Separator(log_level=logging.WARNING, model_file_dir=str(MODELOS),
                      output_dir=str(TMP), output_format="WAV")
        s.load_model(modelo)
        _separadores[modelo] = s
    return _separadores[modelo]


def _separar(modelo, arquivo, progresso=None, pct=0):
    """Roda um modelo e devolve {nome_da_faixa: caminho}."""
    info = ARQUIVO_MODELO.get(modelo)
    if info and not (MODELOS / info[0]).exists() and modelo not in _separadores:
        if progresso:
            progresso(f"Baixando o modelo de {info[1]} (~{info[2]} MB) — só na primeira vez", pct)
        t = time.time()
        _separador(modelo)
        SEGUNDOS_DOWNLOAD[0] += time.time() - t
        if progresso:
            progresso("Separando com IA", pct + 2)
    if TMP.exists():
        shutil.rmtree(TMP, ignore_errors=True)
    TMP.mkdir(exist_ok=True)
    saidas = _separador(modelo).separate(str(arquivo))
    faixas = {}
    for s in saidas:
        p = Path(s) if os.path.isabs(s) else TMP / s
        nomes = re.findall(r"\(([^)]+)\)", p.stem)
        if nomes:
            faixas[nomes[-1].lower()] = p
    return faixas


def separar_instrumentos(wav, pasta, maxima=False, progresso=None):
    if MODO_TESTE:
        faixas = {}
        for chave, modelo in [("vocals", "kuielab_a_vocals.onnx"), ("drums", "kuielab_a_drums.onnx"),
                              ("bass", "kuielab_a_bass.onnx"), ("other", "kuielab_a_other.onnx")]:
            r = _separar(modelo, wav)
            faixas[chave] = shutil.move(str(r[chave]), pasta / f"{chave}.wav")
        return {k: Path(v) for k, v in faixas.items()}
    voz = None
    if maxima:
        # 1) voz com o BS-Roformer (melhor modelo aberto de voz); 2) o resto sai do instrumental
        r = _separar(MODELO_VOZ_MAXIMA, wav, progresso, 8)
        voz = Path(shutil.move(str(r["vocals"]), pasta / "vocals.wav"))
        wav = Path(shutil.move(str(r["instrumental"]), pasta / "_instrumental.wav"))
    r = _separar("htdemucs_6s.yaml", wav, progresso, 20 if maxima else 8)
    faixas = {k: Path(shutil.move(str(v), pasta / f"{k}.wav")) for k, v in r.items()
              if k in ELEMENTOS and not (voz and k == "vocals")}
    if voz:
        faixas["vocals"] = voz
        Path(wav).unlink(missing_ok=True)
    return faixas


def separar_bateria(wav_bateria, pasta, progresso=None):
    r = _separar("MDX23C-DrumSep-aufr33-jarredou.ckpt", wav_bateria, progresso, 50)
    return {k: Path(shutil.move(str(v), pasta / f"{k}.wav")) for k, v in r.items() if k in PECAS_BATERIA}


# ---------------------------------------------------------------- análise musical
def _carregar_mono(caminho, sr=None):
    y, s = sf.read(str(caminho), dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if sr and s != sr:
        y = librosa.resample(y, orig_sr=s, target_sr=sr)
        s = sr
    return y, s


def _compassos(y, sr, duracao, y_grave):
    tempo, batidas = librosa.beat.beat_track(y=y, sr=sr, units="time")
    bpm = float(np.atleast_1d(tempo)[0]) or 120.0
    if len(batidas) < 8:
        L = 240.0 / bpm
        inicios = list(np.arange(0, duracao, L))
        return bpm, [(float(a), float(min(a + L, duracao))) for a in inicios]
    # onde cai o "1" do compasso: fase com mais grave (kick/baixo) nas batidas
    forca = librosa.onset.onset_strength(y=y_grave, sr=sr)
    tempos = librosa.times_like(forca, sr=sr)
    nas_batidas = np.interp(batidas, tempos, forca)
    fase = int(np.argmax([nas_batidas[f::4].mean() if len(nas_batidas[f::4]) else 0 for f in range(4)]))
    inicios = list(batidas[fase::4])
    L = float(np.median(np.diff(inicios))) if len(inicios) > 1 else 240.0 / bpm
    while inicios[0] > 0.25 * L:
        inicios.insert(0, max(0.0, inicios[0] - L))
    inicios[0] = 0.0
    while inicios[-1] + L < duracao - 0.25 * L:
        inicios.append(inicios[-1] + L)
    fins = inicios[1:] + [duracao]
    return bpm, [(float(a), float(b)) for a, b in zip(inicios, fins)]


def _rms_por_compasso(y, sr, compassos):
    out = []
    for a, b in compassos:
        seg = y[int(a * sr):int(b * sr)]
        out.append(float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0)
    return np.array(out)


def _envelope(y, sr, passo=0.05):
    h = int(sr * passo)
    n = len(y) // h
    if n == 0:
        return []
    r = np.sqrt((y[: n * h].reshape(n, h) ** 2).mean(axis=1))
    return r


def _blocos(ativos):
    blocos, ini = [], None
    for i, a in enumerate(list(ativos) + [False]):
        if a and ini is None:
            ini = i
        if not a and ini is not None:
            blocos.append([ini, i])
            ini = None
    return blocos


def _tom(croma_total, acordes=()):
    maior = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
    menor = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
    notas = []
    for i in range(12):
        for perfil, modo in ((maior, "maior"), (menor, "menor")):
            notas.append((float(np.corrcoef(croma_total, np.roll(perfil, i))[0, 1]), i, modo))
    c, i, modo = max(notas)
    # tom relativo (ex.: Dó maior x Lá menor) usa as mesmas notas: desempata pelo acorde
    # que mais abre/fecha frases (1º acorde e o mais frequente)
    rel = ((i + 9) % 12, "menor") if modo == "maior" else ((i + 3) % 12, "maior")
    c_rel = next(x[0] for x in notas if x[1] == rel[0] and x[2] == rel[1])
    if acordes and c - c_rel < 0.2:
        validos = [a for a in acordes if a != "—"]
        def nome_acorde(r, m):
            return NOTAS[r] + ("m" if m == "menor" else "")
        pontos = lambda r, m: Counter(validos)[nome_acorde(r, m)] + (2 if validos and validos[0] == nome_acorde(r, m) else 0)
        if pontos(*rel) > pontos(i, modo):
            i, modo = rel
    return f"{NOTAS[i]} {modo}"


def _acorde(croma):
    if croma.sum() < 1e-6:
        return "—"
    c = croma / (np.linalg.norm(croma) + 1e-9)
    melhor, nome = -1, "—"
    for r in range(12):
        for terca, suf in ((4, ""), (3, "m")):
            t = np.zeros(12)
            t[[r, (r + terca) % 12, (r + 7) % 12]] = [1.0, 0.8, 0.8]
            s = float(c @ (t / np.linalg.norm(t)))
            if s > melhor:
                melhor, nome = s, NOTAS[r] + suf
    return nome if melhor > 0.55 else "—"


def _secoes(matriz, energia):
    n = matriz.shape[1]
    if n < 4:
        return [{"nome": "Parte A", "ini": 0, "fim": n}]
    k = int(np.clip(round(n / 6), 3, 10))
    k = min(k, n)
    bordas = sorted(set([0] + list(librosa.segment.agglomerative(matriz, k)) + [n]))
    segs = [(a, b) for a, b in zip(bordas[:-1], bordas[1:]) if b > a]
    medias = [matriz[:, a:b].mean(axis=1) for a, b in segs]
    grupos, reps = [], []
    for m in medias:
        achou = None
        for gi, r in enumerate(reps):
            cos = float(m @ r / (np.linalg.norm(m) * np.linalg.norm(r) + 1e-9))
            if cos > 0.97:
                achou = gi
                break
        if achou is None:
            reps.append(m)
            achou = len(reps) - 1
        grupos.append(achou)
    en = [float(energia[a:b].mean()) for a, b in segs]
    emax = max(en) or 1
    contagem = Counter(grupos)
    candidatos = [g for g in contagem if contagem[g] >= 2]
    refrao = max(candidatos, key=lambda g: np.mean([e for e, gg in zip(en, grupos) if gg == g])) if candidatos else None
    nomes, letra = {}, iter("ABCDEFGHIJ")
    resultado = []
    for i, ((a, b), g, e) in enumerate(zip(segs, grupos, en)):
        if i == 0 and e < 0.6 * emax and len(segs) > 2:
            nome = "Intro"
        elif i == len(segs) - 1 and e < 0.6 * emax and len(segs) > 2:
            nome = "Final"
        elif g == refrao:
            nome = "Refrão"
        else:
            if g not in nomes:
                nomes[g] = "Parte " + next(letra, "X")
            nome = nomes[g]
        resultado.append({"nome": nome, "ini": int(a), "fim": int(b)})
    return resultado


def _padrao(y, sr, compassos, ativos):
    """Padrão de 16 passos mais comum nos compassos em que a peça toca."""
    onsets = librosa.onset.onset_detect(y=y, sr=sr, units="time", backtrack=False)
    if len(onsets) == 0:
        return None, 0
    env = _envelope(y, sr, 0.02)
    pico = float(np.max(env)) if len(env) else 0
    fortes = [t for t in onsets if pico and env[min(len(env) - 1, int(t / 0.02))] > 0.12 * pico]
    padroes = []
    for i, (a, b) in enumerate(compassos):
        if not ativos[i]:
            continue
        passo = (b - a) / 16
        p = [0] * 16
        for t in fortes:
            if a - passo / 2 <= t < b - passo / 2:
                p[int(round((t - a) / passo)) % 16] = 1
        padroes.append(tuple(p))
    if not padroes:
        return None, 0
    comum, vezes = Counter(padroes).most_common(1)[0]
    return list(comum), round(100 * vezes / len(padroes))


# ---------------------------------------------------------------- pipeline completo
def analisar(pasta, origem, titulo, separar_pecas, progresso, qualidade_maxima=False):
    t0 = time.time()
    pasta = Path(pasta)
    stems_dir = pasta / "faixas"
    stems_dir.mkdir(parents=True, exist_ok=True)

    progresso("Preparando o áudio", 3)
    wav = pasta / "original.wav"
    rodar_ffmpeg(["-i", origem, "-vn", "-ac", "2", "-ar", "44100", wav])
    duracao = sf.info(str(wav)).duration
    if duracao > MAX_SEGUNDOS:
        raise ValueError("Música muito longa: o limite é 10 minutos.")
    if duracao < 5:
        raise ValueError("Áudio curto demais para analisar.")

    progresso("Separando instrumentos com IA — é a etapa mais demorada", 8)
    SEGUNDOS_DOWNLOAD[0] = 0.0
    faixas = separar_instrumentos(wav, stems_dir, qualidade_maxima, progresso)

    if separar_pecas and "drums" in faixas:
        progresso("Separando kick, caixa, hi-hat e pratos", 50)
        pecas = separar_bateria(faixas["drums"], stems_dir, progresso)
        if pecas:
            faixas.pop("drums").unlink(missing_ok=True)
            faixas.update(pecas)

    progresso("Medindo ritmo, tom, acordes e estrutura", 78)
    SR = 22050
    y_mix, _ = _carregar_mono(wav, SR)
    graves = [faixas[k] for k in ("kick", "drums", "bass") if k in faixas]
    y_grave = _carregar_mono(graves[0], SR)[0] if graves else y_mix
    bpm, compassos = _compassos(y_mix, SR, duracao, y_grave)
    n = len(compassos)

    dados = {}
    for chave, caminho in faixas.items():
        y, sr = _carregar_mono(caminho, SR)
        dados[chave] = {"y": y, "rms": _rms_por_compasso(y, SR, compassos), "env": _envelope(y, SR)}
    maior = max((d["rms"].max() for d in dados.values()), default=1) or 1

    lista, nao_achados, padroes = [], [], {}
    matriz_partes = []
    for chave in [k for k in ORDEM if k in dados]:
        d = dados[chave]
        topo = float(d["rms"].max())
        nome, cat, cor, dica = ELEMENTOS[chave]
        if topo < 0.06 * maior:
            nao_achados.append(nome)
            (stems_dir / f"{chave}.wav").unlink(missing_ok=True)
            continue
        ativos = d["rms"] >= max(0.18 * topo, 0.03 * maior)
        matriz_partes.append(d["rms"] / topo)
        env = d["env"]
        env_norm = [int(round(100 * v / (env.max() or 1))) for v in env]
        item = {
            "id": chave, "nome": nome, "categoria": cat, "cor": cor, "dica": dica,
            "arquivo": f"faixas/{chave}.mp3", "envelope": env_norm, "passoEnvelope": 0.05,
            "blocos": _blocos(ativos), "presenca": round(100 * float(ativos.mean())),
            "entra": int(np.argmax(ativos)) + 1 if ativos.any() else None,
            "padrao": None, "repeticaoPadrao": None,
        }
        if chave in PECAS_BATERIA or chave == "drums":
            p, rep = _padrao(d["y"], SR, compassos, ativos)
            item["padrao"], item["repeticaoPadrao"] = p, rep
            if p and chave in MIDI_BATERIA:
                padroes[chave] = p
        item["_ativos"] = ativos
        lista.append(item)

    # harmonia: tom e acordes por compasso
    harm = [dados[k]["y"] for k in ("bass", "piano", "guitar", "other") if k in dados]
    y_harm = np.sum(harm, axis=0) if harm else y_mix
    croma = librosa.feature.chroma_cqt(y=y_harm, sr=SR)
    tempos = librosa.times_like(croma, sr=SR)
    acordes = []
    for a, b in compassos:
        m = (tempos >= a) & (tempos < b)
        acordes.append(_acorde(croma[:, m].mean(axis=1)) if m.any() else "—")
    tom = _tom(croma.mean(axis=1), acordes)
    seq = [c for i, c in enumerate(acordes) if c != "—" and (i == 0 or c != acordes[i - 1])]
    progressao = seq[:8]

    # estrutura (partes da música)
    croma_c = np.stack([croma[:, (tempos >= a) & (tempos < b)].mean(axis=1) if ((tempos >= a) & (tempos < b)).any()
                        else np.zeros(12) for a, b in compassos], axis=1)
    energia = _rms_por_compasso(y_mix, SR, compassos)
    matriz = np.vstack([np.array(matriz_partes) if matriz_partes else np.zeros((1, n)),
                        0.5 * croma_c / (croma_c.max() or 1), (energia / (energia.max() or 1))[None, :]])
    secoes = _secoes(np.nan_to_num(matriz), energia)

    progresso("Transformando cada elemento em notas MIDI", 84)
    for item in lista:
        chave, ativos = item["id"], item.pop("_ativos")
        y = dados[chave]["y"]
        if chave in PECAS_BATERIA or chave == "drums":
            notas, tipo = midi_mod.notas_bateria(y, SR, compassos, ativos, chave), "bateria"
        elif chave == "bass":
            notas, tipo = midi_mod.notas_monofonicas(y, SR, compassos, ativos, 30, 400), "melodia"
        elif chave == "vocals":
            notas, tipo = midi_mod.notas_monofonicas(y, SR, compassos, ativos, 80, 1000), "melodia"
        else:
            acs = midi_mod.acordes_por_meio_compasso(y, SR, compassos)
            notas, tipo = midi_mod.notas_acordes(acs, ativos), "acordes"
            seq = [midi_mod.nome_acorde(a) for a in acs if a]
            item["acordesProprios"] = [c for i, c in enumerate(seq) if i == 0 or c != seq[i - 1]][:8]
        midi_mod.guardar_notas(pasta, chave, notas)
        item["midi"] = {"tipo": tipo, "notas": len(notas)}

    progresso("Preparando o player", 92)
    for item in lista:
        rodar_ffmpeg(["-i", stems_dir / f"{item['id']}.wav", "-b:a", "256k", stems_dir / f"{item['id']}.mp3"])
        (stems_dir / f"{item['id']}.wav").unlink(missing_ok=True)
    rodar_ffmpeg(["-i", wav, "-b:a", "256k", pasta / "original.mp3"])
    wav.unlink(missing_ok=True)

    midi = bool(padroes)

    resultado = {
        "id": pasta.name, "titulo": titulo, "duracao": round(duracao, 2), "bpm": round(bpm),
        "tom": tom, "compassos": [[round(a, 3), round(b, 3)] for a, b in compassos],
        "secoes": secoes, "acordes": acordes, "progressao": progressao,
        "faixas": lista, "naoEncontrados": nao_achados, "midiBateria": midi,
        "original": "original.mp3", "dispositivo": dispositivo(),
        "segundosProcessamento": round(time.time() - t0 - SEGUNDOS_DOWNLOAD[0]),
        "segundosDownload": round(SEGUNDOS_DOWNLOAD[0]), "qualidadeMaxima": bool(qualidade_maxima), "criadoEm": time.strftime("%d/%m/%Y %H:%M"),
    }
    (pasta / "resultado.json").write_text(json.dumps(resultado, ensure_ascii=False), encoding="utf-8")
    progresso("Pronto", 100)
    return resultado
