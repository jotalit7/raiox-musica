"""Raio-X da Música - transforma cada elemento separado em notas MIDI alinhadas à grade.

Tudo é medido em BATIDAS (1 compasso = 4 batidas) usando o mapa de compassos da música,
então o MIDI cai certinho na grade do FL mesmo se o BPM da gravação oscilar.
"""
import json
from pathlib import Path

import numpy as np
import librosa
import mido

PPQ = 480
GM_BATERIA = {"kick": 36, "snare": 38, "hh": 42, "toms": 45, "ride": 51, "crash": 49, "drums": 36}
NOTAS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
NOTAS_PT = ["Dó", "Dó#", "Ré", "Ré#", "Mi", "Fá", "Fá#", "Sol", "Sol#", "Lá", "Lá#", "Si"]


def _inicios(compassos):
    return np.array([a for a, _ in compassos])


def batida(t, compassos, inicios=None):
    """Segundos -> posição em batidas na grade da música."""
    inicios = _inicios(compassos) if inicios is None else inicios
    i = int(np.clip(np.searchsorted(inicios, t, "right") - 1, 0, len(compassos) - 1))
    a, b = compassos[i]
    return 4.0 * (i + min(1.0, max(0.0, (t - a) / (b - a))))


def _quant(x, passo=0.25):
    return round(x / passo) * passo


def _dentro(beat, ativos):
    i = int(beat // 4)
    return 0 <= i < len(ativos) and bool(ativos[i])


# ------------------------------------------------------------------ bateria
def notas_bateria(y, sr, compassos, ativos, peca):
    """Cada batida da peça na música inteira, quantizada em 1/16."""
    onsets = librosa.onset.onset_detect(y=y, sr=sr, units="time", backtrack=False)
    rms = librosa.feature.rms(y=y, hop_length=256)[0]
    tr = librosa.times_like(rms, sr=sr, hop_length=256)
    pico = float(rms.max()) or 1.0
    ini = _inicios(compassos)
    nota = GM_BATERIA.get(peca, 36)
    vistas, notas = set(), []
    for t in onsets:
        forca = float(np.interp(t, tr, rms)) / pico
        if forca < 0.12:
            continue
        b = _quant(batida(t, compassos, ini))
        if b in vistas or not _dentro(b, ativos):
            continue
        vistas.add(b)
        notas.append([b, 0.25, nota, int(np.clip(50 + 77 * forca, 40, 127))])
    return notas


def notas_padrao(padrao, peca):
    nota = GM_BATERIA.get(peca, 36)
    return [[i * 0.25, 0.25, nota, 100] for i, v in enumerate(padrao or []) if v]


# ------------------------------------------------------------------ melodia (uma nota por vez)
def notas_monofonicas(y, sr, compassos, ativos, fmin, fmax):
    """Baixo e voz: detecta a altura (pyin) e corta em notas."""
    hop = 512
    f0, sonoro, _ = librosa.pyin(y, fmin=fmin, fmax=fmax, sr=sr, frame_length=2048, hop_length=hop)
    tempos = librosa.times_like(f0, sr=sr, hop_length=hop)
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=hop)[0][: len(f0)]
    porta = rms > 0.08 * (rms.max() or 1)
    # só ataques fortes cortam nota repetida (evita picar nota longa em várias)
    env_on = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    onsets = set(int(i) for i in librosa.onset.onset_detect(onset_envelope=env_on, sr=sr, hop_length=hop,
                                                            units="frames", delta=0.25 * float(env_on.max() or 1)))
    ini = _inicios(compassos)
    notas, atual = [], None  # atual = [t_ini, altura]
    dt = hop / sr

    def fechar(t_fim):
        if atual and t_fim - atual[0] >= 0.09:
            b0 = _quant(batida(atual[0], compassos, ini))
            b1 = _quant(batida(t_fim, compassos, ini))
            if _dentro(b0, ativos):
                notas.append([b0, max(0.25, b1 - b0), int(atual[1]), 90])

    for k, (t, f, s, g) in enumerate(zip(tempos, f0, sonoro, porta)):
        altura = int(round(librosa.hz_to_midi(f))) if (s and g and np.isfinite(f)) else None
        if atual and (altura != atual[1] or k in onsets):
            fechar(t)
            atual = None
        if altura is not None and atual is None:
            atual = [t, altura]
    if atual:
        fechar(tempos[-1] + dt)
    # junta notas sobrepostas pela quantização
    notas.sort()
    limpas = []
    for n in notas:
        if limpas and n[0] < limpas[-1][0] + limpas[-1][1]:
            limpas[-1][1] = max(0.25, n[0] - limpas[-1][0])
            if limpas[-1][0] == n[0]:
                limpas.pop()
        limpas.append(n)
    return limpas


# ------------------------------------------------------------------ acordes (piano, guitarra, synths)
def acordes_por_meio_compasso(y, sr, compassos):
    croma = librosa.feature.chroma_cqt(y=y, sr=sr)
    tempos = librosa.times_like(croma, sr=sr)
    saida = []
    for a, b in compassos:
        m = (a + b) / 2
        for x, z in ((a, m), (m, b)):
            sel = (tempos >= x) & (tempos < z)
            saida.append(_acorde(croma[:, sel].mean(axis=1)) if sel.any() else None)
    return saida  # 2 por compasso: (raiz, menor?) ou None


def _acorde(c):
    if c.sum() < 1e-6:
        return None
    c = c / (np.linalg.norm(c) + 1e-9)
    melhor, res = -1, None
    for r in range(12):
        for terca, menor in ((4, False), (3, True)):
            t = np.zeros(12)
            t[[r, (r + terca) % 12, (r + 7) % 12]] = [1.0, 0.8, 0.8]
            s = float(c @ (t / np.linalg.norm(t)))
            if s > melhor:
                melhor, res = s, (r, menor)
    return res if melhor > 0.55 else None


def nome_acorde(ac):
    if not ac:
        return "—"
    return NOTAS_PT[ac[0]] + ("m" if ac[1] else "")


def notas_acordes(lista_acordes, ativos):
    """Acordes em bloco (fundamental, terça, quinta) na região do Dó central."""
    notas, i = [], 0
    while i < len(lista_acordes):
        ac = lista_acordes[i]
        j = i + 1
        while j < len(lista_acordes) and lista_acordes[j] == ac:
            j += 1
        b0, dur = i * 2.0, (j - i) * 2.0
        if ac and _dentro(b0, ativos):
            r, menor = ac
            raiz = 48 + r if r >= 5 else 60 + r  # mantém entre Fá3 e Mi4
            for intervalo in (0, 3 if menor else 4, 7):
                notas.append([b0, dur, raiz + intervalo, 85])
        i = j
    return notas


# ------------------------------------------------------------------ arquivo .mid
def salvar_midi(notas, bpm, destino, nome="Raio-X", bateria=False, ini_batida=0.0, fim_batida=None):
    arq = mido.MidiFile(ticks_per_beat=PPQ)
    trilha = mido.MidiTrack()
    arq.tracks.append(trilha)
    trilha.append(mido.MetaMessage("track_name", name=nome[:60]))
    trilha.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(max(30, min(300, bpm)))))
    trilha.append(mido.MetaMessage("time_signature", numerator=4, denominator=4))
    canal = 9 if bateria else 0
    eventos = []
    for b, d, nota, vel in notas:
        if b < ini_batida or (fim_batida is not None and b >= fim_batida):
            continue
        fim = b + d if fim_batida is None else min(b + d, fim_batida)
        t0, t1 = int(round((b - ini_batida) * PPQ)), int(round((fim - ini_batida) * PPQ))
        eventos.append((t0, 1, nota, vel))
        eventos.append((max(t1, t0 + 1), 0, nota, 0))
    eventos.sort(key=lambda e: (e[0], e[1]))
    agora = 0
    for t, liga, nota, vel in eventos:
        trilha.append(mido.Message("note_on" if liga else "note_off", note=int(nota),
                                   velocity=int(vel), channel=canal, time=t - agora))
        agora = t
    destino = Path(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)
    arq.save(str(destino))
    return destino, len(eventos) // 2


def guardar_notas(pasta, chave, notas):
    (Path(pasta) / "midi").mkdir(exist_ok=True)
    (Path(pasta) / "midi" / f"{chave}.json").write_text(json.dumps(notas), encoding="utf-8")


def ler_notas(pasta, chave):
    p = Path(pasta) / "midi" / f"{chave}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []
