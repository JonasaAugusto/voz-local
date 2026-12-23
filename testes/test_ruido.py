"""Barulhos não podem virar fala e falas curtas precisam ser ouvidas.
Uso: test_ruido.py pasta_com_wavs [parte total]   (nomes livres; usei espirro e tosse do ESC-50)"""
import io, os, sys, tempfile, wave
from pathlib import Path
import numpy as np
os.environ["VOZ_DB"] = str(Path(tempfile.mkdtemp()) / "t.db")
sys.path.insert(0, str(Path(__file__).parent.parent))
import server
part, total = (int(x) for x in sys.argv[2:4]) if len(sys.argv) > 3 else (0, 1)

def load(src):
    with wave.open(src) as w: r, x = w.getframerate(), np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32)
    k = max(1, r // 16000); x = np.convolve(x, np.ones(k) / k, "same")
    return np.interp(np.arange(0, len(x) / r, 1 / 16000), np.arange(len(x)) / r, x).astype(np.int16)

files = sorted(Path(sys.argv[1]).glob("*.wav"))[part::total]; bad = []
for f in files:
    a = load(str(f))
    for cut in (a[:32000], a):
        voice, _, text = server.hear(cut.tobytes(), True)
        if text: bad.append((f.name, len(cut) // 16000, voice, text))
print(f"ruído: {len(files)} arquivos, {len(bad)} confundidos com fala", bad)
if part == 0:
    miss = []
    for s in ["Não.", "Sim.", "Espera aí.", "Chega.", "Continua.", "Ok.", "Tá bom.", "Quanto custa?", "Para.", "Pode parar.", "Me explica melhor essa parte.", "Oi, tudo bem?"]:
        for gain, hiss in ((1, 0), (.4, 60), (.15, 60)):
            b = io.BytesIO()
            with wave.open(b, "wb") as w: server.tts.synthesize_wav(s, w)
            b.seek(0); x = np.concatenate([np.zeros(6400), load(b) * gain, np.zeros(9600)])
            text = server.hear((x + np.random.default_rng(0).normal(0, hiss, len(x))).astype(np.int16).tobytes(), True)[2]
            if not text: miss.append((s, gain))
    print("falas curtas perdidas (de 36):", miss)
