"""Teste de ponta a ponta com o servidor já rodando: test_conversa.py [porta]"""
import asyncio, base64, io, struct, sys, time, wave
from pathlib import Path

import aiohttp
import numpy as np
import pymupdf
from piper import PiperVoice

BASE = Path(__file__).parent.parent
PORT = sys.argv[1] if len(sys.argv) > 1 else "8765"


def fala(voice, text):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        voice.synthesize_wav(text, w)
    with wave.open(io.BytesIO(buf.getvalue())) as w:
        rate, x = w.getframerate(), np.frombuffer(w.readframes(w.getnframes()), np.int16)
    n = int(len(x) * 16000 / rate)
    y = np.interp(np.arange(n) * rate / 16000, np.arange(len(x)), x).astype(np.int16)
    return np.concatenate([np.zeros(6400, np.int16), y, np.zeros(9600, np.int16)]).tobytes()


async def main():
    voice = PiperVoice.load(str(BASE / "voz" / "pt_BR-faber-medium.onnx"))
    async with aiohttp.ClientSession() as http:
        for h in ({"Origin": "http://evil.com"}, {"Origin": f"http://127.0.0.1:{PORT}", "Host": "evil.com"}):
            async with http.get(f"http://127.0.0.1:{PORT}/ws", headers=h) as r:
                assert r.status == 403
        ws = await http.ws_connect(f"http://127.0.0.1:{PORT}/ws", origin=f"http://127.0.0.1:{PORT}", max_msg_size=0)
        await ws.send_json({"type": "open", "id": None})
        turn = 0

        async def file(name, data):
            await ws.send_json({"type": "file", "id": 1, "name": name, "data": base64.b64encode(data).decode()})
            while (m := await ws.receive_json(timeout=20))["type"] not in ("file", "file_error"):
                pass
            return m

        async def ask(label, text=None, pcm=None):
            nonlocal turn
            turn += 1
            await ws.send_json({"type": "turn", "turn": turn})
            t = time.time()
            if pcm:
                await ws.send_bytes(struct.pack("<II", turn, 0) + pcm)
                while (m := await ws.receive_json(timeout=60))["type"] != "heard":
                    pass
                text = m["text"]
                print(f"   ouvido em {time.time() - t:.2f}s: {text!r}")
                if not text:
                    return "ignored", ""
            await ws.send_json({"type": "text", "text": text})
            heard, reply, marks, audios = text, "", {}, 0
            while True:
                m = await ws.receive_json(timeout=60)
                if m.get("turn") != turn:
                    continue
                marks.setdefault(m["type"], round(time.time() - t, 2))
                if m["type"] == "delta": reply += m["text"]
                if m["type"] == "audio": audios += 1
                if m["type"] in ("done", "error"): break
            print(f"[{label}] {heard!r}\n   -> {reply!r}\n   {marks} audios={audios} {m.get('text', '') if m['type'] == 'error' else ''}", flush=True)
            return m["type"], reply

        await ask("aquecimento", "Oi")
        assert (await ask("voz", pcm=fala(voice, "Olá, meu nome é Jonas. Qual é a capital da Austrália?")))[0] == "done"
        assert "jonas" in (await ask("memória", pcm=fala(voice, "Você lembra qual é o meu nome?")))[1].lower()
        assert (await ask("silêncio", pcm=bytes(48000)))[0] == "ignored"

        doc = pymupdf.open(); page = doc.new_page()
        page.insert_text((60, 90), "NOTA FISCAL 8817\nCliente: Padaria Sol\nTotal: R$ 342,50", fontsize=26)
        pix = page.get_pixmap(dpi=90).tobytes("jpeg")
        assert (await file("nota.jpg", pix))["type"] == "file"
        assert "342" in (await ask("foto", "Qual o total e o cliente dessa nota?"))[1]
        page.insert_text((60, 300), "O prazo de entrega combinado com o cliente é de 17 dias úteis.")
        assert (await file("contrato.pdf", doc.tobytes()))["type"] == "file"
        assert "17" in (await ask("pdf", "Qual é o prazo de entrega no documento?"))[1] or print("PDF: conferir resposta")
        assert (await file("virus.exe", b"x"))["type"] == "file_error"
        await ws.close()
    print("conversa ok")


asyncio.run(main())
