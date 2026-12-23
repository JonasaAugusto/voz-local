"""Conversa por voz local: Whisper (ouvir) + Ollama (pensar/ver) + Piper (falar)."""
import asyncio
import base64
import io
import json
import os
import re
import struct
import subprocess
import sys
import threading
import wave
from pathlib import Path

import aiohttp
import numpy as np
import pymupdf
from aiohttp import WSMsgType, web
from docx import Document
from faster_whisper import WhisperModel
from faster_whisper.audio import pad_or_trim
from faster_whisper.tokenizer import Tokenizer
from faster_whisper.vad import VadOptions, get_speech_timestamps
from piper import PiperVoice

from memoria import Memoria

BASE = Path(__file__).parent
PORT = int(os.environ.get("VOZ_PORT", "8765"))
OLLAMA = "http://127.0.0.1:11434"
MODEL = os.environ.get("VOZ_MODEL", "qwen3.5:9b")
WHISPER = os.environ.get("VOZ_WHISPER", str(BASE / "voz" / "whisper-small"))
NUM_CTX = int(os.environ.get("VOZ_CTX", "8192"))

SYSTEM = (
    "Você é um assistente de conversa por voz em português do Brasil. Suas respostas são lidas em voz alta: "
    "fale de forma natural e direta, em geral de uma a três frases, sem markdown, listas, emojis ou código, "
    "a menos que o usuário peça detalhes. A fala do usuário vem de transcrição automática e pode ter pequenos "
    "erros; interprete pelo contexto. Se não souber algo, diga que não sabe."
)

if os.environ.get("VOZ_LOG"):  # iniciado pelo .exe, sem janela
    sys.stdout = sys.stderr = open(BASE / "servidor.log", "w", encoding="utf-8", buffering=1)

mem = Memoria(Path(os.environ.get("VOZ_DB", BASE / "dados" / "conversas.db")), NUM_CTX)
print("Carregando reconhecimento de voz e voz...", flush=True)
stt = WhisperModel(WHISPER, device="cpu", compute_type="int8", cpu_threads=6)
tokenizer = Tokenizer(stt.hf_tokenizer, True, task="transcribe", language="pt")
tts = PiperVoice.load(str(BASE / "voz" / "pt_BR-faber-medium.onnx"))
stt_lock, tts_lock = threading.Lock(), threading.Lock()


# Espirro, tosse, riso e pigarro viram "Ah!", "hahaha", "Aham"... nunca contam como fala.
NOISE_WORD = re.compile(r"a+h*|(?:a*h+[aeiou]+)+h*|[aeiou]+h+|h+m+|m{2,}|r{3,}|pf+t?|ahem|aham|atchi+m|a?tch[uo]+|achoo", re.I)
LOOP = re.compile(r"(.{1,4}?)\1{7,}", re.S)  # sílaba repetida sem fim: invenção do Whisper sobre barulho
MIN_SCORE = -0.95  # medido com gravações reais: fala fica acima, espirro e tosse abaixo
SHORT = 1000       # quadros de 10 ms: analisar 10 s em vez de 30 s deixa a resposta 3x mais rápida


def voice_activity(audio):
    """(ms de voz, ms desde a última voz) segundo o detector neural."""
    spans = get_speech_timestamps(audio, VadOptions(
        threshold=0.5, min_speech_duration_ms=100, min_silence_duration_ms=200, speech_pad_ms=0))
    if not spans:
        return 0, len(audio) // 16
    return sum(s["end"] - s["start"] for s in spans) // 16, (len(audio) - spans[-1]["end"]) // 16


def words(audio) -> str:
    """Texto falado, ou vazio se o som não for fala reconhecível."""
    with stt_lock:
        if len(audio) > 16000 * 9.5:
            segments, _ = stt.transcribe(
                audio, language="pt", beam_size=1, vad_filter=True, condition_on_previous_text=False)
            text = " ".join(s.text.strip() for s in segments).strip()
        else:
            r = stt.model.generate(
                stt.encode(pad_or_trim(stt.feature_extractor(audio), SHORT)),
                [stt.get_prompt(tokenizer, [], without_timestamps=True)],
                beam_size=1, max_length=120, return_scores=True, return_no_speech_prob=True)[0]
            ids = r.sequences_ids[0]
            score = r.scores[0] * len(ids) / (len(ids) + 1) - r.no_speech_prob
            text = tokenizer.decode(ids).strip()
            if score < MIN_SCORE:
                return ""
    return "" if LOOP.search(text) or all(NOISE_WORD.fullmatch(w) for w in re.findall(r"\w+", text)) else text


def hear(pcm: bytes, want_words: bool):
    audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768
    voice, tail = voice_activity(audio)
    audio = audio * min(8, 0.5 / max(1e-4, float(np.abs(audio).max())))  # mesmo volume para voz baixa ou alta
    return voice, tail, words(audio) if want_words and voice else ""


def speak(text: str) -> bytes:
    buf = io.BytesIO()
    with tts_lock, wave.open(buf, "wb") as w:
        tts.synthesize_wav(text, w)
    return buf.getvalue()


def clean_for_speech(text: str) -> str:
    text = re.sub(r"[*_`#>|~]", "", text)
    text = re.sub(r"[\U0001F000-\U0001FFFF\u2600-\u27BF\uFE0F]", "", text)
    return text.strip()


def cut_sentence(buf: str, first: bool):
    """Devolve (trecho pronto para falar, resto). O primeiro trecho pode terminar em vírgula."""
    m = re.search(r"[.!?…:;](?=\s)|\n", buf)
    if first:
        c = re.search(r"(?<=.{25}),(?=\s)", buf, re.S)
        if c and (not m or c.end() < m.end()):
            m = c
    return (buf[: m.end()], buf[m.end():]) if m else (None, buf)


def read_file(name: str, data: bytes) -> dict:
    """Converte o anexo em texto e/ou imagens (base64)."""
    ext = Path(name).suffix.lower()
    images, note = [], ""
    if ext in (".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"):
        return {"name": name, "text": "", "images": [base64.b64encode(data).decode()], "note": ""}
    if ext == ".pdf":
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            text = "\n".join(p.get_text() for p in doc)
            if len(text.strip()) < 40 * len(doc):  # digitalizado: lê como imagem
                text = ""
                for page in list(doc)[:3]:
                    zoom = 1400 / max(page.rect.width, page.rect.height)
                    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom))
                    images.append(base64.b64encode(pix.tobytes("jpeg")).decode())
                if len(doc) > 3:
                    note = f"PDF digitalizado: só as 3 primeiras de {len(doc)} páginas serão lidas"
    elif ext == ".docx":
        doc = Document(io.BytesIO(data))
        rows = [" | ".join(c.text for c in r.cells) for t in doc.tables for r in t.rows]
        text = "\n".join([p.text for p in doc.paragraphs] + rows)
    elif ext in (".txt", ".md", ".csv", ".json", ".log", ".xml", ".html"):
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = data.decode("cp1252", "replace")
    else:
        raise ValueError("Formato não aceito. Use foto, PDF, DOCX ou texto.")
    if not text.strip() and not images:
        raise ValueError("Não encontrei texto nesse arquivo.")
    return {"name": name, "text": text, "images": images, "note": note}


class Session:
    def __init__(self, ws, http):
        self.ws, self.http = ws, http
        self.pending = []
        self.conv = None
        self.hearing = 0  # análises de fala em andamento
        self.task = self.summary = None

    async def send(self, **msg):
        if not self.ws.closed:
            await self.ws.send_json(msg)

    async def cancel(self):
        for t in (self.task, self.summary):
            if t and not t.done():
                t.cancel()
                await asyncio.gather(t, return_exceptions=True)

    async def send_list(self):
        await self.send(type="list", items=mem.listar(), current=self.conv)

    async def open(self, cid):
        await self.cancel()
        self.conv = cid if cid and mem.existe(cid) else None
        self.pending = []
        await self.send(type="history", messages=mem.abrir(self.conv) if self.conv else [])
        await self.send_list()

    async def start(self, turn, text):
        await self.cancel()
        self.task = asyncio.create_task(self.guarded(turn, text))

    async def listen(self, data):
        """Analisa um trecho do microfone sem interromper a resposta em andamento: quem decide é a tela.

        Cabeçalho: id da fala e modo (0 fala completa, 1 só detectar voz, 2 detectar voz e palavras).
        """
        uid, mode = struct.unpack_from("<II", data)
        self.hearing += mode != 1
        try:
            if mode == 2 and (await asyncio.to_thread(hear, data[8:], False))[0]:
                await self.send(type="heard", id=uid, mode=3)  # parece voz; as palavras vêm em seguida
            voice, tail, text = await asyncio.to_thread(hear, data[8:], mode != 1)
        except Exception as e:
            print("Erro ao ouvir:", repr(e), flush=True)
            voice, tail, text = 0, 0, ""
        finally:
            self.hearing -= mode != 1
        await self.send(type="heard", id=uid, mode=mode, voice=voice, tail=tail, text=text)

    async def guarded(self, turn, text):
        try:
            await self.run(turn, text)
        except aiohttp.ClientConnectionError:
            await self.send(type="error", turn=turn, text="Não consegui falar com o Ollama. Ele está aberto?")
        except Exception as e:
            print("Erro:", repr(e), flush=True)
            await self.send(type="error", turn=turn, text=str(e))

    async def summarize(self):
        """Resume em segundo plano o que está saindo da janela; é cancelado se o usuário falar."""
        conv = self.conv
        job = mem.a_resumir(conv)
        if not job:
            return
        old, text, upto = job
        prompt = (
            "Atualize o resumo de uma conversa entre um usuário e um assistente. Preserve nomes, números, datas, "
            "decisões, preferências do usuário e pendências. Escreva em português, em no máximo 200 palavras, só o resumo.\n\n"
            f"Resumo atual:\n{old or '(vazio)'}\n\nNovas mensagens:\n{text}"
        )
        body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "stream": False, "think": False,
                "keep_alive": "30m", "options": {"num_ctx": NUM_CTX, "temperature": 0.2, "num_predict": 500}}
        async with self.http.post(f"{OLLAMA}/api/chat", json=body) as r:
            summary = (await r.json()).get("message", {}).get("content", "").strip() if r.status == 200 else ""
        if summary:
            mem.salvar_resumo(conv, summary, upto)
            print(f"Conversa {conv} resumida até a mensagem {upto}", flush=True)

    async def run(self, turn, text):
        files, self.pending = self.pending, []
        if self.conv is None:
            self.conv = mem.criar(text)
        conv = self.conv
        mem.adicionar(conv, "user", text, files)
        await self.send_list()

        queue: asyncio.Queue = asyncio.Queue()

        async def talker():
            while (chunk := await queue.get()) is not None:
                while self.hearing:  # ouvir tem prioridade no processador
                    await asyncio.sleep(0.03)
                spoken = clean_for_speech(chunk)
                if re.search(r"\w", spoken):
                    wav = await asyncio.to_thread(speak, spoken)
                    await self.send(type="audio", turn=turn, data=base64.b64encode(wav).decode())

        voice = asyncio.create_task(talker())
        reply, buf, first = "", "", True
        try:
            body = {
                "model": MODEL, "messages": mem.contexto(conv, SYSTEM), "stream": True, "think": False,
                "keep_alive": "30m", "options": {"num_ctx": NUM_CTX, "temperature": 0.7},
            }
            async with self.http.post(f"{OLLAMA}/api/chat", json=body) as r:
                if r.status != 200:
                    raise RuntimeError(f"Ollama: {(await r.text())[:300]}")
                async for line in r.content:
                    part = json.loads(line)
                    if part.get("error"):
                        raise RuntimeError(part["error"])
                    if part.get("done"):
                        print(f"Turno: {part.get('prompt_eval_count')} tokens de contexto, "
                              f"{part.get('eval_count')} de resposta", flush=True)
                    delta = part["message"]["content"]
                    if not delta:
                        continue
                    reply += delta
                    buf += delta
                    await self.send(type="delta", turn=turn, text=delta)
                    while True:
                        chunk, buf = cut_sentence(buf, first)
                        if chunk is None:
                            break
                        first = False
                        queue.put_nowait(chunk)
            queue.put_nowait(buf)
            queue.put_nowait(None)
            await voice
            await self.send(type="done", turn=turn)
            self.summary = asyncio.create_task(self.summarize())
        finally:
            voice.cancel()
            if reply:
                mem.adicionar(conv, "ai", reply)


async def websocket(request):
    # Impede que outros sites abertos no navegador usem este servidor.
    if request.headers.get("Origin") not in (f"http://127.0.0.1:{PORT}", f"http://localhost:{PORT}"):
        raise web.HTTPForbidden()
    ws = web.WebSocketResponse(max_msg_size=64 * 1024 * 1024, heartbeat=30)
    await ws.prepare(request)
    s = Session(ws, request.app["http"])
    turn, listening = 0, set()
    request.app["clients"].add(ws)
    try:
        async for msg in ws:
            if msg.type == WSMsgType.BINARY:
                t = asyncio.create_task(s.listen(msg.data))
                listening.add(t)
                t.add_done_callback(listening.discard)
            elif msg.type == WSMsgType.TEXT:
                m = json.loads(msg.data)
                if m["type"] == "turn":
                    turn = m["turn"]
                    await s.cancel()
                elif m["type"] == "text":
                    await s.start(turn, m["text"])
                elif m["type"] == "open":  # id, "last" (mais recente) ou null (nova)
                    cid = m["id"]
                    if cid == "last":
                        cid = next((c["id"] for c in mem.listar()), None)
                    await s.open(cid)
                elif m["type"] == "delete":
                    if m["id"] == s.conv:
                        await s.open(None)
                    mem.apagar(m["id"])
                    await s.send_list()
                elif m["type"] == "detach":
                    s.pending = [f for f in s.pending if f["id"] != m["id"]]
                elif m["type"] == "file":
                    try:
                        f = await asyncio.to_thread(read_file, m["name"], base64.b64decode(m["data"]))
                        s.pending.append({**f, "id": m["id"]})
                        await s.send(type="file", id=m["id"], note=f["note"])
                    except Exception as e:
                        await s.send(type="file_error", id=m["id"], text=str(e))
    finally:
        request.app["clients"].discard(ws)
        await s.cancel()
    return ws


async def lifespan(app):
    app["http"] = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, sock_connect=5))

    async def warm():
        await asyncio.to_thread(words, np.zeros(16000, np.float32))  # a primeira análise é a mais lenta
        try:
            body = {"model": MODEL, "keep_alive": "30m", "options": {"num_ctx": NUM_CTX}}
            async with app["http"].post(f"{OLLAMA}/api/generate", json=body) as r:
                await r.read()
            print("Modelo pronto.", flush=True)
        except Exception as e:
            print("Ollama indisponível:", e, flush=True)

    async def auto_exit():
        """Desliga 60 s depois que a última página é fechada (ou 5 min sem nenhuma abrir)."""
        idle, limit = 0, 300
        while idle < limit:
            await asyncio.sleep(5)
            if app["clients"]:
                idle, limit = 0, 60
            else:
                idle += 5
        try:  # libera a memória da placa de vídeo
            async with app["http"].post(f"{OLLAMA}/api/generate", json={"model": MODEL, "keep_alive": 0}) as r:
                await r.read()
        finally:
            os._exit(0)

    async def auto_update():
        """Aplica mudanças nos arquivos: recarrega a página ou reinicia o servidor."""
        code = [BASE / "server.py", BASE / "memoria.py"]
        stamp = lambda: ((BASE / "index.html").stat().st_mtime, [f.stat().st_mtime for f in code])
        seen = stamp()
        while True:
            await asyncio.sleep(1)
            try:
                now = stamp()
                if now == seen:
                    continue
                if now[1] != seen[1]:
                    for f in code:
                        compile(f.read_text(encoding="utf-8"), f.name, "exec")
                    print("Código atualizado, reiniciando...", flush=True)
                    subprocess.Popen([sys.executable, str(BASE / "server.py")], cwd=BASE,
                                     creationflags=subprocess.CREATE_NO_WINDOW)
                    os._exit(0)
                seen = now
                for ws in list(app["clients"]):
                    await ws.send_json({"type": "reload"})
            except (OSError, SyntaxError) as e:
                seen = now
                print("Atualização ignorada:", e, flush=True)

    tasks = [asyncio.create_task(f()) for f in (warm, auto_exit, auto_update)]
    yield
    for t in tasks:
        t.cancel()
    await app["http"].close()


async def index(_):
    return web.FileResponse(BASE / "index.html", headers={"Cache-Control": "no-store"})


async def image(request):
    data = mem.imagem(int(request.match_info["id"]))
    if data is None:
        raise web.HTTPNotFound()
    return web.Response(body=data, content_type="image/jpeg")


@web.middleware
async def local_only(request, handler):
    # Só aceita acesso pelo endereço local e nega leitura das fotos a partir de outros sites.
    if request.host not in (f"127.0.0.1:{PORT}", f"localhost:{PORT}") or (
            request.path.startswith("/img/") and request.headers.get("Sec-Fetch-Site", "same-origin") != "same-origin"):
        raise web.HTTPForbidden()
    return await handler(request)


app = web.Application(middlewares=[local_only])
app["clients"] = set()
app.cleanup_ctx.append(lifespan)
app.add_routes([web.get("/", index), web.get("/ws", websocket), web.get(r"/img/{id:\d+}", image)])

if __name__ == "__main__":
    web.run_app(app, host="127.0.0.1", port=PORT)
