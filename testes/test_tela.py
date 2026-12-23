"""Tela num Edge invisível: pergunta falada, espirro durante a resposta e interrupção falada.
Uso: test_tela.py porta pasta_de_saida espirro.wav"""
import asyncio, base64, io, subprocess, sys, tempfile, time, wave
from pathlib import Path
import aiohttp
import numpy as np
from piper import PiperVoice
PORT, OUT, NOISE = sys.argv[1], Path(sys.argv[2]), sys.argv[3]; BASE = Path(__file__).parent.parent
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
ASK, NOISE_AT, CUT_AT = 4, 15, 21  # segundos no áudio simulado
def pcm(src):
    with wave.open(src) as w: r, x = w.getframerate(), np.frombuffer(w.readframes(w.getnframes()), np.int16)
    return np.interp(np.arange(0, len(x) / r, 1 / 22050), np.arange(len(x)) / r, x).astype(np.int16)
async def main():
    v = PiperVoice.load(str(BASE / "voz" / "pt_BR-faber-medium.onnx")); wav = OUT / "fala.wav"
    def say(text):
        b = io.BytesIO()
        with wave.open(b, "wb") as w: v.synthesize_wav(text, w)
        b.seek(0); return pcm(b)
    track = np.zeros(22050 * 90, np.int16)
    for at, x in ((ASK, say("Qual é a cor do céu?")), (NOISE_AT, pcm(NOISE)[:22050 * 3]), (CUT_AT, say("Espera aí, qual é a capital da França?"))):
        track[at * 22050:at * 22050 + len(x)] = x
    with wave.open(str(wav), "wb") as w: w.setnchannels(1); w.setsampwidth(2); w.setframerate(22050); w.writeframes(track.tobytes())
    prof = tempfile.mkdtemp(dir=OUT)
    e = subprocess.Popen([EDGE, "--headless=new", "--remote-debugging-port=9333", f"--user-data-dir={prof}", "--no-first-run", "--mute-audio",
        "--window-size=1040,740", "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream", f"--use-file-for-fake-audio-capture={wav}", f"http://127.0.0.1:{PORT}/"])
    try:
        async with aiohttp.ClientSession() as h:
            for _ in range(40):
                try:
                    async with h.get("http://127.0.0.1:9333/json") as r: t = [x for x in await r.json() if x["type"] == "page" and PORT in x["url"]]
                    if t: break
                except aiohttp.ClientError: pass
                await asyncio.sleep(.25)
            ws = await h.ws_connect(t[0]["webSocketDebuggerUrl"], max_msg_size=0); n = 0; errs = []
            async def cmd(m, **k):
                nonlocal n; n += 1; i = n; await ws.send_json({"id": i, "method": m, "params": k})
                while True:
                    r = await ws.receive_json(timeout=20)
                    if r.get("method") == "Runtime.exceptionThrown": errs.append(r["params"]["exceptionDetails"])
                    if r.get("id") == i: return r["result"]
            async def js(x): return (await cmd("Runtime.evaluate", expression=x, userGesture=True, awaitPromise=True))["result"].get("value")
            async def shot(name): (OUT / name).write_bytes(base64.b64decode((await cmd("Page.captureScreenshot"))["data"]))
            await cmd("Runtime.enable"); await asyncio.sleep(1); await shot("1.png")
            await js("document.getElementById('hide').click()"); await shot("2.png"); assert not await js("document.body.classList.contains('side')")
            await js("document.getElementById('menu').click()"); await js("document.getElementById('new').click()"); await asyncio.sleep(.5)
            await js("window.cap={}; const hd=heard; heard=m=>{(cap.h??=[]).push([+(performance.now()/1000-cap.t).toFixed(1),m.mode,m.voice,m.text]);hd(m)}; const nt=newTurn; newTurn=()=>{(cap.cut??=[]).push([+(performance.now()/1000-cap.t).toFixed(1),active()]);nt()}; 1")
            await js("cap.t=performance.now()/1000; document.getElementById('mic').click()"); seen = []; t0 = time.time(); shots = 0; typed = False
            while time.time() - t0 < 34:
                s = await js("document.body.dataset.s")
                if not seen or seen[-1][0] != s: seen.append((s, round(time.time() - t0, 1)))
                if not typed and time.time() - t0 > 11:  # resposta longa, para haver o que interromper
                    typed = True; await js("document.getElementById('text').value='Explique em pelo menos quinze frases completas como funciona um motor a combustão.'; document.getElementById('form').requestSubmit()")
                if shots == 0 and time.time() - t0 > 2.5: await shot("3.png"); shots = 1
                if shots == 1 and time.time() - t0 > 14.5: await cmd("Emulation.setDeviceMetricsOverride", width=404, height=600, deviceScaleFactor=1, mobile=False); await shot("4.png"); shots = 2
                await asyncio.sleep(.05)
            print("estados", seen); print("analises", await js("JSON.stringify(cap.h)")); cuts = await js("cap.cut"); cuts = __import__("json").loads(await js("JSON.stringify(cap.cut)")); print("cortes", cuts)
            print("janela", await js("[outerWidth,outerHeight].join()")); await js("document.getElementById('end').click()"); await asyncio.sleep(.5); await shot("5.png")
            print(await js("document.getElementById('log').innerText")); print("erros js:", errs)
            real = [t for t, on in cuts if on and t > NOISE_AT - 1]
            assert not errs and "speaking" in [s for s, _ in seen]
            assert not [t for t in real if NOISE_AT - .5 < t < CUT_AT - .5], "o barulho interrompeu a IA"
            assert [t for t in real if CUT_AT - .5 < t < CUT_AT + 4], "a fala deveria interromper"
            print("tela ok")
    finally:
        subprocess.run(["taskkill", "/PID", str(e.pid), "/T", "/F"], capture_output=True)
asyncio.run(main())
