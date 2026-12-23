"""Liga o Ollama e o servidor, se preciso, e abre a janela da conversa. Usado pelo atalho da área de trabalho."""
import ctypes
import os
import subprocess
import time
import urllib.request
import winreg
from pathlib import Path

BASE = Path(__file__).parent
URL = "http://127.0.0.1:8765/"
TITLE = "Conversar com IA"
user32 = ctypes.windll.user32
user32.FindWindowW.restype = ctypes.c_void_p
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def up(url):
    try:
        opener.open(url, timeout=1.5).close()
        return True
    except OSError:
        return False


def show_window():
    h = user32.FindWindowW("Chrome_WidgetWin_1", TITLE)
    if h:
        h = ctypes.c_void_p(h)
        if user32.IsIconic(h):
            user32.ShowWindow(h, 9)
        user32.SetForegroundWindow(h)
        return
    for name in ("msedge.exe", "chrome.exe"):
        try:
            exe = winreg.QueryValue(winreg.HKEY_LOCAL_MACHINE, rf"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\{name}")
            subprocess.Popen([exe, f"--app={URL}", "--window-size=1040,740"])
            return
        except OSError:
            continue
    os.startfile(URL)


def main():
    if not up(URL):
        hidden = subprocess.CREATE_NO_WINDOW
        if not up("http://127.0.0.1:11434/"):
            subprocess.Popen([Path(os.environ["LOCALAPPDATA"]) / "Programs/Ollama/ollama.exe", "serve"], creationflags=hidden)
        env = {**os.environ, "VOZ_LOG": "1", "PYTHONUTF8": "1", "PYTHONWARNINGS": "ignore"}
        server = subprocess.Popen([BASE / ".venv/Scripts/python.exe", "server.py"], cwd=BASE, env=env, creationflags=hidden)
        start = time.time()
        while not up(URL):
            if server.poll() is not None or time.time() - start > 120:
                raise RuntimeError(f"A conversa não iniciou. Veja os detalhes em {BASE / 'servidor.log'}")
            time.sleep(0.3)
    show_window()


mutex = ctypes.WinDLL("kernel32", use_last_error=True)
handle = mutex.CreateMutexW(None, False, "voz-local-abrir")
if ctypes.get_last_error() != 183:  # 183: já está abrindo
    try:
        main()
    except Exception as e:
        user32.MessageBoxW(None, str(e), TITLE, 0x10)
