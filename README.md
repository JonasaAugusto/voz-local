# Conversar com IA (voz local)

Chamada de voz com uma IA que roda no próprio computador, em português: Whisper ouve, um modelo do Ollama responde e o Piper fala.

- **Interrupção por fala:** a IA só para quando há palavras reconhecidas; espirro, tosse e batidas não a interrompem.
- **Tela de chamada compacta**, com anexos, texto, silenciar e encerrar.
- **Anexos:** foto, PDF, DOCX e texto.
- **Histórico local** em SQLite, com resumo e busca de trechos antigos.

## Como rodar (Windows, Python 3.12)

1. Instale o [Ollama](https://ollama.com) e baixe o modelo: `ollama pull qwen3.5:9b` (ou defina `VOZ_MODEL`).
2. `python -m venv .venv` e `.venv\Scripts\pip install -r requirements.txt`
3. Coloque os modelos, que não estão no repositório, em `voz/`:
   - `voz/whisper-small/`: Whisper small no formato CTranslate2 (`Systran/faster-whisper-small`)
   - `voz/pt_BR-faber-medium.onnx` e `.onnx.json`: voz do Piper (`rhasspy/piper-voices`)
4. Abra com `.venv\Scripts\pythonw abrir.pyw`, ou rode `server.py` e acesse http://127.0.0.1:8765.

O servidor só aceita acesso do próprio computador. As conversas ficam em `dados/`, fora do git.

## Testes

`testes/test_memoria.py` roda sozinho. `test_conversa.py` e `test_tela.py` precisam do servidor aberto; `test_ruido.py` recebe uma pasta com gravações de ruído.
