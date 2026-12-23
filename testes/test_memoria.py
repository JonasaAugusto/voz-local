"""Rodar: .venv\\Scripts\\python.exe testes\\test_memoria.py"""
import base64, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from memoria import Memoria

with tempfile.TemporaryDirectory() as d:
    m = Memoria(Path(d) / "x" / "t.db", 8192)
    c = m.criar("teste"); outra = m.criar("outra")
    m.adicionar(outra, "user", "O nome do cachorro é Rex da outra conversa")
    m.adicionar(c, "user", "Meu cachorro se chama Paçoca e nasceu em 2019")
    m.adicionar(c, "ai", "Que nome ótimo!")
    assert m.a_resumir(c) is None
    assert len(m.contexto(c, "S")) == 3
    for i in range(60):
        m.adicionar(c, "user", f"Pergunta {i} " + "blá " * 80)
        m.adicionar(c, "ai", f"Resposta {i} " + "tá " * 80)
    m.adicionar(c, "user", "Qual é o nome do meu cachorro?")
    ctx = m.contexto(c, "S")
    total = sum(len(x["content"]) for x in ctx)
    assert total < m.window + 6000, total
    assert "Paçoca" in ctx[-1]["content"], "a busca deve recuperar a mensagem antiga"
    assert "Rex" not in str(ctx), "não pode misturar conversas"
    n = 0
    while job := m.a_resumir(c):
        m.salvar_resumo(c, f"RESUMO {n}", job[2]); n += 1
        assert n < 20
    assert n and f"RESUMO {n-1}" in m.contexto(c, "S")[0]["content"]
    assert len(m.abrir(c)) == 123, "o histórico completo fica no banco"
    # documento longo: a parte final só chega por busca
    doc = "Introdução geral. " * 600 + "O valor da multa rescisória é de 4.750 reais. " + "Fim. " * 300
    m.adicionar(c, "user", "leia", [{"name": "contrato.pdf", "text": doc, "images": []}])
    m.adicionar(c, "user", "qual a multa rescisória?")
    assert "4.750" in m.contexto(c, "S")[-1]["content"]
    for t in ("1", "2"):
        m.adicionar(c, "user", "foto", [{"name": "f.jpg", "text": "", "images": [base64.b64encode(t.encode()).decode()]}])
    assert [x["images"] for x in m.contexto(c, "S") if "images" in x] == [[base64.b64encode(b"2").decode()]]
    m.adicionar(c, "user", 'aspas " OR * ( NEAR'); m.contexto(c, "S")
    m.apagar(c)
    assert [x["id"] for x in m.listar()] == [outra]
    assert not m.q("SELECT 1 FROM anexos") and len(m.q("SELECT 1 FROM busca")) == 1
    m.db.close()
print("memoria ok")
