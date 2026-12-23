"""Histórico em SQLite e montagem do contexto.

Quando a conversa não cabe mais no contexto do modelo, ele recebe:
  1. um resumo do que já saiu da janela;
  2. os trechos antigos (mensagens e documentos) mais parecidos com a pergunta atual;
  3. as mensagens recentes completas.
Nada é apagado do banco: só muda o que é enviado ao modelo.
"""
import base64
import re
import sqlite3
import threading
from pathlib import Path

CHARS_PER_TOKEN = 3      # estimativa conservadora para português
IMAGE_CHARS = 4200       # custo aproximado de uma imagem, na mesma unidade
DOC_INLINE = 6000        # documentos maiores entram parcialmente; o resto vem por busca
CHUNK = 1000
STOP = set("para como mais isso esse essa este esta aquele aquela qual quais quando onde porque você voce "
           "sobre entre muito também tambem então entao pode fazer tem tinha foi ser estar está sua seu meu minha "
           "não nao sim uma com que dos das por ele ela eles elas aqui agora falei disse falou lembra".split())

SCHEMA = """
CREATE TABLE IF NOT EXISTS conversas(
  id INTEGER PRIMARY KEY, titulo TEXT NOT NULL DEFAULT '', resumo TEXT NOT NULL DEFAULT '',
  resumido_ate INTEGER NOT NULL DEFAULT 0, atualizada TEXT NOT NULL DEFAULT (datetime('now','localtime')));
CREATE TABLE IF NOT EXISTS mensagens(
  id INTEGER PRIMARY KEY, conversa INTEGER NOT NULL REFERENCES conversas(id) ON DELETE CASCADE,
  papel TEXT NOT NULL, texto TEXT NOT NULL, criada TEXT NOT NULL DEFAULT (datetime('now','localtime')));
CREATE INDEX IF NOT EXISTS i_mensagens ON mensagens(conversa, id);
CREATE TABLE IF NOT EXISTS anexos(
  id INTEGER PRIMARY KEY, mensagem INTEGER NOT NULL REFERENCES mensagens(id) ON DELETE CASCADE,
  nome TEXT NOT NULL, texto TEXT NOT NULL DEFAULT '', imagem BLOB);
CREATE INDEX IF NOT EXISTS i_anexos ON anexos(mensagem);
CREATE VIRTUAL TABLE IF NOT EXISTS busca USING fts5(
  texto, conversa UNINDEXED, mensagem UNINDEXED, origem UNINDEXED, tokenize="unicode61 remove_diacritics 2");
"""


class Memoria:
    def __init__(self, path: Path, num_ctx: int):
        path.parent.mkdir(exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.executescript(SCHEMA)
        self.lock = threading.RLock()
        # Reserva 1/5 do contexto para a resposta e 1/5 para sistema, resumo e trechos.
        self.window = int(num_ctx * 0.6 * CHARS_PER_TOKEN)
        self.keep = self.window // 2

    def q(self, sql, *args):
        with self.lock:
            return self.db.execute(sql, args).fetchall()

    def run(self, sql, *args):
        with self.lock, self.db:
            return self.db.execute(sql, args).lastrowid

    # ---- conversas ----
    def listar(self):
        return [dict(r) for r in self.q("SELECT id, titulo, atualizada FROM conversas ORDER BY atualizada DESC, id DESC")]

    def abrir(self, cid):
        files = {}
        for a in self.q("SELECT a.id, a.mensagem, a.nome, a.imagem IS NOT NULL AS img FROM anexos a "
                        "JOIN mensagens m ON m.id=a.mensagem WHERE m.conversa=? ORDER BY a.id", cid):
            files.setdefault(a["mensagem"], []).append({"id": a["id"], "nome": a["nome"], "img": bool(a["img"])})
        return [{"papel": m["papel"], "texto": m["texto"], "anexos": files.get(m["id"], [])}
                for m in self.q("SELECT * FROM mensagens WHERE conversa=? ORDER BY id", cid)]

    def existe(self, cid):
        return bool(self.q("SELECT 1 FROM conversas WHERE id=?", cid))

    def criar(self, titulo):
        titulo = " ".join(titulo.split())
        return self.run("INSERT INTO conversas(titulo) VALUES(?)", titulo[:60] + ("…" if len(titulo) > 60 else ""))

    def apagar(self, cid):
        with self.lock, self.db:
            self.db.execute("DELETE FROM busca WHERE conversa=?", (cid,))
            self.db.execute("DELETE FROM conversas WHERE id=?", (cid,))

    def imagem(self, aid):
        r = self.q("SELECT imagem FROM anexos WHERE id=?", aid)
        return r[0]["imagem"] if r else None

    def adicionar(self, cid, papel, texto, anexos=()):
        with self.lock, self.db:
            mid = self.db.execute("INSERT INTO mensagens(conversa,papel,texto) VALUES(?,?,?)", (cid, papel, texto)).lastrowid
            rows = [(texto[i:i + CHUNK], cid, mid, "") for i in range(0, len(texto), CHUNK)]
            for a in anexos:
                for img in a["images"] or [None]:
                    self.db.execute("INSERT INTO anexos(mensagem,nome,texto,imagem) VALUES(?,?,?,?)",
                                    (mid, a["name"], a["text"], base64.b64decode(img) if img else None))
                t = a["text"]
                rows += [(t[i:i + CHUNK + 150], cid, mid, a["name"]) for i in range(0, len(t), CHUNK)]
            self.db.executemany("INSERT INTO busca(texto,conversa,mensagem,origem) VALUES(?,?,?,?)", rows)
            self.db.execute("UPDATE conversas SET atualizada=datetime('now','localtime') WHERE id=?", (cid,))
        return mid

    # ---- contexto ----
    def _recentes(self, cid):
        """Mensagens ainda não resumidas, já no formato do modelo."""
        upto = self.q("SELECT resumido_ate FROM conversas WHERE id=?", cid)[0][0]
        docs, imgs = {}, {}
        for a in self.q("SELECT a.* FROM anexos a JOIN mensagens m ON m.id=a.mensagem "
                        "WHERE m.conversa=? AND m.id>? ORDER BY a.id", cid, upto):
            if a["imagem"] is not None:
                imgs.setdefault(a["mensagem"], []).append(a["imagem"])
            elif a["texto"]:
                t = a["texto"]
                if len(t) > DOC_INLINE:
                    t = t[:DOC_INLINE // 2] + "\n[... documento longo; os trechos relevantes chegam por busca ...]"
                docs.setdefault(a["mensagem"], []).append(f"[Documento {a['nome']}]\n{t}\n[Fim do documento]\n\n")
        out = [{"id": m["id"], "role": "user" if m["papel"] == "user" else "assistant",
                "content": "".join(docs.get(m["id"], [])) + m["texto"], "images": imgs.get(m["id"], [])}
               for m in self.q("SELECT * FROM mensagens WHERE conversa=? AND id>? ORDER BY id", cid, upto)]
        # Só as imagens mais recentes vão ao modelo; das antigas fica o que foi dito sobre elas.
        last = max((i for i, m in enumerate(out) if m["images"]), default=-1)
        for i, m in enumerate(out):
            if i != last:
                m["images"] = []
            m["size"] = len(m["content"]) + IMAGE_CHARS * len(m["images"])
        return out

    def buscar(self, cid, pergunta, antes_de, limite=4):
        """Trechos antigos parecidos com a pergunta: mensagens fora da janela e partes de documentos longos."""
        words = [w for w in re.findall(r"\w+", pergunta.lower()) if len(w) > 2 and w not in STOP]
        if not words:
            return []
        match = " OR ".join(f'"{w[:max(4, len(w) - 2)]}"*' for w in dict.fromkeys(words[:24]))
        return self.q(
            "SELECT b.texto, b.origem, m.papel, m.criada FROM busca b JOIN mensagens m ON m.id=b.mensagem "
            "WHERE busca MATCH ? AND b.conversa=? AND (b.mensagem<? OR (b.origem<>'' AND EXISTS("
            "SELECT 1 FROM anexos a WHERE a.mensagem=b.mensagem AND a.nome=b.origem AND length(a.texto)>?))) "
            "ORDER BY bm25(busca) LIMIT ?", match, cid, antes_de, DOC_INLINE, limite)

    def contexto(self, cid, system):
        msgs, size, start = self._recentes(cid), 0, 0
        for i in range(len(msgs) - 1, -1, -1):
            size += msgs[i]["size"]
            if size > self.window and i < len(msgs) - 1:
                start = i + 1
                break
        msgs = msgs[start:]
        resumo = self.q("SELECT resumo FROM conversas WHERE id=?", cid)[0][0]
        if resumo:
            system += "\n\nResumo do início desta conversa, que você já teve com o usuário:\n" + resumo
        out = [{"role": m["role"], "content": m["content"],
                **({"images": [base64.b64encode(i).decode() for i in m["images"]]} if m["images"] else {})} for m in msgs]
        if msgs:
            # Vai na última mensagem para não invalidar o cache do restante do contexto.
            found = self.buscar(cid, self.q("SELECT texto FROM mensagens WHERE id=?", msgs[-1]["id"])[0][0], msgs[0]["id"])
            if found:
                quem = {"user": "usuário disse", "ai": "você disse"}
                notes = "\n".join(f"- ({'documento ' + r['origem'] if r['origem'] else quem[r['papel']]}) {r['texto']}" for r in found)
                out[-1]["content"] = f"[Trechos anteriores desta conversa que podem ajudar]\n{notes}\n[Fim dos trechos]\n\n" + out[-1]["content"]
        return [{"role": "system", "content": system}, *out]

    def a_resumir(self, cid):
        """Se a janela está cheia, devolve (resumo atual, texto a resumir, id da última mensagem incluída)."""
        msgs = self._recentes(cid)
        total = sum(m["size"] for m in msgs)
        if total <= self.window * 0.85:
            return None
        part, size, upto = [], 0, None
        for m in msgs[:-2]:
            if total <= self.keep or size > self.window:
                break
            text = m["content"][:3000]
            part.append(("Usuário: " if m["role"] == "user" else "Assistente: ") + text)
            size += len(text)
            total -= m["size"]
            upto = m["id"]
        if upto is None:
            return None
        return self.q("SELECT resumo FROM conversas WHERE id=?", cid)[0][0], "\n".join(part), upto

    def salvar_resumo(self, cid, resumo, upto):
        self.run("UPDATE conversas SET resumo=?, resumido_ate=? WHERE id=?", resumo, upto, cid)
