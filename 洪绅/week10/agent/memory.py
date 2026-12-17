"""本机单用户的对话与自动提取的长期记忆。"""

import sqlite3
from contextlib import closing
from pathlib import Path


class Memory:
    def __init__(self):
        folder = Path(".agent-data")
        folder.mkdir(mode=0o700, exist_ok=True)
        self.path = folder / "memory.sqlite3"
        with closing(sqlite3.connect(self.path)) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS turns (
                    id INTEGER PRIMARY KEY, chat TEXT, question TEXT, answer TEXT
                );
                CREATE INDEX IF NOT EXISTS chat_turns ON turns(chat, id);
                CREATE TABLE IF NOT EXISTS notes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, content TEXT UNIQUE
                );
            """)

    def query(self, sql, args=()):
        with closing(sqlite3.connect(self.path)) as db, db:
            return db.execute(sql, args).fetchall()

    def commit_turn(self, key, question, answer, additions):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "INSERT INTO turns(chat,question,answer) VALUES (?,?,?)",
                (key, question, answer),
            )
            db.executemany(
                "INSERT OR IGNORE INTO notes(content) SELECT ? WHERE (SELECT COUNT(*) FROM notes)<20",
                [(text,) for text in additions if text and len(text) <= 300],
            )

    def delete(self, key):
        self.query("DELETE FROM turns WHERE chat=?", (key,))

    def chats(self):
        chats = {}
        for key, question, answer in self.query(
            "SELECT chat,question,answer FROM turns ORDER BY id"
        ):
            chat = chats.pop(key, {"key": key, "title": question[:24], "turns": []})
            chat["turns"].append({"question": question, "answer": answer, "steps": []})
            chats[key] = chat
        return list(reversed(chats.values()))

    def history(self, key):
        rows = self.query(
            "SELECT question,answer FROM turns WHERE chat=? ORDER BY id DESC LIMIT 10",
            (key,),
        )
        return [
            {"role": role, "content": content}
            for q, a in reversed(rows)
            for role, content in (("user", q), ("assistant", a))
        ]

    def notes(self):
        return [
            {"id": i, "content": text}
            for i, text in self.query("SELECT id,content FROM notes ORDER BY id")
        ]

    def forget(self, note_id):
        self.query("DELETE FROM notes WHERE id=?", (note_id,))
