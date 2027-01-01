"""CLI 会话之间共享的本地长期记忆。"""

import sqlite3
from contextlib import closing
from pathlib import Path


class Memory:
    """管理当前项目目录下跨 CLI 会话共享的 SQLite 长期记忆。"""

    def __init__(self):
        """在当前目录下创建数据目录和记忆表，保留数据库中已有的记录。"""
        folder = Path(".agent-data")
        folder.mkdir(mode=0o700, exist_ok=True)
        self.path = folder / "memory.sqlite3"
        with closing(sqlite3.connect(self.path)) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS notes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, content TEXT UNIQUE
                );
            """)

    def query(self, sql, args=()):
        """用独立连接执行参数化 SQL，返回所有结果行，正常退出时提交更改。"""
        with closing(sqlite3.connect(self.path)) as db, db:
            return db.execute(sql, args).fetchall()

    def save_notes(self, additions: list[str]):
        """在同一事务中写入候选记忆，跳过空值、重复项和超出长度或容量限制的条目。"""
        if not additions:
            return
        with closing(sqlite3.connect(self.path)) as db, db:
            db.executemany(
                "INSERT OR IGNORE INTO notes(content) SELECT ? WHERE (SELECT COUNT(*) FROM notes)<20",
                [(text,) for text in additions if text and len(text) <= 300],
            )

    def notes(self):
        """按编号升序返回记忆，每条包含供删除使用的 id 和原文 content。"""
        return [
            {"id": i, "content": text}
            for i, text in self.query("SELECT id,content FROM notes ORDER BY id")
        ]

    def forget(self, note_id):
        """按编号删除一条长期记忆。编号不存在时保持原数据不变。"""
        self.query("DELETE FROM notes WHERE id=?", (note_id,))
