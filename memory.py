# memory.py
from __future__ import annotations
import os, json, hashlib, datetime as dt
from typing import Any, Dict, Optional, List, Tuple

class BaseMemory:
    def save_run(self, session: str, payload: Dict[str, Any]) -> None:
        raise NotImplementedError

    def latest_run(self, session: str) -> Optional[Dict[str, Any]]:
        raise NotImplementedError

    def runs(self, session: str, limit: int = 10) -> List[Dict[str, Any]]:
        raise NotImplementedError

def file_fingerprint(path: str) -> Dict[str, Any]:
    h = hashlib.sha1()
    try:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                h.update(chunk)
        return {"sha1": h.hexdigest(), "size": os.path.getsize(path)}
    except Exception:
        return {"sha1": None, "size": None}

def now_iso() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")

from sqlalchemy import (
    create_engine, Column, Integer, String, Text, DateTime, select, desc
)
from sqlalchemy.orm import declarative_base, Session

Base = declarative_base()

class RunRow(Base):
    __tablename__ = "runs"
    id = Column(Integer, primary_key=True, autoincrement=True)
    session = Column(String(128), index=True)
    created_at = Column(DateTime)
    payload = Column(Text)  

class SqliteMemory(BaseMemory):
    def __init__(self, db_path: str = "agent_memory.db"):
        uri = f"sqlite:///{db_path}"
        self.engine = create_engine(uri, echo=False, future=True)
        Base.metadata.create_all(self.engine)

    def save_run(self, session: str, payload: Dict[str, Any]) -> None:
        with Session(self.engine) as s:
            row = RunRow(session=session, created_at=dt.datetime.now(), payload=json.dumps(payload))
            s.add(row); s.commit()

    def latest_run(self, session: str) -> Optional[Dict[str, Any]]:
        with Session(self.engine) as s:
            row = s.execute(
                select(RunRow).where(RunRow.session==session).order_by(desc(RunRow.created_at)).limit(1)
            ).scalar_one_or_none()
            return json.loads(row.payload) if row else None

    def runs(self, session: str, limit: int = 10) -> List[Dict[str, Any]]:
        with Session(self.engine) as s:
            rows = s.execute(
                select(RunRow).where(RunRow.session==session).order_by(desc(RunRow.created_at)).limit(limit)
            ).scalars().all()
            return [json.loads(r.payload) for r in rows]

class RedisMemory(BaseMemory):
    def __init__(self, url: str = "redis://localhost:6379/0"):
        import redis  
        self.r = redis.Redis.from_url(url)

    def _key(self, session: str) -> str:
        return f"voice_agent:{session}:runs"

    def save_run(self, session: str, payload: Dict[str, Any]) -> None:
        self.r.lpush(self._key(session), json.dumps(payload))

    def latest_run(self, session: str) -> Optional[Dict[str, Any]]:
        v = self.r.lindex(self._key(session), 0)
        return json.loads(v) if v else None

    def runs(self, session: str, limit: int = 10) -> List[Dict[str, Any]]:
        arr = self.r.lrange(self._key(session), 0, limit-1)
        return [json.loads(v) for v in arr]
