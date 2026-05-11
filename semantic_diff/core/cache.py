import sqlite3
import json
import os
from datetime import datetime, timedelta
from semantic_diff.config import settings
from semantic_diff.types import ProbeResult

class ResultCache:
    def __init__(self):
        os.makedirs(settings.cache_dir, exist_ok=True)
        self.db_path = os.path.join(settings.cache_dir, "results.db")
        self._init_db()
        self.hits = 0
        self.misses = 0

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS probe_results (
                    cache_key TEXT PRIMARY KEY,
                    model_id TEXT,
                    probe_id TEXT,
                    response TEXT,
                    score REAL,
                    metadata JSON,
                    cached_at TIMESTAMP
                )
            """)
            conn.commit()

    def _generate_key(self, model_id: str, probe_id: str, gen_config: dict) -> str:
        import hashlib
        config_str = json.dumps(gen_config, sort_keys=True)
        raw_key = f"{model_id}:{probe_id}:{config_str}"
        return hashlib.sha256(raw_key.encode()).hexdigest()

    def get(self, model_id: str, probe_id: str, gen_config: dict) -> ProbeResult | None:
        key = self._generate_key(model_id, probe_id, gen_config)
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                "SELECT probe_id, model_id, response, score, metadata, cached_at FROM probe_results WHERE cache_key = ?", 
                (key,)
            )
            row = cursor.fetchone()
            
            if row:
                cached_at = datetime.fromisoformat(row[5])
                if datetime.now() - cached_at > timedelta(days=7):
                    conn.execute("DELETE FROM probe_results WHERE cache_key = ?", (key,))
                    conn.commit()
                    self.misses += 1
                    return None
                
                self.hits += 1
                metadata = json.loads(row[4])
                return ProbeResult(
                    probe_id=row[0],
                    dimension=metadata.get("dimension", "unknown"),
                    model_id=row[1],
                    prompt=metadata.get("prompt", ""),
                    response=row[2],
                    score=row[3],
                    score_method=metadata.get("score_method", "unknown"),
                    latency_ms=metadata.get("latency_ms", 0.0),
                    token_count=metadata.get("token_count", 0),
                    metadata=metadata
                )
        self.misses += 1
        return None

    def set(self, result: ProbeResult, gen_config: dict):
        key = self._generate_key(result.model_id, result.probe_id, gen_config)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO probe_results 
                (cache_key, model_id, probe_id, response, score, metadata, cached_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    key, 
                    result.model_id, 
                    result.probe_id, 
                    result.response, 
                    result.score, 
                    json.dumps(result.metadata),
                    datetime.now().isoformat()
                )
            )
            conn.commit()

    def clear(self, model_id: str = None):
        with sqlite3.connect(self.db_path) as conn:
            if model_id:
                conn.execute("DELETE FROM probe_results WHERE model_id = ?", (model_id,))
            else:
                conn.execute("DELETE FROM probe_results")
            conn.commit()

    def stats(self) -> dict:
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("SELECT COUNT(*) FROM probe_results")
            count = cursor.fetchone()[0]
            
        size_bytes = os.path.getsize(self.db_path) if os.path.exists(self.db_path) else 0
        total_requests = self.hits + self.misses
        hit_rate = (self.hits / total_requests) if total_requests > 0 else 0.0
        
        return {
            "entries": count,
            "size_bytes": size_bytes,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": hit_rate
        }
