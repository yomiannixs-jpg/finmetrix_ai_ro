from __future__ import annotations
import hashlib

def stable_hash_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()

def file_fingerprint(name: str, content: bytes) -> str:
    return f"{name}:{stable_hash_bytes(content)}"
