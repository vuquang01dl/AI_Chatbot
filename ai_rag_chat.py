# ai_rag_chat.py
# Chatbot "nghĩ và trả lời giống người" bản nền: RAG cục bộ + trí nhớ hội thoại
# - LLM & Embedding qua Ollama
# - Vector store: Chroma (lưu tại .ragdb/)
# - Lệnh: /ingest, /clear, /debug, /exit

import os, sys, json, glob, textwrap
from dataclasses import dataclass, field
from typing import List, Dict, Any
import requests
import chromadb
from chromadb.config import Settings

# ======= Cấu hình =======
OLLAMA_BASE = os.environ.get("OLLAMA_BASE", "http://127.0.0.1:11434")
GEN_MODEL   = os.environ.get("OLLAMA_MODEL", "llama3.1")
EMB_MODEL   = os.environ.get("OLLAMA_EMBED_MODEL", "nomic-embed-text")
DATA_DIR    = os.environ.get("DATA_DIR", "data")
DB_DIR      = os.environ.get("DB_DIR", ".ragdb")
COLLECTION  = "docs"
TOP_K       = 5
CHUNK_SIZE  = 800          # ký tự
CHUNK_OVERLAP = 120        # ký tự
MAX_TURNS_MEMORY = 12

SYSTEM_PROMPT = (
    "Bạn là trợ lý AI hữu ích, lịch sự, có tư duy từng bước và biết thừa nhận khi không chắc chắn. "
    "Trả lời bằng tiếng Việt trừ khi người dùng yêu cầu ngôn ngữ khác. "
    "Khi có 'Ngữ cảnh' từ tài liệu, hãy dùng nó. Nếu thiếu thông tin, nói rõ là chưa đủ dữ liệu."
)

# ======= Tiện ích =======
def ensure_ollama_up() -> bool:
    """Kiểm tra Ollama đang chạy bằng /api/tags (trả 200 nếu OK)."""
    try:
        r = requests.get(f"{OLLAMA_BASE}/api/tags", timeout=5)
        return r.status_code == 200
    except Exception:
        return False

def call_embeddings(texts: List[str]) -> List[List[float]]:
    import requests
    url_embed = f"{OLLAMA_BASE}/api/embed"
    try:
        # Ưu tiên endpoint mới: /api/embed (nhận batch)
        payload = {"model": EMB_MODEL, "input": texts if len(texts) > 1 else texts[0]}
        r = requests.post(url_embed, json=payload, timeout=120)
        if r.status_code == 404:
            raise FileNotFoundError("api/embed not found, fall back")
        r.raise_for_status()
        data = r.json()
        embs = data.get("embeddings") or data.get("embedding")
        # Chuẩn hoá về List[List[float]]
        if isinstance(embs, list) and embs and isinstance(embs[0], float):
            embs = [embs]
        if not embs:
            print("[warn] /api/embed trả về rỗng.")
            return []
        return embs
    except Exception:
        # Fallback: endpoint cũ /api/embeddings, dùng 'prompt' (không phải 'input')
        out = []
        url_old = f"{OLLAMA_BASE}/api/embeddings"
        for t in texts:
            rr = requests.post(url_old, json={"model": EMB_MODEL, "prompt": t}, timeout=120)
            if rr.status_code == 404:
                raise RuntimeError(
                    f"Embedding model hoặc endpoint không khả dụng. Thử: ollama pull {EMB_MODEL}"
                )
            rr.raise_for_status()
            vec = rr.json().get("embedding") or []
            if not vec:
                print("[warn] /api/embeddings trả về rỗng.")
                return []
            out.append(vec)
        return out


def call_chat(messages: List[Dict[str, str]], temperature: float = 0.6) -> str:
    """Gọi chat qua Ollama, tắt stream để nhận đúng 1 JSON (tránh lỗi 'Extra data')."""
    url = f"{OLLAMA_BASE}/api/chat"
    payload = {
        "model": GEN_MODEL,
        "messages": messages,
        "options": {"temperature": temperature},
        "stream": False,  # QUAN TRỌNG
    }
    r = requests.post(url, json=payload, timeout=600)
    r.raise_for_status()
    data = r.json()
    if "message" in data and isinstance(data["message"], dict):
        return data["message"].get("content", "")
    return data.get("content", "")

def read_text_files(folder: str) -> List[Dict[str, Any]]:
    files = glob.glob(os.path.join(folder, "**", "*.txt"), recursive=True)
    docs = []
    for fp in files:
        try:
            with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                docs.append({"path": fp, "text": f.read()})
        except Exception as e:
            print(f"[warn] Không đọc được {fp}: {e}")
    return docs

def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    text = text.replace("\r\n", "\n")
    chunks = []
    start = 0
    while start < len(text):
        end = min(len(text), start + size)
        chunk = text[start:end]
        chunks.append(chunk.strip())
        start = end - overlap
        if start < 0:
            start = 0
        if end == len(text):
            break
    return [c for c in chunks if c]

@dataclass
class Memory:
    turns: List[Dict[str, str]] = field(default_factory=list)
    path: str = "memory.jsonl"

    def add(self, role: str, content: str):
        self.turns.append({"role": role, "content": content})
        if len(self.turns) > MAX_TURNS_MEMORY:
            self.turns = self.turns[-MAX_TURNS_MEMORY:]
        try:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"role": role, "content": content}, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def as_messages(self) -> List[Dict[str, str]]:
        return [{"role": t["role"], "content": t["content"]} for t in self.turns]

class RAGIndex:
    def __init__(self, db_dir: str, collection: str):
        self.client = chromadb.PersistentClient(path=db_dir, settings=Settings(anonymized_telemetry=False))
        try:
            self.col = self.client.get_collection(collection)
        except Exception:
            self.col = self.client.create_collection(collection)

    def reset(self):
        name = self.col.name
        self.client.delete_collection(name)
        self.col = self.client.create_collection(name)

    def ingest_folder(self, folder: str):
        docs = read_text_files(folder)
        if not docs:
            print(f"[info] Không tìm thấy .txt trong {folder}. Bạn có thể thả file vào rồi chạy /ingest.")
            return
        ids, texts, metas = [], [], []
        for d in docs:
            for i, ch in enumerate(chunk_text(d["text"])):
                ids.append(f'{d["path"]}::{i}')
                texts.append(ch)
                metas.append({"source": d["path"]})
        print(f"[info] Tạo embedding cho {len(texts)} mảnh… (model: {EMB_MODEL})")
        embeds = call_embeddings(texts)
        if not embeds or len(embeds) != len(texts):
            print("[warn] Không tạo được embeddings (hoặc số lượng không khớp). Dừng ingest.")
            return
        self.col.add(documents=texts, embeddings=embeds, metadatas=metas, ids=ids)
        print(f"[done] Đã nạp {len(texts)} mảnh từ {len(docs)} file.")

    def query(self, query_text: str, k: int = TOP_K) -> List[Dict[str, Any]]:
        # Nếu chưa có tài liệu -> bỏ qua RAG
        try:
            if self.col.count() == 0:
                return []
        except Exception:
            return []
        # Lấy embedding cho câu hỏi
        q_emb_list = call_embeddings([query_text])
        if not q_emb_list or not q_emb_list[0]:
            return []
        q_emb = q_emb_list[0]
        # Truy vấn Chroma
        res = self.col.query(query_embeddings=[q_emb], n_results=k)
        docs = res.get("documents", [[]])[0] if res else []
        metas = res.get("metadatas", [[]])[0] if res else []
        scores = res.get("distances", [[]])[0] if res else []
        out = []
        for i, doc in enumerate(docs):
            meta = metas[i] if i < len(metas) else {}
            score = scores[i] if i < len(scores) else None
            out.append({"text": doc, "meta": meta, "score": score})
        return out

def build_context(snippets: List[Dict[str, Any]]) -> str:
    parts = []
    for s in snippets:
        src = s.get("meta", {}).get("source", "n/a")
        snippet = textwrap.shorten(s.get("text","").replace("\n", " "), width=700, placeholder=" …")
        parts.append(f"- [{src}] {snippet}")
    return "\n".join(parts)

def make_messages(user_utterance: str, memory: Memory, context: str) -> List[Dict[str, str]]:
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    msgs += memory.as_messages()
    if context:
        msgs.append({"role": "system", "content": f"Ngữ cảnh (trích tài liệu):\n{context}"})
    msgs.append({"role": "user", "content": user_utterance})
    return msgs

def main():
    print("=== AI RAG Chat (Ollama) ===")
    print(f"Model sinh: {GEN_MODEL} | Embedding: {EMB_MODEL}")
    if not ensure_ollama_up():
        print(f"[error] Không kết nối được Ollama tại {OLLAMA_BASE}. Hãy chạy:  ollama serve")
        sys.exit(1)

    os.makedirs(DB_DIR, exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)
    idx = RAGIndex(DB_DIR, COLLECTION)
    mem = Memory()

    print("Mẹo:")
    print(" - Thả các file .txt vào thư mục data/ rồi gõ /ingest để nạp.")
    print(" - Lệnh: /ingest | /clear (xoá bộ nhớ hội thoại) | /debug (in ngữ cảnh) | /exit\n")

    last_context = ""

    while True:
        try:
            user = input("👤 Bạn: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nTạm biệt!")
            break

        if not user:
            continue
        low = user.lower()
        if low in ("/exit", "quit", "q"):
            print("Tạm biệt!")
            break
        if low.startswith("/ingest"):
            idx.ingest_folder(DATA_DIR)
            continue
        if low.startswith("/clear"):
            mem = Memory()
            print("[done] Đã xoá trí nhớ hội thoại.")
            continue
        if low.startswith("/debug"):
            print("— Ngữ cảnh mới nhất —")
            print(last_context or "(rỗng)")
            continue

        # RAG retrieve
        snippets = idx.query(user, k=TOP_K)
        context = build_context(snippets) if snippets else ""
        last_context = context

        # Chat
        messages = make_messages(user, mem, context)
        try:
            answer = call_chat(messages)
        except Exception as e:
            print(f"[error] Gọi model thất bại: {e}")
            continue

        print(f"🤖 Bot: {answer}\n")
        mem.add("user", user)
        mem.add("assistant", answer)

if __name__ == "__main__":
    main()
