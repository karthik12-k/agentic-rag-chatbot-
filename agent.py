import os
import re
import json
import math
import time
import base64
import hashlib
import logging
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
from typing import List, Dict, Any, Tuple, Optional, Generator
from collections import Counter

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.embeddings import Embeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_community.utilities import DuckDuckGoSearchAPIWrapper

from config import settings

logger = logging.getLogger(__name__)

TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")
STOP_WORDS = {
    "the", "is", "in", "at", "of", "on", "and", "a", "an", "to", "for", "with",
    "by", "from", "as", "are", "was", "were", "be", "this", "that", "it", "or",
    "what", "which", "who", "whom", "how", "why", "when", "where", "can", "could",
    "would", "should", "do", "does", "did", "me", "my", "you", "your", "about",
}


def tokenize(text: str) -> List[str]:
    return [t.lower() for t in TOKEN_RE.findall(text or "") if len(t) > 1 and t.lower() not in STOP_WORDS]


class LocalHashingEmbeddings(Embeddings):
    """
    Lightweight, zero-download deterministic vector embeddings using signed feature hashing.
    Enables local ChromaDB storage even when using Groq/Ollama/custom LLM endpoints without an embedding API.
    """

    def __init__(self, dim: int = 384):
        self.dim = dim

    def _embed(self, text: str) -> List[float]:
        vec = [0.0] * self.dim
        tokens = tokenize(text)
        if not tokens:
            return vec
        counts = Counter(tokens)
        for token, count in counts.items():
            # Unigram + bigrams would help, keep unigram with stable hash
            h = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(h[:4], "little") % self.dim
            sign = 1.0 if (h[4] & 1) == 0 else -1.0
            vec[idx] += sign * (1.0 + math.log(count))
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed(text)


def compute_bm25_scores(query: str, texts: List[str], k1: float = 1.5, b: float = 0.75) -> List[float]:
    """Compute normalized BM25 keyword scores for exact term/code matching."""
    q_tokens = tokenize(query)
    if not q_tokens or not texts:
        return [0.0] * len(texts)

    doc_tokens_list = [tokenize(t) for t in texts]
    doc_lens = [len(dt) for dt in doc_tokens_list]
    avgdl = (sum(doc_lens) / len(doc_lens)) if doc_lens else 1.0
    n_docs = len(texts)

    df: Dict[str, int] = {}
    for dt in doc_tokens_list:
        for tok in set(dt):
            df[tok] = df.get(tok, 0) + 1

    scores: List[float] = []
    for dt, dl in zip(doc_tokens_list, doc_lens):
        tf = Counter(dt)
        score = 0.0
        for q in q_tokens:
            f = tf.get(q, 0)
            if f == 0:
                continue
            idf = math.log((n_docs - df.get(q, 0) + 0.5) / (df.get(q, 0) + 0.5) + 1.0)
            denom = f + k1 * (1.0 - b + b * (dl / (avgdl or 1.0)))
            score += idf * (f * (k1 + 1.0)) / (denom or 1.0)
        scores.append(score)

    max_s = max(scores) if scores else 0.0
    if max_s > 0:
        return [s / max_s for s in scores]
    return scores


def sanitize_filename(filename: str) -> str:
    """Prevent path traversal and keep safe basename."""
    base = os.path.basename(filename or "").strip()
    if not base or base in {".", ".."} or base.startswith("_index_meta"):
        raise ValueError("Invalid filename.")
    return base


class VectorStoreManager:
    """Manages document ingestion, metadata manifest, hybrid retrieval, and deletion."""

    _local_embedder = LocalHashingEmbeddings(dim=384)
    _vs_cache: Dict[str, Chroma] = {}

    @staticmethod
    def _collection_name_for_embeddings(embedding_mode: str) -> str:
        # Keep separate Chroma collections so vector dimensions never clash
        if embedding_mode == "local":
            return f"{settings.CHROMA_COLLECTION_NAME}_local384"
        if embedding_mode == "gemini":
            return f"{settings.CHROMA_COLLECTION_NAME}_gemini"
        return settings.CHROMA_COLLECTION_NAME

    @classmethod
    def get_embeddings_and_mode(cls, provider_cfg: Optional[Dict[str, Any]] = None) -> Tuple[Embeddings, str]:
        cfg = provider_cfg or {"provider": "openai", "api_key": settings.OPENAI_API_KEY, "supports_embeddings": True, "embedding_model": settings.EMBEDDING_MODEL, "base_url": None}
        prov = cfg.get("provider", "openai")
        if cfg.get("supports_embeddings") and cfg.get("api_key"):
            kwargs: Dict[str, Any] = {
                "api_key": cfg["api_key"],
                "model": cfg.get("embedding_model") or settings.EMBEDDING_MODEL,
            }
            if cfg.get("base_url"):
                kwargs["base_url"] = cfg["base_url"]
            mode = "gemini" if prov == "gemini" else "openai"
            return OpenAIEmbeddings(**kwargs), mode
        return cls._local_embedder, "local"

    @classmethod
    def get_vectorstore(cls, api_key: str | None = None, provider_cfg: Optional[Dict[str, Any]] = None, embedding_mode: Optional[str] = None) -> Tuple[Chroma, str]:
        if provider_cfg is None:
            provider_cfg = {
                "provider": "openai",
                "api_key": api_key or settings.OPENAI_API_KEY,
                "supports_embeddings": bool(api_key or settings.OPENAI_API_KEY),
                "embedding_model": settings.EMBEDDING_MODEL,
                "base_url": None,
            }
        embeddings, auto_mode = cls.get_embeddings_and_mode(provider_cfg)
        mode = embedding_mode or auto_mode
        if mode == "local":
            embeddings = cls._local_embedder
            if "local" in cls._vs_cache:
                return cls._vs_cache["local"], "local"
        vs = Chroma(
            collection_name=cls._collection_name_for_embeddings(mode),
            embedding_function=embeddings,
            persist_directory=str(settings.DB_DIR),
        )
        if mode == "local":
            cls._vs_cache["local"] = vs
        return vs, mode

    # -------- Metadata Manifest --------
    @classmethod
    def _load_meta(cls) -> Dict[str, Any]:
        if not settings.META_FILE.exists():
            return {}
        try:
            with open(settings.META_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}

    @classmethod
    def _save_meta(cls, meta: Dict[str, Any]) -> None:
        settings.DATA_DIR.mkdir(parents=True, exist_ok=True)
        with open(settings.META_FILE, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    @classmethod
    def _ocr_pdf_with_vision(cls, file_path: str, provider_cfg: Optional[Dict[str, Any]] = None, max_pages: int = 8) -> Tuple[List[Any], int]:
        """Extract embedded images from scanned PDFs and run Vision OCR using the configured AI provider."""
        from pypdf import PdfReader
        from langchain_core.documents import Document
        from langchain_core.messages import HumanMessage

        reader = PdfReader(file_path)
        total_pages = len(reader.pages)
        if not provider_cfg or not provider_cfg.get("api_key"):
            return [], total_pages

        # Build vision-capable ChatOpenAI client
        llm_kwargs: Dict[str, Any] = {
            "api_key": provider_cfg["api_key"],
            "model": provider_cfg.get("model") or settings.LLM_MODEL,
            "temperature": 0,
        }
        if provider_cfg.get("base_url"):
            llm_kwargs["base_url"] = provider_cfg["base_url"]
        llm = ChatOpenAI(**llm_kwargs)

        docs: List[Any] = []
        for i, page in enumerate(reader.pages[:max_pages]):
            images = getattr(page, "images", None) or []
            if not images:
                continue
            page_texts: List[str] = []
            for img in images[:2]:  # Limit to 2 images per page for speed
                try:
                    raw_bytes = img.data
                    if not raw_bytes or len(raw_bytes) < 500:
                        continue
                    ext = os.path.splitext(getattr(img, "name", "page.png"))[1].lower()
                    mime = "image/jpeg" if ext in (".jpg", ".jpeg") else "image/png"
                    b64 = base64.b64encode(raw_bytes).decode("ascii")
                    msg = HumanMessage(content=[
                        {"type": "text", "text": "Transcribe ALL readable text from this scanned college document/notes page faithfully. Output plain text only."},
                        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                    ])
                    res = llm.invoke([msg])
                    txt = (res.content or "").strip()
                    if txt:
                        page_texts.append(txt)
                except Exception as e:
                    logger.warning(f"Vision OCR failed on page {i+1}: {e}")
            if page_texts:
                docs.append(Document(page_content="\n\n".join(page_texts), metadata={"source": file_path, "page": i}))
        return docs, total_pages

    @classmethod
    def _load_and_split(
        cls,
        file_path: str,
        category: str = "General",
        enable_ocr: bool = False,
        provider_cfg: Optional[Dict[str, Any]] = None,
    ) -> Tuple[List[Any], int, bool]:
        ext = os.path.splitext(file_path)[1].lower()
        used_ocr = False
        if ext == ".pdf":
            loader = PyPDFLoader(file_path)
            docs = loader.load()
            pages = len(docs)
            docs = [d for d in docs if (d.page_content or "").strip()]
            # Fallback 1: layout extraction mode
            if not docs and pages > 0:
                try:
                    from pypdf import PdfReader
                    from langchain_core.documents import Document
                    reader = PdfReader(file_path)
                    extracted = []
                    for i, page in enumerate(reader.pages):
                        txt = (page.extract_text(extraction_mode="layout") or "").strip()
                        if txt:
                            extracted.append(Document(page_content=txt, metadata={"source": file_path, "page": i}))
                    docs = extracted
                except Exception as e:
                    logger.debug(f"Layout extraction fallback failed: {e}")
            # Fallback 2: Vision OCR for scanned PDFs when enabled
            if not docs and pages > 0 and enable_ocr:
                ocr_docs, _ = cls._ocr_pdf_with_vision(file_path, provider_cfg=provider_cfg)
                if ocr_docs:
                    docs = ocr_docs
                    used_ocr = True
        elif ext in [".txt", ".md"]:
            try:
                loader = TextLoader(file_path, encoding="utf-8")
                docs = loader.load()
            except UnicodeDecodeError:
                loader = TextLoader(file_path, encoding="latin-1")
                docs = loader.load()
            pages = 1
            docs = [d for d in docs if (d.page_content or "").strip()]
        else:
            raise ValueError(f"Unsupported file type: {ext}")

        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        splits = [s for s in text_splitter.split_documents(docs) if (s.page_content or "").strip()]

        filename = os.path.basename(file_path)
        if not splits:
            if ext == ".pdf":
                hint = (
                    "Vision OCR also could not extract text (check your API key/model supports vision)."
                    if enable_ocr
                    else "Enable 'Auto-OCR (Scanned PDFs)' under Knowledge Ingestion and re-upload, or convert it with OCR first."
                )
                raise ValueError(
                    f"No selectable text found in '{filename}' ({pages} page{'s' if pages != 1 else ''}). It appears to be a scanned/image-only PDF. {hint}"
                )
            raise ValueError(f"'{filename}' contains no readable text to index.")

        for idx, split in enumerate(splits):
            page_num = split.metadata.get("page")
            display_page = (page_num + 1) if isinstance(page_num, int) else 1
            split.metadata["source"] = filename
            split.metadata["page_num"] = display_page
            split.metadata["chunk_index"] = idx + 1
            split.metadata["category"] = category or "General"

        return splits, pages, used_ocr

    @classmethod
    def ingest_file(
        cls,
        file_path: str,
        api_key: str | None = None,
        provider_cfg: Optional[Dict[str, Any]] = None,
        category: str = "General",
        enable_ocr: bool = False,
    ) -> Dict[str, Any]:
        """Load, chunk, and embed a file into ChromaDB (with local fallback + optional Vision OCR)."""
        splits, pages, used_ocr = cls._load_and_split(
            file_path, category=category, enable_ocr=enable_ocr, provider_cfg=provider_cfg
        )
        filename = os.path.basename(file_path)

        # Always store in local384 collection as well for instant keyword/chunk preview & provider switching
        used_mode = "local"
        if provider_cfg and provider_cfg.get("supports_embeddings") and provider_cfg.get("api_key"):
            try:
                vs, used_mode = cls.get_vectorstore(provider_cfg=provider_cfg)
                cls._replace_source_chunks(vs, filename)
                vs.add_documents(splits)
            except Exception as e:
                logger.warning(f"Cloud embedding failed ({e}); falling back to local embeddings.")
                used_mode = "local"

        local_vs, _ = cls.get_vectorstore(provider_cfg={"provider": "local", "supports_embeddings": False}, embedding_mode="local")
        cls._replace_source_chunks(local_vs, filename)
        local_vs.add_documents(splits)

        file_size = os.path.getsize(file_path) if os.path.exists(file_path) else 0
        meta = cls._load_meta()
        meta[filename] = {
            "filename": filename,
            "category": category or "General",
            "chunks": len(splits),
            "pages": pages,
            "size_bytes": file_size,
            "embedding_mode": used_mode,
            "used_ocr": used_ocr,
            "uploaded_at": datetime.now(timezone.utc).isoformat(),
        }
        cls._save_meta(meta)

        ocr_note = " via Vision OCR" if used_ocr else ""
        return {
            "filename": filename,
            "category": category or "General",
            "chunks": len(splits),
            "pages": pages,
            "embedding_mode": used_mode,
            "used_ocr": used_ocr,
            "message": f"Ingested {len(splits)} chunks ({pages} page{'s' if pages != 1 else ''}){ocr_note} from {filename} under '{category or 'General'}'.",
        }

    @classmethod
    def ingest_url(
        cls,
        url: str,
        category: str = "Notes",
        provider_cfg: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Ingest a YouTube lecture transcript (with timestamps) or any web article URL."""
        import httpx
        import html as html_mod
        import xml.etree.ElementTree as ET
        from html.parser import HTMLParser
        from langchain_core.documents import Document

        raw_url = (url or "").strip()
        if not raw_url.startswith(("http://", "https://")):
            raise ValueError("Please enter a valid http:// or https:// URL.")

        is_youtube = any(d in raw_url.lower() for d in ("youtube.com/watch", "youtu.be/", "youtube.com/shorts/"))
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36",
            "Accept-Language": "en-US,en;q=0.9",
        }

        splits: List[Any] = []
        title = "Web Resource"
        safe_name = ""
        pages = 1

        if is_youtube:
            vid_match = re.search(r"(?:v=|youtu\.be/|shorts/)([a-zA-Z0-9_-]{11})", raw_url)
            if not vid_match:
                raise ValueError("Could not detect a valid 11-character YouTube video ID from the URL.")
            vid_id = vid_match.group(1)

            resp = httpx.get(f"https://www.youtube.com/watch?v={vid_id}", headers=headers, timeout=15.0, follow_redirects=True)
            if resp.status_code != 200:
                raise ValueError(f"Could not fetch YouTube page (HTTP {resp.status_code}).")
            page_html = resp.text

            t_match = re.search(r"<title>(.*?)</title>", page_html, re.IGNORECASE | re.DOTALL)
            if t_match:
                title = html_mod.unescape(re.sub(r"\s*-\s*YouTube\s*$", "", t_match.group(1)).strip())

            # Extract captionTracks from ytInitialPlayerResponse
            cap_match = re.search(r'"captionTracks"\s*:\s*(\[.*?\])\s*,\s*"', page_html, re.DOTALL)
            if not cap_match:
                raise ValueError("No public captions/transcript found for this YouTube video. Try a lecture video with CC/subtitles enabled.")
            tracks = json.loads(cap_match.group(1))
            en_tracks = [t for t in tracks if str(t.get("languageCode", "")).startswith("en")]
            chosen = (en_tracks or tracks)[0]
            base_cap_url = chosen.get("baseUrl", "")
            if not base_cap_url:
                raise ValueError("Caption track URL missing for this video.")

            cap_resp = httpx.get(base_cap_url, headers=headers, timeout=15.0)
            if cap_resp.status_code != 200 or not cap_resp.text.strip():
                raise ValueError("Failed to download YouTube caption track.")

            # Parse timestamped XML captions into ~90-second chunks
            root = ET.fromstring(cap_resp.text)
            segments: List[Tuple[int, str]] = []
            for el in root.findall(".//text"):
                start_sec = int(float(el.attrib.get("start", "0")))
                txt = html_mod.unescape((el.text or "").replace("\n", " ")).strip()
                if txt:
                    segments.append((start_sec, txt))
            if not segments:
                raise ValueError("Transcript was empty.")

            bucket_texts: List[str] = []
            bucket_start = segments[0][0]
            for sec, txt in segments:
                if sec - bucket_start >= 90 and bucket_texts:
                    mm, ss = divmod(bucket_start, 60)
                    ts = f"{mm:02d}:{ss:02d}"
                    splits.append(Document(
                        page_content=f"[{ts}] " + " ".join(bucket_texts),
                        metadata={"source": "", "page": f"{ts}", "url": raw_url},
                    ))
                    bucket_start = sec
                    bucket_texts = []
                bucket_texts.append(txt)
            if bucket_texts:
                mm, ss = divmod(bucket_start, 60)
                ts = f"{mm:02d}:{ss:02d}"
                splits.append(Document(
                    page_content=f"[{ts}] " + " ".join(bucket_texts),
                    metadata={"source": "", "page": f"{ts}", "url": raw_url},
                ))
            pages = len(splits)
            slug = re.sub(r"[^a-zA-Z0-9]+", "_", title).strip("_")[:40] or vid_id
            safe_name = f"YT_{slug}.md"
            full_text = f"# {title}\nSource: {raw_url}\n\n" + "\n\n".join([s.page_content for s in splits])
        else:
            resp = httpx.get(raw_url, headers=headers, timeout=15.0, follow_redirects=True)
            if resp.status_code != 200:
                raise ValueError(f"Could not fetch URL (HTTP {resp.status_code}).")

            class _TextExtractor(HTMLParser):
                def __init__(self):
                    super().__init__()
                    self.skip = 0
                    self.in_title = False
                    self.title_parts = []
                    self.parts = []

                def handle_starttag(self, tag, attrs):
                    if tag in ("script", "style", "noscript", "svg", "nav", "footer", "header"):
                        self.skip += 1
                    if tag == "title":
                        self.in_title = True

                def handle_endtag(self, tag):
                    if tag in ("script", "style", "noscript", "svg", "nav", "footer", "header") and self.skip > 0:
                        self.skip -= 1
                    if tag == "title":
                        self.in_title = False
                    if tag in ("p", "div", "li", "h1", "h2", "h3", "h4", "br", "tr"):
                        self.parts.append("\n")

                def handle_data(self, data):
                    if self.in_title:
                        self.title_parts.append(data)
                    if self.skip == 0:
                        cleaned = data.strip()
                        if cleaned:
                            self.parts.append(cleaned + " ")

            parser = _TextExtractor()
            parser.feed(resp.text)
            title = " ".join(parser.title_parts).strip() or raw_url
            raw_text = re.sub(r"\n{3,}", "\n\n", "".join(parser.parts)).strip()
            if len(raw_text) < 50:
                raise ValueError("Could not extract enough readable text from that webpage (it may require JavaScript).")

            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
            splits = text_splitter.split_documents([Document(page_content=raw_text, metadata={"url": raw_url, "page": 1})])
            slug = re.sub(r"[^a-zA-Z0-9]+", "_", title).strip("_")[:40] or "article"
            safe_name = f"WEB_{slug}.md"
            full_text = f"# {title}\nSource: {raw_url}\n\n{raw_text}"

        # Save markdown copy inside data/ so preview, delete, Study Mode, Graph, etc. all work identically!
        file_path = os.path.join(settings.DATA_DIR, safe_name)
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(full_text)

        for idx, s in enumerate(splits):
            s.metadata["source"] = safe_name
            s.metadata["page_num"] = s.metadata.get("page", idx + 1)
            s.metadata["chunk_index"] = idx + 1
            s.metadata["category"] = category or "Notes"
            s.metadata["url"] = raw_url

        used_mode = "local"
        if provider_cfg and provider_cfg.get("supports_embeddings") and provider_cfg.get("api_key"):
            try:
                vs, used_mode = cls.get_vectorstore(provider_cfg=provider_cfg)
                cls._replace_source_chunks(vs, safe_name)
                vs.add_documents(splits)
            except Exception:
                used_mode = "local"

        local_vs, _ = cls.get_vectorstore(provider_cfg={"provider": "local", "supports_embeddings": False}, embedding_mode="local")
        cls._replace_source_chunks(local_vs, safe_name)
        local_vs.add_documents(splits)

        meta = cls._load_meta()
        meta[safe_name] = {
            "filename": safe_name,
            "category": category or "Notes",
            "chunks": len(splits),
            "pages": pages,
            "size_bytes": os.path.getsize(file_path),
            "embedding_mode": used_mode,
            "source_url": raw_url,
            "uploaded_at": datetime.now(timezone.utc).isoformat(),
        }
        cls._save_meta(meta)

        return {
            "filename": safe_name,
            "title": title,
            "url": raw_url,
            "type": "youtube" if is_youtube else "web",
            "category": category or "Notes",
            "chunks": len(splits),
            "pages": pages,
            "embedding_mode": used_mode,
            "message": f"Ingested {len(splits)} chunks from {'YouTube lecture' if is_youtube else 'web article'} '{title}'.",
        }

    @staticmethod
    def _replace_source_chunks(vectorstore: Chroma, filename: str) -> None:
        try:
            existing = vectorstore.get(where={"source": filename})
            if existing and existing.get("ids"):
                vectorstore.delete(ids=existing["ids"])
        except Exception as e:
            logger.debug(f"Could not clean existing chunks for {filename}: {e}")

    @classmethod
    def get_indexed_documents(cls) -> List[Dict[str, Any]]:
        """Return enriched list of indexed documents."""
        if not os.path.exists(settings.DATA_DIR):
            return []
        meta = cls._load_meta()
        docs: List[Dict[str, Any]] = []
        for f in sorted(os.listdir(settings.DATA_DIR)):
            full = os.path.join(settings.DATA_DIR, f)
            if not os.path.isfile(full) or f.startswith("_index_meta"):
                continue
            info = meta.get(f, {})
            docs.append({
                "filename": f,
                "category": info.get("category", "General"),
                "chunks": info.get("chunks", None),
                "pages": info.get("pages", None),
                "size_bytes": info.get("size_bytes", os.path.getsize(full)),
                "embedding_mode": info.get("embedding_mode", "local"),
                "uploaded_at": info.get("uploaded_at", None),
            })
        return docs

    @classmethod
    def get_indexed_files(cls) -> List[str]:
        return [d["filename"] for d in cls.get_indexed_documents()]

    @classmethod
    def delete_document(cls, filename: str, provider_cfg: Optional[Dict[str, Any]] = None) -> bool:
        """Delete raw file, manifest entry, and chunks from ChromaDB collections."""
        safe = sanitize_filename(filename)
        file_path = os.path.join(settings.DATA_DIR, safe)
        existed = os.path.exists(file_path)
        if existed:
            os.remove(file_path)

        # Remove from manifest
        meta = cls._load_meta()
        if safe in meta:
            meta.pop(safe)
            cls._save_meta(meta)

        # Remove chunks from local384 and cloud collection (if configured)
        for mode in ("local", "openai", "gemini"):
            try:
                if mode == "local":
                    vs, _ = cls.get_vectorstore(embedding_mode="local")
                elif provider_cfg and provider_cfg.get("supports_embeddings") and provider_cfg.get("api_key"):
                    prov_mode = "gemini" if provider_cfg.get("provider") == "gemini" else "openai"
                    if prov_mode != mode:
                        continue
                    vs, _ = cls.get_vectorstore(provider_cfg=provider_cfg, embedding_mode=mode)
                else:
                    continue
                cls._replace_source_chunks(vs, safe)
            except Exception as e:
                logger.debug(f"Delete from {mode} collection skipped: {e}")

        return existed

    @classmethod
    def get_document_chunks(cls, filename: str, limit: int = 50) -> List[Dict[str, Any]]:
        """Return stored chunks for preview modal."""
        safe = sanitize_filename(filename)
        vs, _ = cls.get_vectorstore(embedding_mode="local")
        data = vs.get(where={"source": safe})
        docs = data.get("documents") or []
        metas = data.get("metadatas") or []

        if not docs:
            # Backfill preview directly from file on disk if uploaded before upgrade
            file_path = os.path.join(settings.DATA_DIR, safe)
            if os.path.exists(file_path):
                splits, _, _ = cls._load_and_split(file_path)
                return [
                    {
                        "chunk_index": s.metadata.get("chunk_index", i + 1),
                        "page": s.metadata.get("page_num", 1),
                        "category": s.metadata.get("category", "General"),
                        "text": s.page_content,
                    }
                    for i, s in enumerate(splits[:limit])
                ]
            return []

        items = []
        for i, (text, m) in enumerate(zip(docs, metas)):
            m = m or {}
            items.append({
                "chunk_index": m.get("chunk_index", i + 1),
                "page": m.get("page_num", (m.get("page", 0) + 1 if isinstance(m.get("page"), int) else 1)),
                "category": m.get("category", "General"),
                "text": text,
            })
        items.sort(key=lambda x: (x["page"], x["chunk_index"]))
        return items[:limit]

    @classmethod
    def hybrid_search(
        cls,
        query: str,
        provider_cfg: Optional[Dict[str, Any]] = None,
        k: int = 4,
        category_filter: Optional[str] = None,
        source_filter: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Combine Chroma vector similarity with BM25 keyword scoring for exact matches
        (course codes like CS301, dates, formulas) and semantic recall.
        """
        where_filter: Optional[Dict[str, Any]] = None
        if source_filter and source_filter != "ALL":
            where_filter = {"source": source_filter}
        elif category_filter and category_filter != "ALL":
            where_filter = {"category": category_filter}

        # Pick best available vectorstore
        use_cloud = bool(provider_cfg and provider_cfg.get("supports_embeddings") and provider_cfg.get("api_key"))
        candidates: List[Tuple[Any, float]] = []

        if use_cloud:
            try:
                vs, _ = cls.get_vectorstore(provider_cfg=provider_cfg)
                raw = vs.similarity_search_with_relevance_scores(query, k=max(k * 3, 12), filter=where_filter)
                candidates = [(doc, max(0.0, min(1.0, float(score)))) for doc, score in raw]
            except Exception as e:
                logger.warning(f"Cloud vector search failed ({e}), falling back to local384.")

        if not candidates:
            vs, _ = cls.get_vectorstore(embedding_mode="local")
            try:
                # Fetch all matching chunks if corpus is small, else top similarity hits
                all_data = vs.get(where=where_filter) if where_filter else vs.get()
                if all_data and all_data.get("documents"):
                    from langchain_core.documents import Document
                    docs = [
                        Document(page_content=txt, metadata=m or {})
                        for txt, m in zip(all_data["documents"], all_data["metadatas"])
                    ]
                    if len(docs) <= 150:
                        # Compute exact local cosine + BM25 across all chunks using cached embedder
                        embedder = cls._local_embedder
                        qv = embedder.embed_query(query)
                        dvs = embedder.embed_documents([d.page_content for d in docs])
                        vec_scores = [sum(a * b for a, b in zip(qv, dv)) for dv in dvs]
                        candidates = list(zip(docs, [max(0.0, float(s)) for s in vec_scores]))
                    else:
                        raw = vs.similarity_search_with_relevance_scores(query, k=max(k * 3, 12), filter=where_filter)
                        candidates = [(doc, max(0.0, min(1.0, float(score)))) for doc, score in raw]
            except Exception as e:
                logger.error(f"Local hybrid search error: {e}")
                return []

        if not candidates:
            return []

        texts = [doc.page_content for doc, _ in candidates]
        bm25_scores = compute_bm25_scores(query, texts)

        results: List[Dict[str, Any]] = []
        for (doc, vec_score), kw_score in zip(candidates, bm25_scores):
            hybrid_score = 0.55 * vec_score + 0.45 * kw_score
            page_val = doc.metadata.get("page_num")
            if not page_val:
                p = doc.metadata.get("page")
                page_val = (p + 1) if isinstance(p, int) else 1
            results.append({
                "doc": doc,
                "content": doc.page_content,
                "source": doc.metadata.get("source", "Unknown"),
                "page": page_val,
                "category": doc.metadata.get("category", "General"),
                "chunk_index": doc.metadata.get("chunk_index", 1),
                "vector_score": round(vec_score, 3),
                "keyword_score": round(kw_score, 3),
                "score": round(hybrid_score, 3),
            })

        results.sort(key=lambda r: r["score"], reverse=True)
        return results[:k]


def _format_history(history: Optional[List[Dict[str, str]]]) -> str:
    if not history:
        return "No previous conversation."
    recent = history[-6:]
    lines = []
    for msg in recent:
        role = "User" if msg.get("role") == "user" else "Assistant"
        content = (msg.get("content") or "").strip()
        if len(content) > 500:
            content = content[:500] + "..."
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


def _make_citation(item: Dict[str, Any], citation_type: str = "document") -> Dict[str, Any]:
    snippet = (item.get("content") or "").strip()
    return {
        "source": item.get("source", "Unknown"),
        "page": item.get("page"),
        "category": item.get("category"),
        "chunk_index": item.get("chunk_index"),
        "score": item.get("score"),
        "vector_score": item.get("vector_score"),
        "keyword_score": item.get("keyword_score"),
        "snippet": snippet,
        "type": citation_type,
    }


def _strip_json_fences(raw: str) -> str:
    s = (raw or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    return s.strip()


class AgenticRAGWorkflow:
    """Implements routing, query rewriting, hybrid retrieval, grading, generation, evaluation, comparison, and study mode."""

    def __init__(
        self,
        openai_api_key: str | None = None,
        tavily_api_key: str | None = None,
        provider_cfg: Optional[Dict[str, Any]] = None,
    ):
        self.tavily_api_key = tavily_api_key
        if provider_cfg is None:
            provider_cfg = {
                "provider": "openai",
                "api_key": openai_api_key or settings.OPENAI_API_KEY,
                "model": settings.LLM_MODEL,
                "base_url": None,
                "supports_embeddings": True,
                "embedding_model": settings.EMBEDDING_MODEL,
                "label": "OpenAI",
            }
        self.provider_cfg = provider_cfg
        self.openai_api_key = provider_cfg.get("api_key")

        llm_kwargs: Dict[str, Any] = {
            "api_key": provider_cfg.get("api_key") or "local-key",
            "model": provider_cfg.get("model") or settings.LLM_MODEL,
            "temperature": 0,
        }
        if provider_cfg.get("base_url"):
            llm_kwargs["base_url"] = provider_cfg["base_url"]

        self.llm_kwargs = llm_kwargs
        self.llm = ChatOpenAI(**llm_kwargs)
        self._failed_models: set = set()
        self.parser = JsonOutputParser()

    def _is_retryable_model_error(self, err: Exception) -> bool:
        msg = str(err)
        return any(code in msg for code in ("404", "503", "429", "overloaded", "unavailable", "Service Unavailable"))

    def _try_switch_to_available_model(self) -> Optional[str]:
        """If the configured model returns 404/503/429, pick another active Flash/chat model automatically."""
        base_url = (self.provider_cfg.get("base_url") or "").rstrip("/")
        api_key = self.provider_cfg.get("api_key") or ""
        cur = self.provider_cfg.get("model") or ""
        self._failed_models.add(cur)

        # Quick well-known Gemini fallbacks before hitting /models
        quick_fallbacks: List[str] = []
        if self.provider_cfg.get("provider") == "gemini":
            quick_fallbacks = ["gemini-flash-lite-latest", "gemini-2.5-flash-lite", "gemini-2.5-flash", "gemini-2.0-flash"]
            for fb in quick_fallbacks:
                if fb not in self._failed_models:
                    logger.info(f"Auto-switching Gemini model from '{cur}' to '{fb}'.")
                    self.provider_cfg["model"] = fb
                    self.llm_kwargs["model"] = fb
                    self.llm = ChatOpenAI(**self.llm_kwargs)
                    return fb

        if not base_url or not api_key:
            return None
        try:
            import httpx
            resp = httpx.get(
                f"{base_url}/models",
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=8.0,
            )
            if resp.status_code != 200:
                return None
            data = resp.json()
            ids = [
                (m.get("id") or "").replace("models/", "")
                for m in (data.get("data") or [])
                if m.get("id")
            ]
            bad_terms = ("embed", "imagen", "veo", "tts", "audio", "whisper", "aqa", "robotics", "computer-use")
            candidates = [i for i in ids if i not in self._failed_models and not any(b in i.lower() for b in bad_terms)]
            if not candidates:
                return None
            flash_lite = [c for c in candidates if "flash" in c.lower() and "lite" in c.lower()]
            flash_any = [c for c in candidates if "flash" in c.lower()]
            picked = (flash_any or flash_lite or candidates)[0]
            logger.info(f"Auto-switching model from '{cur}' to '{picked}'.")
            self.provider_cfg["model"] = picked
            self.llm_kwargs["model"] = picked
            self.llm = ChatOpenAI(**self.llm_kwargs)
            return picked
        except Exception as e:
            logger.debug(f"Auto model discovery failed: {e}")
            return None

    def _invoke_json(self, prompt: ChatPromptTemplate, params: Dict[str, Any]) -> Dict[str, Any]:
        """Robust JSON invocation with auto-fallback on 404/503/429 across OpenAI, Gemini, Groq, and Ollama."""
        last_err: Optional[Exception] = None
        raw = None
        for attempt in range(3):
            try:
                raw = (prompt | self.llm).invoke(params).content
                break
            except Exception as e:
                last_err = e
                if attempt < 2 and self._is_retryable_model_error(e) and self._try_switch_to_available_model():
                    continue
                raise
        if raw is None and last_err:
            raise last_err
        cleaned = _strip_json_fences(raw or "")
        try:
            return json.loads(cleaned)
        except Exception:
            match = re.search(r"(\{.*\}|\[.*\])", cleaned, re.DOTALL)
            if match:
                return json.loads(match.group(1))
            raise ValueError(f"Could not parse JSON from model output: {cleaned[:200]}")

    def route_query(self, query: str, history_text: str, has_docs: bool) -> Dict[str, Any]:
        prompt = ChatPromptTemplate.from_messages([
            ("system",
             "You are an expert router for a college Agentic RAG assistant. Analyze the user query (with recent chat history) and classify it into ONE route:\n"
             "1. 'VEC_DB': Questions about uploaded files, syllabus, notes, lectures, exams, handbooks, placements, events, assignments, or follow-ups referencing previously discussed document content.\n"
             "2. 'WEB_SEARCH': Current news, live info, coding errors, or general world knowledge clearly outside local college documents.\n"
             "3. 'DIRECT_CHAT': Greetings, thanks, or casual conversation needing no retrieval.\n\n"
             "Note: Local documents available = {has_docs}.\n"
             "Respond ONLY with valid JSON: {{\"route\": \"VEC_DB\"|\"WEB_SEARCH\"|\"DIRECT_CHAT\", \"reasoning\": \"brief explanation\"}}."),
            ("human", "Conversation history:\n{history}\n\nLatest query: {query}")
        ])
        try:
            res = self._invoke_json(prompt, {"query": query, "history": history_text, "has_docs": str(has_docs)})
            route = str(res.get("route", "VEC_DB" if has_docs else "DIRECT_CHAT")).upper()
            if route not in {"VEC_DB", "WEB_SEARCH", "DIRECT_CHAT"}:
                route = "VEC_DB" if has_docs else "WEB_SEARCH"
            return {"route": route, "reasoning": res.get("reasoning", "Classified based on query intent.")}
        except Exception as e:
            logger.error(f"Routing error: {e}")
            fallback = "VEC_DB" if has_docs else "WEB_SEARCH"
            return {"route": fallback, "reasoning": f"Defaulted to {fallback} due to router parse error."}

    def rewrite_query(self, query: str, history_text: str, purpose: str = "retrieval") -> str:
        prompt = ChatPromptTemplate.from_messages([
            ("system",
             "You rewrite user questions into crisp, standalone search queries optimized for {purpose}.\n"
             "Resolve pronouns like 'it', 'that', 'point 2' using the conversation history.\n"
             "Respond ONLY with valid JSON: {{\"rewritten_query\": \"...\"}}."),
            ("human", "History:\n{history}\n\nOriginal query: {query}")
        ])
        try:
            res = self._invoke_json(prompt, {"query": query, "history": history_text, "purpose": purpose})
            rq = (res.get("rewritten_query") or "").strip()
            return rq or query
        except Exception as e:
            logger.debug(f"Query rewrite error: {e}")
            return query

    def grade_documents(self, query: str, items: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int, int]:
        """Batch-grade all retrieved chunks in a SINGLE LLM call (4x faster than per-chunk calls)."""
        if not items:
            return [], 0, 0
        blocks = "\n\n".join(
            [f"[Chunk {i+1}]\n{it['content'][:900]}" for i, it in enumerate(items)]
        )
        prompt = ChatPromptTemplate.from_messages([
            ("system",
             "You are a fast grader. For EACH numbered chunk below, decide whether it contains useful info to answer the user query.\n"
             "Respond ONLY with valid JSON: {{\"scores\": [\"yes\"|\"no\", ...]}} with EXACTLY {n} entries in order."),
            ("human", "User query: {query}\n\nChunks:\n{blocks}")
        ])
        try:
            res = self._invoke_json(prompt, {"query": query, "blocks": blocks, "n": len(items)})
            scores = res.get("scores", [])
            if not isinstance(scores, list) or len(scores) != len(items):
                raise ValueError("Score count mismatch")
            relevant = []
            yes_cnt = 0
            no_cnt = 0
            for item, sc in zip(items, scores):
                if str(sc).strip().lower().startswith("y"):
                    relevant.append(item)
                    yes_cnt += 1
                else:
                    no_cnt += 1
            return relevant, yes_cnt, no_cnt
        except Exception as e:
            logger.debug(f"Batch grading error: {e}")
            return items, len(items), 0

    def perform_web_search(self, query: str) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        if self.tavily_api_key:
            try:
                tavily = TavilySearchResults(tavily_api_key=self.tavily_api_key, max_results=3)
                search_res = tavily.invoke(query)
                for r in search_res:
                    results.append({
                        "content": r.get("content", ""),
                        "source": r.get("url", "Tavily Search"),
                        "page": None,
                        "category": "Web",
                        "score": None,
                    })
                return results
            except Exception as e:
                logger.warning(f"Tavily failed ({e}); falling back to DuckDuckGo.")

        try:
            ddg = DuckDuckGoSearchAPIWrapper(max_results=3)
            search_res = ddg.results(query, max_results=3)
            for r in search_res:
                results.append({
                    "content": r.get("snippet", ""),
                    "source": r.get("link", "DuckDuckGo Search"),
                    "page": None,
                    "category": "Web",
                    "score": None,
                })
        except Exception as e:
            logger.error(f"DuckDuckGo search failed: {e}")
            results.append({
                "content": "Web search failed due to rate limits or connectivity issues.",
                "source": "Search Error",
                "page": None,
                "category": "Web",
                "score": None,
            })
        return results

    def generate_response(self, query: str, context_str: str, source_type: str, history_text: str, cite_instructions: bool = True) -> str:
        extra = "When answering from sources, cite inline markers like [1], [2] matching the numbered context blocks." if cite_instructions else ""
        prompt = ChatPromptTemplate.from_messages([
            ("system",
             "You are an intelligent College Agentic RAG Assistant. Answer clearly and accurately using the provided context and conversation history.\n"
             "If the context does not contain the answer, say so honestly instead of making things up. {extra}\n"
             "Use clean Markdown formatting (headings, bullets, bold terms) where helpful.\n\n"
             "Conversation History:\n{history}\n\n"
             "Context ({source_type}):\n{context}"),
            ("human", "{query}")
        ])
        try:
            res = (prompt | self.llm).invoke({
                "query": query,
                "context": context_str,
                "source_type": source_type,
                "history": history_text,
                "extra": extra,
            })
        except Exception as e:
            if self._is_retryable_model_error(e) and self._try_switch_to_available_model():
                res = (prompt | self.llm).invoke({
                    "query": query,
                    "context": context_str,
                    "source_type": source_type,
                    "history": history_text,
                    "extra": extra,
                })
            else:
                raise
        return res.content

    def generate_response_stream(self, query: str, context_str: str, source_type: str, history_text: str, cite_instructions: bool = True) -> Generator[str, None, None]:
        """Stream answer tokens immediately so perceived latency is minimal."""
        extra = "When answering from sources, cite inline markers like [1], [2] matching the numbered context blocks." if cite_instructions else ""
        prompt = ChatPromptTemplate.from_messages([
            ("system",
             "You are an intelligent College Agentic RAG Assistant. Answer clearly and accurately using the provided context and conversation history.\n"
             "If the context does not contain the answer, say so honestly instead of making things up. {extra}\n"
             "Use clean Markdown formatting (headings, bullets, bold terms) where helpful.\n\n"
             "Conversation History:\n{history}\n\n"
             "Context ({source_type}):\n{context}"),
            ("human", "{query}")
        ])
        try:
            for chunk in (prompt | self.llm).stream({
                "query": query,
                "context": context_str,
                "source_type": source_type,
                "history": history_text,
                "extra": extra,
            }):
                txt = getattr(chunk, "content", "") or ""
                if txt:
                    yield txt
        except Exception as e:
            if self._is_retryable_model_error(e) and self._try_switch_to_available_model():
                for chunk in (prompt | self.llm).stream({
                    "query": query,
                    "context": context_str,
                    "source_type": source_type,
                    "history": history_text,
                    "extra": extra,
                }):
                    txt = getattr(chunk, "content", "") or ""
                    if txt:
                        yield txt
            else:
                raise

    def _needs_rewrite(self, query: str, history: Optional[List[Dict[str, str]]]) -> bool:
        if not history:
            return False
        q_lower = query.lower()
        follow_up_tokens = ("it", "that", "this", "they", "those", "these", "them", "he", "she", "above", "previous", "point", "more", "explain", "example", "elaborate", "same", "also")
        words = set(re.findall(r"[a-z0-9]+", q_lower))
        return len(words) <= 4 or bool(words.intersection(follow_up_tokens))

    def _is_trivial_greeting(self, query: str) -> bool:
        clean = re.sub(r"[^a-z\s]", "", (query or "").lower()).strip()
        greetings = {"hi", "hello", "hey", "hii", "yo", "good morning", "good afternoon", "good evening", "thanks", "thank you", "bye", "ok", "okay", "cool", "great"}
        return clean in greetings

    def evaluate_response(self, query: str, context_str: str, response: str) -> Dict[str, Any]:
        prompt = ChatPromptTemplate.from_messages([
            ("system",
             "You are an AI evaluator grading a RAG chatbot's answer.\n"
             "Assess:\n"
             "1. 'faithfulness' (0.0 to 1.0): Grounded in the provided context without hallucinating unsupported facts.\n"
             "2. 'relevance' (0.0 to 1.0): Directly and completely answers the user query.\n"
             "Respond ONLY with valid JSON: {{\"faithfulness\": 0.9, \"relevance\": 0.9, \"reasoning\": \"brief explanation\"}}."),
            ("human", "Context:\n{context}\n\nUser Query: {query}\n\nChatbot Response:\n{response}")
        ])
        try:
            res = self._invoke_json(prompt, {"query": query, "context": context_str[:3500], "response": response[:2000]})
            return {
                "faithfulness": max(0.0, min(1.0, float(res.get("faithfulness", 0.9)))),
                "relevance": max(0.0, min(1.0, float(res.get("relevance", 0.9)))),
                "reasoning": str(res.get("reasoning", "Evaluation completed.")),
            }
        except Exception as e:
            logger.debug(f"Evaluation error: {e}")
            return {"faithfulness": 0.85, "relevance": 0.85, "reasoning": "Could not parse evaluator JSON cleanly."}

    # -------- Streaming Agentic CRAG Pipeline --------
    def execute_stream(
        self,
        query: str,
        history: Optional[List[Dict[str, str]]] = None,
        category_filter: Optional[str] = None,
        source_filter: Optional[str] = None,
        privacy_mode: bool = False,
    ) -> Generator[Dict[str, Any], None, None]:
        t0 = time.perf_counter()
        traces: List[Dict[str, str]] = []
        citations: List[Dict[str, Any]] = []
        context_str = ""
        source_type = "None"
        history_text = _format_history(history)
        has_docs = len(VectorStoreManager.get_indexed_files()) > 0
        search_query = query
        rewritten_query: Optional[str] = None

        def emit_trace(step: str, status: str, detail: str):
            tr = {"step": step, "status": status, "detail": detail}
            traces.append(tr)
            return {"event": "trace", "data": tr}

        if privacy_mode:
            yield emit_trace("Privacy", "Strict Local-Only Mode ACTIVE", "Web search fallback is blocked. Data stays inside local documents.")

        # Fast-path trivial greetings (single LLM call, instant response)
        if self._is_trivial_greeting(query):
            route = "DIRECT_CHAT"
            yield emit_trace("Router", "Fast path: DIRECT_CHAT", "Detected greeting/acknowledgement — skipping retrieval & grading.")
        else:
            # 1. Intent Routing
            yield emit_trace("Router", "Analyzing query intent...", f"{self.provider_cfg.get('label')} ({self.provider_cfg.get('model')})")
            route_decision = self.route_query(query, history_text, has_docs)
            route = route_decision["route"]
            if privacy_mode and route == "WEB_SEARCH":
                route = "VEC_DB" if has_docs else "DIRECT_CHAT"
                yield emit_trace("Privacy", f"Blocked WEB_SEARCH → {route}", "Strict Local-Only Mode redirected query locally.")
            else:
                yield emit_trace("Router", f"Routed to: {route}", route_decision["reasoning"])

        # 2. Query Rewriting ONLY when needed (follow-up pronouns / short follow-up with history)
        if route in {"VEC_DB", "WEB_SEARCH"} and self._needs_rewrite(query, history):
            yield emit_trace("QueryRewriter", "Resolving follow-up context...", "Optimizing query from conversation history.")
            rq = self.rewrite_query(query, history_text, purpose="document retrieval" if route == "VEC_DB" else "web search")
            if rq.lower() != query.lower():
                rewritten_query = rq
                search_query = rq
                yield emit_trace("QueryRewriter", "Query rewritten", f"'{query}' → '{rq}'")

        # 3. Hybrid Vector + BM25 Retrieval
        if route == "VEC_DB":
            filter_note = ""
            if source_filter and source_filter != "ALL":
                filter_note = f" (file: {source_filter})"
            elif category_filter and category_filter != "ALL":
                filter_note = f" (category: {category_filter})"

            yield emit_trace("Retriever", f"Running Hybrid Search{filter_note}...", "ChromaDB vector + BM25 keyword matching.")
            items = VectorStoreManager.hybrid_search(
                search_query,
                provider_cfg=self.provider_cfg,
                k=4,
                category_filter=category_filter,
                source_filter=source_filter,
            )

            if not items:
                if privacy_mode:
                    yield emit_trace("Privacy", "No local chunks found (Web blocked)", "Strict Local-Only Mode prevents web fallback.")
                    context_str = "No relevant local documents found. Strict Local Privacy Mode is enabled, so web search is disabled."
                    source_type = "Local Only (No Match)"
                else:
                    yield emit_trace("Retriever", "No matching chunks found", "Falling back to Web Search (CRAG).")
                    route = "WEB_SEARCH"
            else:
                yield emit_trace("Grader", f"Batch-grading {len(items)} chunks...", "Single LLM call for fast relevance filtering.")
                relevant, yes_cnt, no_cnt = self.grade_documents(query, items)
                yield emit_trace("Grader", f"Relevance: {yes_cnt} Relevant, {no_cnt} Irrelevant", "Filtered noisy chunks.")

                if not relevant:
                    if privacy_mode:
                        yield emit_trace("Privacy", "Local chunks irrelevant (Web blocked)", "Using strict local honesty notice — web search blocked.")
                        context_str = "Retrieved local document chunks did not directly answer the question, and Strict Local Privacy Mode blocks web search. State clearly that the uploaded documents do not cover this topic."
                        source_type = "Local Only (Irrelevant)"
                    else:
                        yield emit_trace("Grader", "All chunks irrelevant — CRAG fallback", "Switching to Web Search.")
                        route = "WEB_SEARCH"
                else:
                    citations = [_make_citation(it, "document") for it in relevant]
                    context_str = "\n\n---\n\n".join(
                        [f"[{i+1}] Source: {it['source']} (Page {it['page']})\n{it['content']}" for i, it in enumerate(relevant)]
                    )
                    source_type = "Local Hybrid DB (Private)" if privacy_mode else "Local Hybrid DB"

        # 4. Web Search Path
        if route == "WEB_SEARCH" and not privacy_mode:
            yield emit_trace("WebSearch", "Searching the web...", f"Query: '{search_query}'")
            web_results = self.perform_web_search(search_query)
            citations = [_make_citation(r, "web") for r in web_results]
            context_str = "\n\n---\n\n".join(
                [f"[{i+1}] URL: {r['source']}\n{r['content']}" for i, r in enumerate(web_results)]
            )
            source_type = "Web Search (CRAG)" if rewritten_query else "Web Search"
            yield emit_trace("WebSearch", f"Found {len(web_results)} web results", "Ready to stream answer.")
        elif route == "DIRECT_CHAT":
            context_str = "General conversational query — no external retrieval required."
            source_type = "General Chat (Private)" if privacy_mode else "General Chat"

        # 5. Streamed Token-by-Token Generation (answer appears immediately!)
        yield emit_trace("Generator", "Streaming answer...", f"Context: {source_type}")
        answer_parts: List[str] = []
        for token in self.generate_response_stream(
            query, context_str, source_type, history_text, cite_instructions=(len(citations) > 0)
        ):
            answer_parts.append(token)
            yield {"event": "answer_chunk", "data": {"chunk": token}}
        answer = "".join(answer_parts)

        # 6. Fast Self-Evaluation (skip extra LLM round-trip for Direct Chat)
        if route == "DIRECT_CHAT":
            metrics = {"faithfulness": 1.0, "relevance": 1.0, "reasoning": "Direct conversational response (no retrieval required)."}
        else:
            yield emit_trace("Evaluator", "Grading Faithfulness & Relevance...", "Self-checking answer against retrieved sources.")
            metrics = self.evaluate_response(query, context_str, answer)

        latency_ms = int((time.perf_counter() - t0) * 1000)
        yield emit_trace(
            "Evaluator",
            f"Done in {(latency_ms/1000):.2f}s",
            f"Faithfulness: {metrics['faithfulness']:.2f} | Relevance: {metrics['relevance']:.2f}",
        )

        sources = list(dict.fromkeys([c["source"] for c in citations]))
        final_payload = {
            "answer": answer,
            "route": route,
            "sources": sources,
            "citations": citations,
            "source_type": source_type,
            "rewritten_query": rewritten_query,
            "privacy_mode": privacy_mode,
            "latency_ms": latency_ms,
            "traces": traces,
            "metrics": metrics,
            "provider": self.provider_cfg.get("label"),
            "model": self.provider_cfg.get("model"),
        }
        yield {"event": "result", "data": final_payload}

    def execute(
        self,
        query: str,
        history: Optional[List[Dict[str, str]]] = None,
        category_filter: Optional[str] = None,
        source_filter: Optional[str] = None,
        privacy_mode: bool = False,
    ) -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        for event in self.execute_stream(
            query,
            history=history,
            category_filter=category_filter,
            source_filter=source_filter,
            privacy_mode=privacy_mode,
        ):
            if event["event"] == "result":
                result = event["data"]
        return result

    # -------- Naive RAG (for Viva Comparison Mode) --------
    def execute_naive(
        self,
        query: str,
        category_filter: Optional[str] = None,
        source_filter: Optional[str] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        items = VectorStoreManager.hybrid_search(
            query,
            provider_cfg=self.provider_cfg,
            k=3,
            category_filter=category_filter,
            source_filter=source_filter,
        )
        if items:
            context_str = "\n\n---\n\n".join(
                [f"[{i+1}] Source: {it['source']} (Page {it['page']})\n{it['content']}" for i, it in enumerate(items)]
            )
            citations = [_make_citation(it, "document") for it in items]
            source_type = "Local Vector DB (No Grading)"
        else:
            context_str = "No documents retrieved."
            citations = []
            source_type = "Empty Vector DB"

        answer = self.generate_response(query, context_str, source_type, "No history.", cite_instructions=False)
        metrics = self.evaluate_response(query, context_str, answer)
        latency_ms = int((time.perf_counter() - t0) * 1000)

        return {
            "answer": answer,
            "route": "NAIVE_RAG",
            "sources": list(dict.fromkeys([c["source"] for c in citations])),
            "citations": citations,
            "source_type": source_type,
            "latency_ms": latency_ms,
            "metrics": metrics,
        }

    # -------- Study Mode Generator (Quiz / Flashcards / Study Plan) --------
    def generate_study_material(
        self,
        mode: str,
        source_filter: Optional[str] = None,
        category_filter: Optional[str] = None,
        count: int = 5,
    ) -> Dict[str, Any]:
        mode = (mode or "quiz").lower().strip()
        count = max(3, min(10, int(count or 5)))

        # Gather representative chunks from selected document/category
        docs_list = VectorStoreManager.get_indexed_documents()
        if source_filter and source_filter != "ALL":
            target_docs = [d["filename"] for d in docs_list if d["filename"] == source_filter]
        elif category_filter and category_filter != "ALL":
            target_docs = [d["filename"] for d in docs_list if d["category"] == category_filter]
        else:
            target_docs = [d["filename"] for d in docs_list]

        if not target_docs:
            raise ValueError("No indexed documents match your selection. Please upload a PDF, TXT, or MD file first.")

        combined_chunks: List[str] = []
        per_doc = max(2, 12 // max(1, len(target_docs)))
        for fn in target_docs:
            chunks = VectorStoreManager.get_document_chunks(fn, limit=per_doc)
            for ch in chunks:
                combined_chunks.append(f"[{fn} p.{ch['page']}] {ch['text']}")

        context_str = "\n\n---\n\n".join(combined_chunks)[:9000]
        if not context_str.strip():
            raise ValueError("Selected documents appear empty.")

        if mode == "quiz":
            prompt = ChatPromptTemplate.from_messages([
                ("system",
                 "You are a college professor creating a {count}-question multiple choice quiz strictly from the provided study material.\n"
                 "Respond ONLY with valid JSON:\n"
                 "{{\"title\": \"Quiz title\", \"questions\": [{{\"question\": \"...\", \"options\": [\"A\", \"B\", \"C\", \"D\"], \"answer_index\": 0, \"explanation\": \"...\"}}]}}"),
                ("human", "Study Material:\n{context}")
            ])
            data = self._invoke_json(prompt, {"count": count, "context": context_str})
            data["mode"] = "quiz"
            data["sources"] = target_docs
            return data

        if mode == "flashcards":
            prompt = ChatPromptTemplate.from_messages([
                ("system",
                 "You are a study coach creating {count} concise flashcards strictly from the provided study material.\n"
                 "Respond ONLY with valid JSON:\n"
                 "{{\"title\": \"Flashcards title\", \"cards\": [{{\"front\": \"Question or Term\", \"back\": \"Clear concise answer\"}}]}}"),
                ("human", "Study Material:\n{context}")
            ])
            data = self._invoke_json(prompt, {"count": count, "context": context_str})
            data["mode"] = "flashcards"
            data["sources"] = target_docs
            return data

        # Study Plan
        prompt = ChatPromptTemplate.from_messages([
            ("system",
             "You are an academic mentor. Build a practical 7-day study plan based strictly on the provided syllabus/notes.\n"
             "Use clean Markdown with Day 1–Day 7 headings, key topics, practice tasks, and revision tips."),
            ("human", "Study Material:\n{context}")
        ])
        plan_md = (prompt | self.llm).invoke({"context": context_str}).content
        return {
            "mode": "study_plan",
            "title": "7-Day Study Plan",
            "markdown": plan_md,
            "sources": target_docs,
        }

    # -------- Helper to gather context for intelligence tools --------
    def _collect_context(
        self,
        sources: Optional[List[str]] = None,
        category_filter: Optional[str] = None,
        max_chars: int = 10000,
    ) -> Tuple[str, List[str]]:
        docs_list = VectorStoreManager.get_indexed_documents()
        if sources and "ALL" not in sources:
            target_docs = [d["filename"] for d in docs_list if d["filename"] in sources]
        elif category_filter and category_filter != "ALL":
            target_docs = [d["filename"] for d in docs_list if d["category"] == category_filter]
        else:
            target_docs = [d["filename"] for d in docs_list]

        if not target_docs:
            raise ValueError("No indexed documents found for the selected scope. Please upload a document first.")

        blocks: List[str] = []
        per_doc = max(3, 18 // max(1, len(target_docs)))
        for fn in target_docs:
            chunks = VectorStoreManager.get_document_chunks(fn, limit=per_doc)
            for ch in chunks:
                blocks.append(f"[{fn} | Page {ch['page']}]\n{ch['text']}")

        context_str = "\n\n---\n\n".join(blocks)[:max_chars]
        if not context_str.strip():
            raise ValueError("Selected documents contain no text.")
        return context_str, target_docs

    # -------- 1. Claim-by-Claim Fact Verification --------
    def verify_claims(self, answer: str, citations: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not (answer or "").strip():
            return {"claims": [], "summary": {"verified": 0, "web": 0, "unsupported": 0}}
        source_blocks = []
        for i, c in enumerate(citations or []):
            kind = "WEB" if c.get("type") == "web" else "PDF"
            page_info = f" Page {c.get('page')}" if c.get("page") else ""
            source_blocks.append(f"[S{i+1} | {kind} | {c.get('source', 'Unknown')}{page_info}]\n{(c.get('snippet') or '')[:1200]}")
        sources_text = "\n\n".join(source_blocks) if source_blocks else "No retrieved sources."

        prompt = ChatPromptTemplate.from_messages([
            ("system",
             "You are a strict fact-checking verifier. Split the assistant answer into key factual claims (max 8 claims).\n"
             "Check EACH claim against the provided Sources.\n"
             "Assign status:\n"
             "- 'verified': directly supported by a PDF source\n"
             "- 'web': directly supported by a WEB source\n"
             "- 'unsupported': NOT supported by the sources (or invented/general outside knowledge)\n"
             "Respond ONLY with valid JSON:\n"
             "{{\"claims\": [{{\"claim\": \"...\", \"status\": \"verified\"|\"web\"|\"unsupported\", \"source\": \"filename or URL or None\", \"page\": 1, \"quote\": \"exact short supporting quote from source or explanation\"}}]}}"),
            ("human", "Sources:\n{sources}\n\nAssistant Answer:\n{answer}")
        ])
        res = self._invoke_json(prompt, {"sources": sources_text[:7000], "answer": answer[:3000]})
        claims = res.get("claims") or []
        summary = {"verified": 0, "web": 0, "unsupported": 0}
        for cl in claims:
            st = str(cl.get("status", "unsupported")).lower()
            if st not in summary:
                st = "unsupported"
            cl["status"] = st
            summary[st] += 1
        return {"claims": claims, "summary": summary}

    # -------- 2. Visual Knowledge Graph Extractor --------
    def build_knowledge_graph(
        self,
        source_filter: Optional[str] = None,
        category_filter: Optional[str] = None,
    ) -> Dict[str, Any]:
        sources = [source_filter] if source_filter and source_filter != "ALL" else None
        context_str, target_docs = self._collect_context(sources=sources, category_filter=category_filter, max_chars=9000)

        prompt = ChatPromptTemplate.from_messages([
            ("system",
             "You are a knowledge-graph architect for college study notes. Extract 10 to 16 key concepts (nodes) and 12 to 24 relationships (edges) from the provided documents.\n"
             "Respond ONLY with valid JSON:\n"
             "{{\"nodes\": [{{\"id\": \"short_id\", \"label\": \"Concept Name\", \"group\": \"core|method|theory|term|exam\", \"page\": 1, \"source\": \"filename\", \"summary\": \"1-2 sentence definition\"}}],\n"
             "\"edges\": [{{\"source\": \"node_id_1\", \"target\": \"node_id_2\", \"relation\": \"brief verb phrase\"}}]}}"),
            ("human", "Documents:\n{context}")
        ])
        data = self._invoke_json(prompt, {"context": context_str})
        nodes = data.get("nodes") or []
        node_ids = {n.get("id") for n in nodes if n.get("id")}
        edges = [e for e in (data.get("edges") or []) if e.get("source") in node_ids and e.get("target") in node_ids]
        return {"nodes": nodes, "edges": edges, "sources": target_docs}

    # -------- 3. Past-Paper / Question Bank Intelligence --------
    def analyze_question_papers(
        self,
        sources: Optional[List[str]] = None,
        category_filter: Optional[str] = None,
    ) -> Dict[str, Any]:
        context_str, target_docs = self._collect_context(sources=sources, category_filter=category_filter, max_chars=11000)

        prompt = ChatPromptTemplate.from_messages([
            ("system",
             "You are a college exam analyst. Analyze the provided question paper(s) / question bank(s).\n"
             "Identify repeated or high-weightage topics, rank them by exam priority ('High', 'Medium', 'Low'), estimate frequency, and generate a crisp predicted mock paper (5 key questions).\n"
             "Respond ONLY with valid JSON:\n"
             "{{\"summary\": \"short overview\", \"topics\": [{{\"topic\": \"...\", \"priority\": \"High\"|\"Medium\"|\"Low\", \"frequency\": 2, \"marks_estimate\": \"10 marks\", \"sample_question\": \"...\"}}], \"predicted_paper\": [{{\"q_no\": 1, \"question\": \"...\", \"marks\": 10, \"focus_topic\": \"...\"}}]}}"),
            ("human", "Question Papers / Question Bank:\n{context}")
        ])
        data = self._invoke_json(prompt, {"context": context_str})
        data["sources"] = target_docs
        return data

    # -------- 4. Syllabus-vs-Notes Gap Finder --------
    def find_syllabus_gaps(
        self,
        syllabus_source: str,
        notes_sources: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        syllabus_text, _ = self._collect_context(sources=[syllabus_source], max_chars=5000)
        docs_list = VectorStoreManager.get_indexed_documents()
        if notes_sources and "ALL" not in notes_sources:
            target_notes = [n for n in notes_sources if n != syllabus_source]
        else:
            target_notes = [d["filename"] for d in docs_list if d["filename"] != syllabus_source]

        if not target_notes:
            raise ValueError("Upload at least one Notes/Study PDF (different from the Syllabus PDF) to compare coverage.")

        notes_text, used_notes = self._collect_context(sources=target_notes, max_chars=7500)

        prompt = ChatPromptTemplate.from_messages([
            ("system",
             "You are a syllabus auditor. Extract key topics from the SYLLABUS and check how well the NOTES cover each topic.\n"
             "Status must be 'Covered', 'Partial', or 'Missing'. Mention the matching notes file/page if found.\n"
             "Respond ONLY with valid JSON:\n"
             "{{\"coverage_percent\": 72, \"summary\": \"brief gap summary\", \"items\": [{{\"topic\": \"...\", \"unit\": \"Unit 1\", \"status\": \"Covered\"|\"Partial\"|\"Missing\", \"matched_source\": \"notes.pdf p.3 or None\", \"gap_note\": \"short recommendation\"}}]}}"),
            ("human", "SYLLABUS ({syl_name}):\n{syllabus}\n\nNOTES:\n{notes}")
        ])
        data = self._invoke_json(prompt, {"syl_name": syllabus_source, "syllabus": syllabus_text, "notes": notes_text})
        data["syllabus_source"] = syllabus_source
        data["notes_sources"] = used_notes
        return data

    # -------- 5. Mock Viva / Oral Exam Simulator --------
    def generate_viva_question(
        self,
        source_filter: Optional[str] = None,
        asked_questions: Optional[List[str]] = None,
        weak_topics: Optional[List[str]] = None,
        difficulty: str = "medium",
    ) -> Dict[str, Any]:
        sources = [source_filter] if source_filter and source_filter != "ALL" else None
        context_str, target_docs = self._collect_context(sources=sources, max_chars=7000)
        asked_str = "\n".join([f"- {q}" for q in (asked_questions or [])[-6:]]) or "None yet."
        weak_str = ", ".join(weak_topics or []) or "None identified yet."

        prompt = ChatPromptTemplate.from_messages([
            ("system",
             "You are a strict yet encouraging college professor conducting an oral VIVA exam strictly from the student's uploaded material.\n"
             "Ask ONE crisp viva question (difficulty: {difficulty}). Do NOT repeat previously asked questions. If weak topics exist, gently probe one.\n"
             "Respond ONLY with valid JSON:\n"
             "{{\"question\": \"...\", \"topic\": \"...\", \"source_hint\": \"filename p.X\", \"key_points\": [\"point 1\", \"point 2\", \"point 3\"]}}"),
            ("human", "Previously Asked:\n{asked}\n\nWeak Topics:\n{weak}\n\nStudy Material:\n{context}")
        ])
        data = self._invoke_json(prompt, {"difficulty": difficulty, "asked": asked_str, "weak": weak_str, "context": context_str})
        data["sources"] = target_docs
        return data

    def grade_viva_answer(
        self,
        question: str,
        student_answer: str,
        key_points: Optional[List[str]] = None,
        topic: str = "",
        source_filter: Optional[str] = None,
    ) -> Dict[str, Any]:
        items = VectorStoreManager.hybrid_search(
            f"{topic} {question}",
            provider_cfg=self.provider_cfg,
            k=3,
            source_filter=source_filter if source_filter and source_filter != "ALL" else None,
        )
        ref_ctx = "\n\n".join([f"[{i['source']} p.{i['page']}] {i['content'][:900]}" for i in items]) or "Use provided key points."
        kp_str = ", ".join(key_points or []) or "Assess accuracy and completeness."

        prompt = ChatPromptTemplate.from_messages([
            ("system",
             "You are a college professor grading a student's oral VIVA answer out of 10.\n"
             "Be fair, specific, and constructive. Identify key terms they covered and missed, and give an ideal 2-3 sentence model answer.\n"
             "Respond ONLY with valid JSON:\n"
             "{{\"score\": 7, \"verdict\": \"Strong|Good|Needs Revision|Weak\", \"covered_terms\": [\"...\"], \"missing_terms\": [\"...\"], \"feedback\": \"...\", \"model_answer\": \"...\"}}"),
            ("human", "Question: {question}\nExpected Key Points: {kp}\nReference Notes:\n{ctx}\n\nStudent Answer:\n{ans}")
        ])
        data = self._invoke_json(prompt, {"question": question, "kp": kp_str, "ctx": ref_ctx[:4000], "ans": student_answer[:2000]})
        data["score"] = max(0, min(10, int(round(float(data.get("score", 5))))))
        data["topic"] = topic
        return data

    # -------- 6. Multi-Agent Debate / Peer-Review Mode (Streaming) --------
    def run_debate_stream(
        self,
        query: str,
        source_filter: Optional[str] = None,
        category_filter: Optional[str] = None,
    ) -> Generator[Dict[str, Any], None, None]:
        t0 = time.perf_counter()
        items = VectorStoreManager.hybrid_search(
            query,
            provider_cfg=self.provider_cfg,
            k=4,
            category_filter=category_filter,
            source_filter=source_filter,
        )
        citations = [_make_citation(it, "document") for it in items]
        context_str = "\n\n---\n\n".join(
            [f"[{i+1}] {it['source']} (Page {it['page']})\n{it['content']}" for i, it in enumerate(items)]
        ) or "No matching local document chunks found — rely carefully on core concepts."

        # Agent 1: Draft Student Agent
        yield {"event": "agent_start", "data": {"agent": "draft", "label": "Draft Agent", "role": "Writes initial answer from your documents"}}
        p1 = ChatPromptTemplate.from_messages([
            ("system", "You are the DRAFT STUDENT AGENT. Write a solid first-draft exam answer using the provided context. Cite [1], [2] where applicable."),
            ("human", "Context:\n{context}\n\nQuestion: {query}")
        ])
        draft_ans = self._invoke_text_with_fallback(p1, {"context": context_str[:5500], "query": query})
        yield {"event": "agent_done", "data": {"agent": "draft", "label": "Draft Agent", "content": draft_ans}}

        # Agent 2: Strict Examiner Critic
        yield {"event": "agent_start", "data": {"agent": "critic", "label": "Strict Examiner", "role": "Finds missing definitions, weak logic, & lost marks"}}
        p2 = ChatPromptTemplate.from_messages([
            ("system",
             "You are the STRICT EXAMINER CRITIC. Review the Draft Answer against the Reference Context.\n"
             "List 3–5 specific flaws, missing definitions/keywords, unsupported claims, or structure gaps that would lose marks in a university exam."),
            ("human", "Reference Context:\n{context}\n\nQuestion: {query}\n\nDraft Answer:\n{draft}")
        ])
        critique = self._invoke_text_with_fallback(p2, {"context": context_str[:5000], "query": query, "draft": draft_ans[:2500]})
        yield {"event": "agent_done", "data": {"agent": "critic", "label": "Strict Examiner", "content": critique}}

        # Agent 3: Final Synthesizer
        yield {"event": "agent_start", "data": {"agent": "synthesizer", "label": "Final Synthesizer", "role": "Produces polished full-marks exam answer"}}
        p3 = ChatPromptTemplate.from_messages([
            ("system",
             "You are the FINAL SYNTHESIZER AGENT. Combine the Draft Answer and Strict Examiner Critique into one clear, structured, full-marks university exam answer grounded strictly in the Reference Context. Use Markdown headings/bullets."),
            ("human", "Reference Context:\n{context}\n\nQuestion: {query}\n\nDraft:\n{draft}\n\nExaminer Critique:\n{critique}")
        ])
        final_ans = self._invoke_text_with_fallback(p3, {"context": context_str[:5000], "query": query, "draft": draft_ans[:2200], "critique": critique[:1800]})
        latency_ms = int((time.perf_counter() - t0) * 1000)
        yield {"event": "agent_done", "data": {"agent": "synthesizer", "label": "Final Synthesizer", "content": final_ans}}
        yield {"event": "result", "data": {
            "query": query,
            "draft": draft_ans,
            "critique": critique,
            "final": final_ans,
            "citations": citations,
            "latency_ms": latency_ms,
        }}

    def _invoke_text_with_fallback(self, prompt: ChatPromptTemplate, params: Dict[str, Any]) -> str:
        for attempt in range(3):
            try:
                return (prompt | self.llm).invoke(params).content
            except Exception as e:
                if attempt < 2 and self._is_retryable_model_error(e) and self._try_switch_to_available_model():
                    continue
                raise
        return ""

    # -------- 7. Handwritten Answer-Sheet Grader (Vision AI) --------
    def grade_answer_sheet(
        self,
        image_bytes: bytes,
        mime_type: str,
        question: str,
        max_marks: int = 10,
        source_filter: Optional[str] = None,
    ) -> Dict[str, Any]:
        from langchain_core.messages import HumanMessage

        b64 = base64.b64encode(image_bytes).decode("ascii")
        vision_msg = HumanMessage(content=[
            {"type": "text", "text": "Transcribe ALL handwritten or printed text in this student answer sheet image accurately. Include equations/diagrams described briefly in brackets. Output plain text only."},
            {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64}"}},
        ])

        transcription = ""
        for attempt in range(3):
            try:
                transcription = (self.llm.invoke([vision_msg]).content or "").strip()
                break
            except Exception as e:
                if attempt < 2 and self._is_retryable_model_error(e) and self._try_switch_to_available_model():
                    continue
                raise

        if not transcription:
            raise ValueError("Could not read text from the uploaded answer sheet image. Try a clearer, well-lit photo.")

        items = VectorStoreManager.hybrid_search(
            question or transcription[:180],
            provider_cfg=self.provider_cfg,
            k=3,
            source_filter=source_filter if source_filter and source_filter != "ALL" else None,
        )
        ref_ctx = "\n\n".join([f"[{i['source']} p.{i['page']}] {i['content'][:1000]}" for i in items]) or "Evaluate against standard academic criteria."

        prompt = ChatPromptTemplate.from_messages([
            ("system",
             "You are a university examiner grading a student's handwritten answer sheet out of {max_marks} marks.\n"
             "Compare strictly against the Reference Notes.\n"
             "Respond ONLY with valid JSON:\n"
             "{{\"marks_awarded\": 7, \"max_marks\": {max_marks}, \"grade\": \"A|B|C|D|F\", \"strengths\": [\"...\"], \"missing_points\": [\"...\"], \"feedback\": \"...\", \"improved_answer\": \"full-marks model rewrite\"}}"),
            ("human", "Question: {question}\n\nReference Notes:\n{ctx}\n\nTranscribed Student Answer:\n{student}")
        ])
        data = self._invoke_json(prompt, {
            "max_marks": max_marks,
            "question": question or "Evaluate this written answer.",
            "ctx": ref_ctx[:4500],
            "student": transcription[:3000],
        })
        data["transcription"] = transcription
        data["max_marks"] = max_marks
        data["marks_awarded"] = max(0, min(max_marks, round(float(data.get("marks_awarded", 0)), 1)))
        data["citations"] = [_make_citation(it, "document") for it in items]
        return data

    # -------- 8. NotebookLM-Style Audio Podcast Script Generator --------
    def generate_podcast_script(
        self,
        source_filter: Optional[str] = None,
        category_filter: Optional[str] = None,
    ) -> Dict[str, Any]:
        sources = [source_filter] if source_filter and source_filter != "ALL" else None
        context_str, target_docs = self._collect_context(sources=sources, category_filter=category_filter, max_chars=8500)

        prompt = ChatPromptTemplate.from_messages([
            ("system",
             "You are producing a lively 2-minute college revision podcast script (NotebookLM style) based strictly on the provided notes.\n"
             "Two hosts:\n"
             "- 'Maya': curious student host asking sharp exam-focused questions & reactions.\n"
             "- 'Prof. Arjun': friendly expert mentor breaking down concepts with analogies and exam tips.\n"
             "Write 12 to 16 natural, short, punchy dialogue turns (1-3 sentences each).\n"
             "Respond ONLY with valid JSON:\n"
             "{{\"title\": \"Episode Title\", \"duration_est\": \"2 min\", \"lines\": [{{\"speaker\": \"Maya\"|\"Prof. Arjun\", \"text\": \"...\"}}]}}"),
            ("human", "Study Material:\n{context}")
        ])
        data = self._invoke_json(prompt, {"context": context_str})
        data["sources"] = target_docs
        return data

    # -------- 9. Printable 1-Page Exam Cheat-Sheet Generator --------
    def generate_cheat_sheet(
        self,
        source_filter: Optional[str] = None,
        category_filter: Optional[str] = None,
    ) -> Dict[str, Any]:
        sources = [source_filter] if source_filter and source_filter != "ALL" else None
        context_str, target_docs = self._collect_context(sources=sources, category_filter=category_filter, max_chars=9500)

        prompt = ChatPromptTemplate.from_messages([
            ("system",
             "Create a crisp, high-density 1-page printable EXAM CHEAT SHEET strictly from the provided notes.\n"
             "Respond ONLY with valid JSON:\n"
             "{{\"title\": \"Cheat Sheet Title\", \"definitions\": [{{\"term\": \"...\", \"def\": \"1-line exam definition\"}}], "
             "\"key_points\": [\"...\"], \"comparisons\": [{{\"topic\": \"A vs B\", \"point\": \"key difference\"}}], "
             "\"mnemonics\": [\"memory trick\"], \"top_questions\": [\"likely exam Q\"]}}"),
            ("human", "Study Material:\n{context}")
        ])
        data = self._invoke_json(prompt, {"context": context_str})
        data["sources"] = target_docs
        return data

    # -------- 10. Benchmark Lab (Automated Naive RAG vs Agentic CRAG Report) --------
    def run_benchmark(
        self,
        source_filter: Optional[str] = None,
        custom_questions: Optional[List[str]] = None,
        num_questions: int = 4,
    ) -> Dict[str, Any]:
        num_questions = max(2, min(5, int(num_questions or 4)))
        sources = [source_filter] if source_filter and source_filter != "ALL" else None

        if custom_questions and len([q for q in custom_questions if q.strip()]) >= 2:
            questions = [q.strip() for q in custom_questions if q.strip()][:5]
            target_docs = sources or VectorStoreManager.get_indexed_files()
        else:
            context_str, target_docs = self._collect_context(sources=sources, max_chars=6500)
            q_prompt = ChatPromptTemplate.from_messages([
                ("system",
                 "Generate {n} diverse college test questions strictly covering the provided notes (mix factual, conceptual, and 1 tricky question that may benefit from outside/web context).\n"
                 "Respond ONLY with valid JSON: {{\"questions\": [\"...\"]}}"),
                ("human", "Notes:\n{context}")
            ])
            q_data = self._invoke_json(q_prompt, {"n": num_questions, "context": context_str})
            questions = (q_data.get("questions") or [])[:num_questions]

        if not questions:
            raise ValueError("Could not generate benchmark questions.")

        rows: List[Dict[str, Any]] = []
        web_fallbacks = 0
        for q in questions:
            naive = self.execute_naive(q, source_filter=source_filter)
            agentic = self.execute(q, source_filter=source_filter)
            if agentic.get("route") == "WEB_SEARCH":
                web_fallbacks += 1
            rows.append({
                "question": q,
                "agentic_route": agentic.get("route"),
                "naive_f": round(float(naive["metrics"]["faithfulness"]), 2),
                "naive_r": round(float(naive["metrics"]["relevance"]), 2),
                "naive_ms": naive.get("latency_ms", 0),
                "agentic_f": round(float(agentic["metrics"]["faithfulness"]), 2),
                "agentic_r": round(float(agentic["metrics"]["relevance"]), 2),
                "agentic_ms": agentic.get("latency_ms", 0),
            })

        n = len(rows)
        summary = {
            "total_questions": n,
            "naive_avg_f": round(sum(r["naive_f"] for r in rows) / n, 3),
            "naive_avg_r": round(sum(r["naive_r"] for r in rows) / n, 3),
            "naive_avg_s": round(sum(r["naive_ms"] for r in rows) / n / 1000, 2),
            "agentic_avg_f": round(sum(r["agentic_f"] for r in rows) / n, 3),
            "agentic_avg_r": round(sum(r["agentic_r"] for r in rows) / n, 3),
            "agentic_avg_s": round(sum(r["agentic_ms"] for r in rows) / n / 1000, 2),
            "fallback_rate_pct": round((web_fallbacks / n) * 100, 1),
        }
        return {"summary": summary, "rows": rows, "sources": target_docs}
