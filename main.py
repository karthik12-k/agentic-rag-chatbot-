import os
import json
import shutil
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Optional, List, Dict, Any
from fastapi import FastAPI, UploadFile, File, Form, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from config import (
    settings,
    init_directories,
    resolve_provider_config,
    PROVIDER_PRESETS,
    DEFAULT_CATEGORIES,
)
from agent import VectorStoreManager, AgenticRAGWorkflow, sanitize_filename

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize folder structures
init_directories()

app = FastAPI(
    title="College Agentic RAG System API",
    description="Agentic CRAG chatbot with Hybrid Search, Streaming Traces, Multi-Provider LLMs, Naive vs Agentic Compare Mode, and Study Mode."
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    query: str
    history: Optional[List[Dict[str, str]]] = None
    category: Optional[str] = "ALL"
    source: Optional[str] = "ALL"
    compare: Optional[bool] = False
    privacy_mode: Optional[bool] = False


class StudyRequest(BaseModel):
    mode: str = "quiz"  # quiz | flashcards | study_plan
    source: Optional[str] = "ALL"
    category: Optional[str] = "ALL"
    count: int = 5


class VerifyRequest(BaseModel):
    answer: str
    citations: List[Dict[str, Any]] = []


class GraphRequest(BaseModel):
    source: Optional[str] = "ALL"
    category: Optional[str] = "ALL"


class PapersAnalysisRequest(BaseModel):
    sources: Optional[List[str]] = None
    category: Optional[str] = "ALL"


class GapAnalysisRequest(BaseModel):
    syllabus_source: str
    notes_sources: Optional[List[str]] = None


class VivaQuestionRequest(BaseModel):
    source: Optional[str] = "ALL"
    asked_questions: Optional[List[str]] = None
    weak_topics: Optional[List[str]] = None
    difficulty: str = "medium"


class VivaGradeRequest(BaseModel):
    question: str
    student_answer: str
    key_points: Optional[List[str]] = None
    topic: str = ""
    source: Optional[str] = "ALL"


class UrlIngestRequest(BaseModel):
    url: str
    category: str = "Notes"


class DebateRequest(BaseModel):
    query: str
    source: Optional[str] = "ALL"
    category: Optional[str] = "ALL"


class PodcastRequest(BaseModel):
    source: Optional[str] = "ALL"
    category: Optional[str] = "ALL"


class CheatSheetRequest(BaseModel):
    source: Optional[str] = "ALL"
    category: Optional[str] = "ALL"


class BenchmarkRequest(BaseModel):
    source: Optional[str] = "ALL"
    custom_questions: Optional[List[str]] = None
    num_questions: int = 4


def _get_provider_from_headers(
    x_provider: Optional[str] = None,
    x_api_key: Optional[str] = None,
    x_openai_api_key: Optional[str] = None,
    x_model: Optional[str] = None,
    x_base_url: Optional[str] = None,
) -> Dict[str, Any]:
    return resolve_provider_config(
        provider=x_provider,
        api_key=x_api_key or x_openai_api_key,
        model=x_model,
        base_url=x_base_url,
    )


def _ensure_api_key(provider_cfg: Dict[str, Any]) -> None:
    if provider_cfg.get("requires_key") and not provider_cfg.get("api_key"):
        raise HTTPException(
            status_code=400,
            detail=f"{provider_cfg.get('label')} API Key is missing. Configure it in System Configuration (or switch to Ollama local)."
        )


@app.post("/api/chat")
async def chat_endpoint(
    request: ChatRequest,
    x_provider: Optional[str] = Header(None),
    x_api_key: Optional[str] = Header(None),
    x_openai_api_key: Optional[str] = Header(None),
    x_tavily_api_key: Optional[str] = Header(None),
    x_model: Optional[str] = Header(None),
    x_base_url: Optional[str] = Header(None),
):
    provider_cfg = _get_provider_from_headers(x_provider, x_api_key, x_openai_api_key, x_model, x_base_url)
    _ensure_api_key(provider_cfg)
    tavily_key = x_tavily_api_key or settings.TAVILY_API_KEY

    try:
        workflow = AgenticRAGWorkflow(tavily_api_key=tavily_key, provider_cfg=provider_cfg)
        agentic_res = workflow.execute(
            request.query,
            history=request.history,
            category_filter=request.category,
            source_filter=request.source,
            privacy_mode=bool(request.privacy_mode),
        )
        if request.compare:
            naive_res = workflow.execute_naive(
                request.query,
                category_filter=request.category,
                source_filter=request.source,
            )
            agentic_res["naive_comparison"] = naive_res
        return agentic_res
    except Exception as e:
        logger.error(f"Error in chat execution: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/chat/stream")
async def chat_stream_endpoint(
    request: ChatRequest,
    x_provider: Optional[str] = Header(None),
    x_api_key: Optional[str] = Header(None),
    x_openai_api_key: Optional[str] = Header(None),
    x_tavily_api_key: Optional[str] = Header(None),
    x_model: Optional[str] = Header(None),
    x_base_url: Optional[str] = Header(None),
):
    provider_cfg = _get_provider_from_headers(x_provider, x_api_key, x_openai_api_key, x_model, x_base_url)
    _ensure_api_key(provider_cfg)
    tavily_key = x_tavily_api_key or settings.TAVILY_API_KEY

    def event_generator():
        try:
            workflow = AgenticRAGWorkflow(tavily_api_key=tavily_key, provider_cfg=provider_cfg)
            final_result = None
            naive_future = None
            executor = ThreadPoolExecutor(max_workers=1) if request.compare else None
            try:
                if executor is not None:
                    naive_workflow = AgenticRAGWorkflow(tavily_api_key=tavily_key, provider_cfg=provider_cfg)
                    naive_future = executor.submit(
                        naive_workflow.execute_naive,
                        request.query,
                        request.category,
                        request.source,
                    )

                for event in workflow.execute_stream(
                    request.query,
                    history=request.history,
                    category_filter=request.category,
                    source_filter=request.source,
                    privacy_mode=bool(request.privacy_mode),
                ):
                    if event["event"] == "result":
                        final_result = event["data"]
                    else:
                        yield f"event: {event['event']}\ndata: {json.dumps(event['data'])}\n\n"

                if naive_future is not None and final_result is not None:
                    final_result["naive_comparison"] = naive_future.result()

                yield f"event: result\ndata: {json.dumps(final_result)}\n\n"
            finally:
                if executor is not None:
                    executor.shutdown(wait=False)
        except Exception as e:
            logger.error(f"Error in streaming chat: {e}", exc_info=True)
            yield f"event: error\ndata: {json.dumps({'detail': str(e)})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/upload")
async def upload_file(
    file: UploadFile = File(...),
    category: str = Form("General"),
    enable_ocr: bool = Form(False),
    x_provider: Optional[str] = Header(None),
    x_api_key: Optional[str] = Header(None),
    x_openai_api_key: Optional[str] = Header(None),
    x_model: Optional[str] = Header(None),
    x_base_url: Optional[str] = Header(None),
):
    provider_cfg = _get_provider_from_headers(x_provider, x_api_key, x_openai_api_key, x_model, x_base_url)

    try:
        safe_name = sanitize_filename(file.filename)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))

    ext = os.path.splitext(safe_name)[1].lower()
    if ext not in [".pdf", ".txt", ".md"]:
        raise HTTPException(status_code=400, detail="Only PDF, TXT, or MD files are supported.")

    file_path = os.path.join(settings.DATA_DIR, safe_name)

    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        cat = (category or "General").strip() or "General"
        info = VectorStoreManager.ingest_file(
            file_path,
            provider_cfg=provider_cfg,
            category=cat,
            enable_ocr=bool(enable_ocr),
        )
        return info
    except ValueError as ve:
        if os.path.exists(file_path):
            os.remove(file_path)
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        logger.error(f"Error uploading and indexing file {safe_name}: {e}", exc_info=True)
        if os.path.exists(file_path):
            os.remove(file_path)
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/api/documents/{filename}")
async def delete_document(
    filename: str,
    x_provider: Optional[str] = Header(None),
    x_api_key: Optional[str] = Header(None),
    x_openai_api_key: Optional[str] = Header(None),
    x_model: Optional[str] = Header(None),
    x_base_url: Optional[str] = Header(None),
):
    provider_cfg = _get_provider_from_headers(x_provider, x_api_key, x_openai_api_key, x_model, x_base_url)
    try:
        existed = VectorStoreManager.delete_document(filename, provider_cfg=provider_cfg)
        if not existed:
            raise HTTPException(status_code=404, detail="Document not found.")
        return {"deleted": filename, "message": f"Deleted {filename} from storage and vector index."}
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error deleting document {filename}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/documents/{filename}/chunks")
async def preview_document_chunks(filename: str, limit: int = 40):
    try:
        chunks = VectorStoreManager.get_document_chunks(filename, limit=max(1, min(100, limit)))
        return {"filename": sanitize_filename(filename), "count": len(chunks), "chunks": chunks}
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        logger.error(f"Error previewing chunks for {filename}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/study")
async def study_endpoint(
    request: StudyRequest,
    x_provider: Optional[str] = Header(None),
    x_api_key: Optional[str] = Header(None),
    x_openai_api_key: Optional[str] = Header(None),
    x_model: Optional[str] = Header(None),
    x_base_url: Optional[str] = Header(None),
):
    provider_cfg = _get_provider_from_headers(x_provider, x_api_key, x_openai_api_key, x_model, x_base_url)
    _ensure_api_key(provider_cfg)
    try:
        workflow = AgenticRAGWorkflow(provider_cfg=provider_cfg)
        return workflow.generate_study_material(
            mode=request.mode,
            source_filter=request.source,
            category_filter=request.category,
            count=request.count,
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        logger.error(f"Error generating study material: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/verify")
async def verify_endpoint(
    request: VerifyRequest,
    x_provider: Optional[str] = Header(None),
    x_api_key: Optional[str] = Header(None),
    x_openai_api_key: Optional[str] = Header(None),
    x_model: Optional[str] = Header(None),
    x_base_url: Optional[str] = Header(None),
):
    provider_cfg = _get_provider_from_headers(x_provider, x_api_key, x_openai_api_key, x_model, x_base_url)
    _ensure_api_key(provider_cfg)
    try:
        workflow = AgenticRAGWorkflow(provider_cfg=provider_cfg)
        return workflow.verify_claims(request.answer, request.citations)
    except Exception as e:
        logger.error(f"Error verifying claims: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/graph")
async def graph_endpoint(
    request: GraphRequest,
    x_provider: Optional[str] = Header(None),
    x_api_key: Optional[str] = Header(None),
    x_openai_api_key: Optional[str] = Header(None),
    x_model: Optional[str] = Header(None),
    x_base_url: Optional[str] = Header(None),
):
    provider_cfg = _get_provider_from_headers(x_provider, x_api_key, x_openai_api_key, x_model, x_base_url)
    _ensure_api_key(provider_cfg)
    try:
        workflow = AgenticRAGWorkflow(provider_cfg=provider_cfg)
        return workflow.build_knowledge_graph(source_filter=request.source, category_filter=request.category)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        logger.error(f"Error building knowledge graph: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/analyze/papers")
async def analyze_papers_endpoint(
    request: PapersAnalysisRequest,
    x_provider: Optional[str] = Header(None),
    x_api_key: Optional[str] = Header(None),
    x_openai_api_key: Optional[str] = Header(None),
    x_model: Optional[str] = Header(None),
    x_base_url: Optional[str] = Header(None),
):
    provider_cfg = _get_provider_from_headers(x_provider, x_api_key, x_openai_api_key, x_model, x_base_url)
    _ensure_api_key(provider_cfg)
    try:
        workflow = AgenticRAGWorkflow(provider_cfg=provider_cfg)
        return workflow.analyze_question_papers(sources=request.sources, category_filter=request.category)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        logger.error(f"Error analyzing papers: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/analyze/gap")
async def analyze_gap_endpoint(
    request: GapAnalysisRequest,
    x_provider: Optional[str] = Header(None),
    x_api_key: Optional[str] = Header(None),
    x_openai_api_key: Optional[str] = Header(None),
    x_model: Optional[str] = Header(None),
    x_base_url: Optional[str] = Header(None),
):
    provider_cfg = _get_provider_from_headers(x_provider, x_api_key, x_openai_api_key, x_model, x_base_url)
    _ensure_api_key(provider_cfg)
    try:
        workflow = AgenticRAGWorkflow(provider_cfg=provider_cfg)
        return workflow.find_syllabus_gaps(request.syllabus_source, notes_sources=request.notes_sources)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        logger.error(f"Error analyzing syllabus gaps: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/viva/question")
async def viva_question_endpoint(
    request: VivaQuestionRequest,
    x_provider: Optional[str] = Header(None),
    x_api_key: Optional[str] = Header(None),
    x_openai_api_key: Optional[str] = Header(None),
    x_model: Optional[str] = Header(None),
    x_base_url: Optional[str] = Header(None),
):
    provider_cfg = _get_provider_from_headers(x_provider, x_api_key, x_openai_api_key, x_model, x_base_url)
    _ensure_api_key(provider_cfg)
    try:
        workflow = AgenticRAGWorkflow(provider_cfg=provider_cfg)
        return workflow.generate_viva_question(
            source_filter=request.source,
            asked_questions=request.asked_questions,
            weak_topics=request.weak_topics,
            difficulty=request.difficulty,
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        logger.error(f"Error generating viva question: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/viva/grade")
async def viva_grade_endpoint(
    request: VivaGradeRequest,
    x_provider: Optional[str] = Header(None),
    x_api_key: Optional[str] = Header(None),
    x_openai_api_key: Optional[str] = Header(None),
    x_model: Optional[str] = Header(None),
    x_base_url: Optional[str] = Header(None),
):
    provider_cfg = _get_provider_from_headers(x_provider, x_api_key, x_openai_api_key, x_model, x_base_url)
    _ensure_api_key(provider_cfg)
    try:
        workflow = AgenticRAGWorkflow(provider_cfg=provider_cfg)
        return workflow.grade_viva_answer(
            question=request.question,
            student_answer=request.student_answer,
            key_points=request.key_points,
            topic=request.topic,
            source_filter=request.source,
        )
    except Exception as e:
        logger.error(f"Error grading viva answer: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/ingest/url")
async def ingest_url_endpoint(
    request: UrlIngestRequest,
    x_provider: Optional[str] = Header(None),
    x_api_key: Optional[str] = Header(None),
    x_openai_api_key: Optional[str] = Header(None),
    x_model: Optional[str] = Header(None),
    x_base_url: Optional[str] = Header(None),
):
    provider_cfg = _get_provider_from_headers(x_provider, x_api_key, x_openai_api_key, x_model, x_base_url)
    try:
        return VectorStoreManager.ingest_url(
            url=request.url,
            category=request.category,
            provider_cfg=provider_cfg,
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        logger.error(f"Error ingesting URL {request.url}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/debate/stream")
async def debate_stream_endpoint(
    request: DebateRequest,
    x_provider: Optional[str] = Header(None),
    x_api_key: Optional[str] = Header(None),
    x_openai_api_key: Optional[str] = Header(None),
    x_model: Optional[str] = Header(None),
    x_base_url: Optional[str] = Header(None),
):
    provider_cfg = _get_provider_from_headers(x_provider, x_api_key, x_openai_api_key, x_model, x_base_url)
    _ensure_api_key(provider_cfg)

    def gen():
        try:
            wf = AgenticRAGWorkflow(provider_cfg=provider_cfg)
            for ev in wf.run_debate_stream(
                request.query,
                source_filter=request.source,
                category_filter=request.category,
            ):
                yield f"event: {ev['event']}\ndata: {json.dumps(ev['data'])}\n\n"
        except Exception as e:
            logger.error(f"Error in debate stream: {e}", exc_info=True)
            yield f"event: error\ndata: {json.dumps({'detail': str(e)})}\n\n"

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
    )


@app.post("/api/grade/sheet")
async def grade_sheet_endpoint(
    file: UploadFile = File(...),
    question: str = Form(""),
    max_marks: int = Form(10),
    source: str = Form("ALL"),
    x_provider: Optional[str] = Header(None),
    x_api_key: Optional[str] = Header(None),
    x_openai_api_key: Optional[str] = Header(None),
    x_model: Optional[str] = Header(None),
    x_base_url: Optional[str] = Header(None),
):
    provider_cfg = _get_provider_from_headers(x_provider, x_api_key, x_openai_api_key, x_model, x_base_url)
    _ensure_api_key(provider_cfg)
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in [".png", ".jpg", ".jpeg", ".webp"]:
        raise HTTPException(status_code=400, detail="Please upload an image file (.png, .jpg, .jpeg, or .webp).")
    mime = "image/jpeg" if ext in (".jpg", ".jpeg") else ("image/webp" if ext == ".webp" else "image/png")
    img_bytes = await file.read()
    try:
        wf = AgenticRAGWorkflow(provider_cfg=provider_cfg)
        return wf.grade_answer_sheet(
            image_bytes=img_bytes,
            mime_type=mime,
            question=question,
            max_marks=max(1, min(100, int(max_marks))),
            source_filter=source,
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        logger.error(f"Error grading answer sheet: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/podcast")
async def podcast_endpoint(
    request: PodcastRequest,
    x_provider: Optional[str] = Header(None),
    x_api_key: Optional[str] = Header(None),
    x_openai_api_key: Optional[str] = Header(None),
    x_model: Optional[str] = Header(None),
    x_base_url: Optional[str] = Header(None),
):
    provider_cfg = _get_provider_from_headers(x_provider, x_api_key, x_openai_api_key, x_model, x_base_url)
    _ensure_api_key(provider_cfg)
    try:
        wf = AgenticRAGWorkflow(provider_cfg=provider_cfg)
        return wf.generate_podcast_script(source_filter=request.source, category_filter=request.category)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        logger.error(f"Error generating podcast: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/cheatsheet")
async def cheatsheet_endpoint(
    request: CheatSheetRequest,
    x_provider: Optional[str] = Header(None),
    x_api_key: Optional[str] = Header(None),
    x_openai_api_key: Optional[str] = Header(None),
    x_model: Optional[str] = Header(None),
    x_base_url: Optional[str] = Header(None),
):
    provider_cfg = _get_provider_from_headers(x_provider, x_api_key, x_openai_api_key, x_model, x_base_url)
    _ensure_api_key(provider_cfg)
    try:
        wf = AgenticRAGWorkflow(provider_cfg=provider_cfg)
        return wf.generate_cheat_sheet(source_filter=request.source, category_filter=request.category)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        logger.error(f"Error generating cheat sheet: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/benchmark")
async def benchmark_endpoint(
    request: BenchmarkRequest,
    x_provider: Optional[str] = Header(None),
    x_api_key: Optional[str] = Header(None),
    x_openai_api_key: Optional[str] = Header(None),
    x_model: Optional[str] = Header(None),
    x_base_url: Optional[str] = Header(None),
):
    provider_cfg = _get_provider_from_headers(x_provider, x_api_key, x_openai_api_key, x_model, x_base_url)
    _ensure_api_key(provider_cfg)
    try:
        wf = AgenticRAGWorkflow(provider_cfg=provider_cfg)
        return wf.run_benchmark(
            source_filter=request.source,
            custom_questions=request.custom_questions,
            num_questions=request.num_questions,
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        logger.error(f"Error running benchmark: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/status")
async def system_status(
    x_provider: Optional[str] = Header(None),
    x_api_key: Optional[str] = Header(None),
    x_openai_api_key: Optional[str] = Header(None),
    x_model: Optional[str] = Header(None),
    x_base_url: Optional[str] = Header(None),
):
    provider_cfg = _get_provider_from_headers(x_provider, x_api_key, x_openai_api_key, x_model, x_base_url)
    docs = VectorStoreManager.get_indexed_documents()
    configured = (not provider_cfg.get("requires_key")) or bool(provider_cfg.get("api_key"))
    return {
        "api_configured": configured,
        "provider": provider_cfg.get("provider"),
        "provider_label": provider_cfg.get("label"),
        "model": provider_cfg.get("model"),
        "providers": {
            k: {
                "label": v["label"],
                "default_model": v["default_model"],
                "base_url": v["base_url"],
                "requires_key": v["requires_key"],
                "supports_embeddings": v["supports_embeddings"],
                "placeholder": v["placeholder"],
                "help": v["help"],
            }
            for k, v in PROVIDER_PRESETS.items()
        },
        "categories": DEFAULT_CATEGORIES,
        "indexed_files": [d["filename"] for d in docs],
        "documents": docs,
        "directories": {
            "data_dir": str(settings.DATA_DIR),
            "db_dir": str(settings.DB_DIR),
        },
    }


# Serve Frontend static assets
static_dir = os.path.join(os.path.dirname(__file__), "static")
os.makedirs(static_dir, exist_ok=True)


@app.get("/")
async def serve_index():
    index_path = os.path.join(static_dir, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "Server is running, but static/index.html was not found."}


app.mount("/", StaticFiles(directory=static_dir), name="static")

if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", "8000"))
    host = "0.0.0.0" if os.getenv("PORT") else "127.0.0.1"
    uvicorn.run("main:app", host=host, port=port, reload=(not bool(os.getenv("PORT"))))
