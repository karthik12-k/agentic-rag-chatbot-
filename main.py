import os
import shutil
import logging
from fastapi import FastAPI, UploadFile, File, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional

from config import settings, init_directories
from agent import VectorStoreManager, AgenticRAGWorkflow

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize folder structures
init_directories()

app = FastAPI(
    title="Agentic RAG System API",
    description="Backend API for local Vector Database, Query Routing, Self-Grading and Web Search Fallback RAG."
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

@app.post("/api/chat")
async def chat_endpoint(
    request: ChatRequest,
    x_openai_api_key: Optional[str] = Header(None),
    x_tavily_api_key: Optional[str] = Header(None)
):
    # Resolve API Key: check header first, then env
    openai_key = x_openai_api_key or settings.OPENAI_API_KEY
    tavily_key = x_tavily_api_key or settings.TAVILY_API_KEY
    
    if not openai_key:
        raise HTTPException(
            status_code=400,
            detail="OpenAI API Key is missing. Please configure it in your Settings panel."
        )
        
    try:
        workflow = AgenticRAGWorkflow(openai_api_key=openai_key, tavily_api_key=tavily_key)
        res = workflow.execute(request.query)
        return res
    except Exception as e:
        logger.error(f"Error in chat execution: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/upload")
async def upload_file(
    file: UploadFile = File(...),
    x_openai_api_key: Optional[str] = Header(None)
):
    openai_key = x_openai_api_key or settings.OPENAI_API_KEY
    if not openai_key:
        raise HTTPException(
            status_code=400,
            detail="OpenAI API Key is required to index and embed documents."
        )

    # Validate file extension
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in [".pdf", ".txt", ".md"]:
        raise HTTPException(status_code=400, detail="Only PDF, TXT, or MD files are supported.")

    file_path = os.path.join(settings.DATA_DIR, file.filename)
    
    try:
        # Save file locally
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        # Ingest file into vector database
        msg = VectorStoreManager.ingest_file(file_path, openai_key)
        return {"filename": file.filename, "message": msg}
        
    except Exception as e:
        logger.error(f"Error uploading and indexing file {file.filename}: {e}", exc_info=True)
        # Clean up file on failure
        if os.path.exists(file_path):
            os.remove(file_path)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/status")
async def system_status(x_openai_api_key: Optional[str] = Header(None)):
    openai_key = x_openai_api_key or settings.OPENAI_API_KEY
    indexed_files = VectorStoreManager.get_indexed_files()
    return {
        "api_configured": openai_key is not None,
        "indexed_files": indexed_files,
        "directories": {
            "data_dir": str(settings.DATA_DIR),
            "db_dir": str(settings.DB_DIR)
        }
    }

# Serve Frontend static assets
# Ensure static folder exists
os.makedirs(os.path.join(os.path.dirname(__file__), "static"), exist_ok=True)

@app.get("/")
async def serve_index():
    index_path = os.path.join(os.path.dirname(__file__), "static", "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "Server is running, but static/index.html was not found. Please upload the static assets."}

# Mount static folder
app.mount("/", StaticFiles(directory=os.path.join(os.path.dirname(__file__), "static")), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
