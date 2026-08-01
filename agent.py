import os
import json
import logging
from typing import List, Dict, Any, Tuple
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_community.utilities import DuckDuckGoSearchAPIWrapper
from config import settings

logger = logging.getLogger(__name__)

class VectorStoreManager:
    """Manages document ingestion and retrieval using a local Chroma database."""
    
    @staticmethod
    def get_vectorstore(api_key: str) -> Chroma:
        embeddings = OpenAIEmbeddings(
            openai_api_key=api_key,
            model=settings.EMBEDDING_MODEL
        )
        return Chroma(
            collection_name=settings.CHROMA_COLLECTION_NAME,
            embedding_function=embeddings,
            persist_directory=str(settings.DB_DIR)
        )

    @classmethod
    def ingest_file(cls, file_path: str, api_key: str) -> str:
        """Load, chunk, and embed a file into ChromaDB."""
        # 1. Load document
        ext = os.path.splitext(file_path)[1].lower()
        if ext == ".pdf":
            loader = PyPDFLoader(file_path)
        elif ext in [".txt", ".md"]:
            loader = TextLoader(file_path, encoding="utf-8")
        else:
            raise ValueError(f"Unsupported file type: {ext}")
            
        docs = loader.load()
        
        # 2. Chunk document
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        splits = text_splitter.split_documents(docs)
        
        # Add metadata source
        filename = os.path.basename(file_path)
        for split in splits:
            split.metadata["source"] = filename
            
        # 3. Store in Chroma
        vectorstore = cls.get_vectorstore(api_key)
        vectorstore.add_documents(splits)
        vectorstore.persist()
        
        return f"Ingested {len(splits)} chunks from {filename} successfully."

    @classmethod
    def get_indexed_files(cls) -> List[str]:
        """Fetch unique document filenames that have been indexed."""
        # We can query chroma collection metadata or read keys
        # For a simple, reliable solution, we list files in the upload data directory
        if not os.path.exists(settings.DATA_DIR):
            return []
        return [f for f in os.listdir(settings.DATA_DIR) if os.path.isfile(os.path.join(settings.DATA_DIR, f))]


class AgenticRAGWorkflow:
    """Implements the routing, retrieval, grading, generation, and evaluation pipeline."""
    
    def __init__(self, openai_api_key: str, tavily_api_key: str | None = None):
        self.openai_api_key = openai_api_key
        self.tavily_api_key = tavily_api_key
        self.llm = ChatOpenAI(
            openai_api_key=openai_api_key,
            model=settings.LLM_MODEL,
            temperature=0
        )
        self.parser = JsonOutputParser()

    def route_query(self, query: str) -> Dict[str, Any]:
        """Determine if query should go to VectorDB, Web Search, or Direct Answer."""
        prompt = ChatPromptTemplate.from_messages([
            ("system", 
             "You are an expert router. Analyze the user query and classify it into one of three routes:\n"
             "1. 'VEC_DB': The query asks about specific uploaded files, company documents, manuals, or specific knowledge that would be in local documents.\n"
             "2. 'WEB_SEARCH': The query requires current information, coding solutions, real-world news, or general world knowledge outside of specific local documentation.\n"
             "3. 'DIRECT_CHAT': The query is a greeting, appreciation, general conversation, or general prompt that requires no documentation or search.\n\n"
             "Your response must be a valid JSON with keys: 'route' (string: VEC_DB, WEB_SEARCH, or DIRECT_CHAT) and 'reasoning' (string explaining the decision). Output ONLY valid JSON."),
            ("human", "{query}")
        ])
        
        chain = prompt | self.llm | self.parser
        try:
            return chain.invoke({"query": query})
        except Exception as e:
            logger.error(f"Routing error: {e}")
            return {"route": "WEB_SEARCH", "reasoning": f"Defaulted due to parsing error: {str(e)}"}

    def grade_documents(self, query: str, documents: List[Any]) -> Tuple[List[Any], int, int]:
        """Evaluate context chunks for relevance. Returns (relevant_documents, relevant_count, irrelevant_count)."""
        prompt = ChatPromptTemplate.from_messages([
            ("system",
             "You are a grader assessing relevance of a retrieved document to a user query.\n"
             "Decide if the document contains information relevant to answer the query.\n"
             "Your response must be a valid JSON with keys: 'score' (string: 'yes' or 'no') and 'explanation' (brief explanation). Output ONLY valid JSON."),
            ("human", "User query: {query}\n\nRetrieved Document:\n{context}")
        ])
        
        chain = prompt | self.llm | self.parser
        
        relevant_docs = []
        yes_count = 0
        no_count = 0
        
        for doc in documents:
            try:
                res = chain.invoke({"query": query, "context": doc.page_content})
                if res.get("score") == "yes":
                    relevant_docs.append(doc)
                    yes_count += 1
                else:
                    no_count += 1
            except Exception as e:
                logger.error(f"Grading error: {e}")
                # Default to keeping it to avoid losing data on API issue
                relevant_docs.append(doc)
                yes_count += 1
                
        return relevant_docs, yes_count, no_count

    def perform_web_search(self, query: str) -> List[Dict[str, str]]:
        """Query Tavily if key is provided; otherwise fallback to DuckDuckGo search."""
        results = []
        if self.tavily_api_key:
            try:
                tavily = TavilySearchResults(tavily_api_key=self.tavily_api_key, max_results=3)
                search_res = tavily.invoke(query)
                for r in search_res:
                    results.append({
                        "content": r.get("content", ""),
                        "source": r.get("url", "Tavily Search")
                    })
                return results
            except Exception as e:
                logger.error(f"Tavily search failed: {e}. Falling back to DuckDuckGo.")
                
        # DuckDuckGo fallback
        try:
            ddg = DuckDuckGoSearchAPIWrapper(max_results=3)
            search_res = ddg.results(query, max_results=3)
            for r in search_res:
                results.append({
                    "content": r.get("snippet", ""),
                    "source": r.get("link", "DuckDuckGo Search")
                })
        except Exception as e:
            logger.error(f"DuckDuckGo search failed: {e}")
            results.append({
                "content": "Search failed due to rate limits or connectivity issues.",
                "source": "Search Error"
            })
            
        return results

    def generate_response(self, query: str, context_str: str, source_type: str) -> str:
        """Synthesize answer using context and query."""
        prompt = ChatPromptTemplate.from_messages([
            ("system",
             "You are a helpful AI assistant. Answer the user query using the provided context.\n"
             "If you do not know the answer or the context doesn't mention it, state that you don't know.\n"
             "Provide a clean, structured, and informative response.\n\n"
             "Context ({source_type}):\n{context}"),
            ("human", "{query}")
        ])
        
        chain = prompt | self.llm
        res = chain.invoke({"query": query, "context": context_str, "source_type": source_type})
        return res.content

    def evaluate_response(self, query: str, context_str: str, response: str) -> Dict[str, Any]:
        """Perform self-grading evaluation to get RAG metrics (faithfulness and answer relevance)."""
        prompt = ChatPromptTemplate.from_messages([
            ("system",
             "You are an AI evaluator grading a RAG chatbot's response. Assess two aspects:\n"
             "1. 'faithfulness': Is the response fully grounded in the provided context and does not hallucinate new details? (Score 0.0 to 1.0)\n"
             "2. 'relevance': Does the response directly and fully answer the user query? (Score 0.0 to 1.0)\n\n"
             "Your response must be a valid JSON with keys: 'faithfulness' (float), 'relevance' (float), and 'reasoning' (string). Output ONLY valid JSON."),
            ("human", "Context:\n{context}\n\nUser Query: {query}\n\nChatbot Response:\n{response}")
        ])
        
        chain = prompt | self.llm | self.parser
        try:
            return chain.invoke({"query": query, "context": context_str, "response": response})
        except Exception as e:
            logger.error(f"Self-evaluation error: {e}")
            return {"faithfulness": 1.0, "relevance": 1.0, "reasoning": "Could not calculate metrics."}

    def execute(self, query: str) -> Dict[str, Any]:
        """Execute the entire workflow with live trace recording."""
        traces = []
        sources = []
        context_str = ""
        source_type = "None"
        
        # 1. Routing
        traces.append({"step": "Router", "status": "Analyzing query intent...", "detail": f"Query: '{query}'"})
        route_decision = self.route_query(query)
        route = route_decision.get("route", "DIRECT_CHAT")
        reasoning = route_decision.get("reasoning", "No reason provided.")
        traces.append({"step": "Router", "status": f"Routed to: {route}", "detail": reasoning})
        
        # 2. Path Execution
        if route == "VEC_DB":
            try:
                vectorstore = VectorStoreManager.get_vectorstore(self.openai_api_key)
                traces.append({"step": "Retriever", "status": "Searching local vector database...", "detail": "Executing similarity search in ChromaDB..."})
                
                # Fetch top 4 chunks
                docs = vectorstore.similarity_search(query, k=4)
                
                if not docs:
                    traces.append({"step": "Retriever", "status": "No documents found", "detail": "The vector database is currently empty or has no matches. Falling back to Web Search."})
                    route = "WEB_SEARCH"
                else:
                    traces.append({"step": "Grader", "status": f"Retrieved {len(docs)} chunks. Evaluating relevance...", "detail": "Starting LLM self-grading of retrieved text splits."})
                    relevant_docs, yes_cnt, no_cnt = self.grade_documents(query, docs)
                    traces.append({"step": "Grader", "status": f"Relevance check: {yes_cnt} Relevant, {no_cnt} Irrelevant", "detail": "Filtering out irrelevant contexts to avoid distraction."})
                    
                    if not relevant_docs:
                        traces.append({"step": "Grader", "status": "All chunks irrelevant. Triggering Corrective RAG (CRAG)...", "detail": "Context was graded irrelevant. Redirecting to Web Search to find better facts."})
                        route = "WEB_SEARCH"
                    else:
                        context_str = "\n\n---\n\n".join([d.page_content for d in relevant_docs])
                        sources = list(set([d.metadata.get("source", "Unknown") for d in relevant_docs]))
                        source_type = "Local Database"
            except Exception as e:
                logger.error(f"Vector search execution error: {e}")
                traces.append({"step": "Retriever", "status": "Vector database error. Falling back to Web Search.", "detail": str(e)})
                route = "WEB_SEARCH"

        # Web Search Path (Either routed originally or fell back)
        if route == "WEB_SEARCH":
            traces.append({"step": "WebSearch", "status": "Performing Web Search...", "detail": f"Querying search engine for: '{query}'"})
            search_results = self.perform_web_search(query)
            context_str = "\n\n---\n\n".join([r["content"] for r in search_results])
            sources = [r["source"] for r in search_results]
            source_type = "Web Search"
            traces.append({"step": "WebSearch", "status": "Web Search complete", "detail": f"Found {len(search_results)} search results."})
            
        elif route == "DIRECT_CHAT":
            context_str = "No search required. General conversational query."
            sources = []
            source_type = "General Chat"
            traces.append({"step": "Generator", "status": "Generating response directly...", "detail": "Handling query as conversational."})

        # 3. Response Generation
        traces.append({"step": "Generator", "status": "Generating final response...", "detail": f"Synthesizing answer based on {source_type} context."})
        answer = self.generate_response(query, context_str, source_type)
        
        # 4. Evaluation Metrics
        traces.append({"step": "Evaluator", "status": "Calculating RAG metrics...", "detail": "LLM self-grading faithfulness and answer relevance scores."})
        eval_metrics = self.evaluate_response(query, context_str, answer)
        traces.append({
            "step": "Evaluator", 
            "status": "Evaluation finished", 
            "detail": f"Faithfulness: {eval_metrics.get('faithfulness')}, Relevance: {eval_metrics.get('relevance')}. Reasoning: {eval_metrics.get('reasoning')}"
        })
        
        return {
            "answer": answer,
            "route": route,
            "sources": sources,
            "source_type": source_type,
            "traces": traces,
            "metrics": {
                "faithfulness": eval_metrics.get("faithfulness", 1.0),
                "relevance": eval_metrics.get("relevance", 1.0),
                "reasoning": eval_metrics.get("reasoning", "")
            }
        }
