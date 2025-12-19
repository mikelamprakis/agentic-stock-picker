import os
from crewai.memory import LongTermMemory, ShortTermMemory, EntityMemory
from crewai.memory.storage.rag_storage import RAGStorage
from crewai.memory.storage.ltm_sqlite_storage import LTMSQLiteStorage

def get_long_term_memory():
    return LongTermMemory(LTMSQLiteStorage(db_path="./memory/long_term_memory_storage.db"))

def get_short_term_memory():
    return ShortTermMemory(get_rag_storage())

def get_entity_memory():
    return EntityMemory(get_rag_storage())

def get_rag_storage():
    # ChromaDB's OpenAIEmbeddingFunction looks for CHROMA_OPENAI_API_KEY
    # If not set, fall back to OPENAI_API_KEY
    if not os.getenv("CHROMA_OPENAI_API_KEY") and os.getenv("OPENAI_API_KEY"):
        os.environ["CHROMA_OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")
    
    return RAGStorage(
                embedder_config={
                    "provider": "openai",
                    "model": "text-embedding-3-small"
                },
                type="short_term",
                path="./memory/"
            )

