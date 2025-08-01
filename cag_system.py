import os
import json
import hashlib
import time
from pathlib import Path
from typing import Dict, List, Optional
import pickle
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# You'll need to install these packages:
# pip install PyPDF2 sentence-transformers google-generativeai numpy

import PyPDF2
from sentence_transformers import SentenceTransformer
import google.generativeai as genai
import numpy as np


class DocumentCache:
    """Handles caching of processed documents and embeddings"""
    
    def __init__(self, cache_dir: str = "cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
        
        # Cache files
        self.doc_cache_file = self.cache_dir / "documents.pkl"
        self.embedding_cache_file = self.cache_dir / "embeddings.pkl"
        self.metadata_cache_file = self.cache_dir / "metadata.json"
        
        # Load existing cache
        self.doc_cache = self._load_cache(self.doc_cache_file, {})
        self.embedding_cache = self._load_cache(self.embedding_cache_file, {})
        self.metadata_cache = self._load_cache(self.metadata_cache_file, {})
    
    def _load_cache(self, file_path: Path, default):
        """Load cache from file"""
        if file_path.exists():
            try:
                if file_path.suffix == '.json':
                    with open(file_path, 'r') as f:
                        return json.load(f)
                else:
                    with open(file_path, 'rb') as f:
                        return pickle.load(f)
            except Exception as e:
                print(f"Error loading cache {file_path}: {e}")
                return default
        return default
    
    def _save_cache(self, data, file_path: Path):
        """Save cache to file"""
        try:
            if file_path.suffix == '.json':
                with open(file_path, 'w') as f:
                    json.dump(data, f, indent=2)
            else:
                with open(file_path, 'wb') as f:
                    pickle.dump(data, f)
        except Exception as e:
            print(f"Error saving cache {file_path}: {e}")
    
    def get_file_hash(self, file_path: str) -> str:
        """Generate hash for file to detect changes"""
        hasher = hashlib.md5()
        with open(file_path, 'rb') as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hasher.update(chunk)
        return hasher.hexdigest()
    
    def is_cached(self, file_path: str) -> bool:
        """Check if file is already cached and up-to-date"""
        file_hash = self.get_file_hash(file_path)
        filename = os.path.basename(file_path)
        
        return (filename in self.metadata_cache and 
                self.metadata_cache[filename].get('hash') == file_hash)
    
    def cache_document(self, file_path: str, content: str, chunks: List[str], embeddings: np.ndarray):
        """Cache document content and embeddings"""
        filename = os.path.basename(file_path)
        file_hash = self.get_file_hash(file_path)
        
        # Cache document content
        self.doc_cache[filename] = {
            'content': content,
            'chunks': chunks,
            'file_path': file_path
        }
        
        # Cache embeddings
        self.embedding_cache[filename] = embeddings
        
        # Cache metadata
        self.metadata_cache[filename] = {
            'hash': file_hash,
            'cached_at': time.time(),
            'chunk_count': len(chunks)
        }
        
        # Save to disk
        self.save_all()
    
    def get_cached_document(self, file_path: str) -> Optional[Dict]:
        """Retrieve cached document"""
        filename = os.path.basename(file_path)
        if filename in self.doc_cache:
            return {
                'document': self.doc_cache[filename],
                'embeddings': self.embedding_cache.get(filename),
                'metadata': self.metadata_cache.get(filename)
            }
        return None
    
    def save_all(self):
        """Save all caches to disk"""
        self._save_cache(self.doc_cache, self.doc_cache_file)
        self._save_cache(self.embedding_cache, self.embedding_cache_file)
        self._save_cache(self.metadata_cache, self.metadata_cache_file)
    
    def clear_cache(self):
        """Clear all caches"""
        self.doc_cache.clear()
        self.embedding_cache.clear()
        self.metadata_cache.clear()
        self.save_all()


class CAGSystem:
    """Cache Augmented Generation System"""
    
    def __init__(self, api_key: str, data_folder: str = "data"):
        # Initialize Gemini
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel('gemini-2.0-flash-exp')
        
        # Initialize sentence transformer for embeddings
        print("Loading sentence transformer model...")
        self.encoder = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Initialize cache
        self.cache = DocumentCache()
        self.data_folder = Path(data_folder)
        self.data_folder.mkdir(exist_ok=True)
        
        # Initialize documents dictionary
        self.documents = {}
        
        print(f"CAG System initialized. Monitoring folder: {self.data_folder}")
    
    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """Extract text from PDF file"""
        text = ""
        try:
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"
        except Exception as e:
            print(f"Error reading PDF {pdf_path}: {e}")
        return text
    
    def extract_text_from_txt(self, txt_path: str) -> str:
        """Extract text from TXT file"""
        try:
            with open(txt_path, 'r', encoding='utf-8') as file:
                return file.read()
        except Exception as e:
            print(f"Error reading TXT {txt_path}: {e}")
            return ""
    
    def chunk_text(self, text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
        """Split text into overlapping chunks"""
        if len(text) <= chunk_size:
            return [text]
        
        chunks = []
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk = text[start:end]
            chunks.append(chunk)
            start = end - overlap
        
        return chunks
    
    def process_document(self, file_path: str) -> Dict:
        """Process a single document (with caching)"""
        filename = os.path.basename(file_path)
        
        # Check if document is already cached
        if self.cache.is_cached(file_path):
            print(f"📋 Loading cached document: {filename}")
            return self.cache.get_cached_document(file_path)
        
        print(f"📄 Processing new document: {filename}")
        
        # Extract text based on file extension
        file_ext = Path(file_path).suffix.lower()
        if file_ext == '.pdf':
            text = self.extract_text_from_pdf(file_path)
        elif file_ext == '.txt':
            text = self.extract_text_from_txt(file_path)
        else:
            print(f"Unsupported file format: {file_ext}")
            return None
        
        if not text.strip():
            print(f"Warning: No text extracted from {filename}")
            return None
        
        # Chunk the text
        chunks = self.chunk_text(text)
        print(f"Created {len(chunks)} chunks from {filename}")
        
        # Generate embeddings
        print(f"Generating embeddings for {filename}...")
        embeddings = self.encoder.encode(chunks)
        print(f"Generated embeddings shape: {embeddings.shape}")
        
        # Cache everything
        self.cache.cache_document(file_path, text, chunks, embeddings)
        
        return {
            'document': {
                'content': text,
                'chunks': chunks,
                'file_path': file_path
            },
            'embeddings': embeddings,
            'metadata': {
                'chunk_count': len(chunks),
                'cached_at': time.time()
            }
        }
    
    def load_documents(self):
        """Load all supported documents from data folder"""
        # Support both PDF and TXT files
        supported_files = list(self.data_folder.glob("*.pdf")) + list(self.data_folder.glob("*.txt"))
        
        if not supported_files:
            print(f"No supported files (PDF, TXT) found in {self.data_folder}")
            print(f"Current files in directory: {list(self.data_folder.glob('*'))}")
            return
        
        print(f"Found {len(supported_files)} supported files")
        
        self.documents = {}
        for file_path in supported_files:
            print(f"Processing: {file_path}")
            doc_data = self.process_document(str(file_path))
            if doc_data:
                self.documents[file_path.name] = doc_data
                print(f"✅ Successfully loaded: {file_path.name}")
            else:
                print(f"❌ Failed to load: {file_path.name}")
        
        print(f"✅ Total loaded documents: {len(self.documents)}")
        
        # Debug: Show what's in documents
        if self.documents:
            print("\n📚 Loaded documents:")
            for doc_name, doc_data in self.documents.items():
                chunk_count = len(doc_data['document']['chunks'])
                print(f"  - {doc_name}: {chunk_count} chunks")
        else:
            print("⚠️ No documents were successfully loaded!")
    
    def find_relevant_chunks(self, query: str, top_k: int = 5) -> List[Dict]:
        """Find most relevant document chunks for a query"""
        print(f"🔍 Finding relevant chunks for query: '{query}'")
        print(f"Available documents: {list(self.documents.keys())}")
        
        if not hasattr(self, 'documents') or not self.documents:
            print("❌ No documents available for search")
            return []
        
        # Encode the query
        query_embedding = self.encoder.encode([query])[0]
        print(f"Query embedding shape: {query_embedding.shape}")
        
        # Find similar chunks across all documents
        relevant_chunks = []
        
        for doc_name, doc_data in self.documents.items():
            embeddings = doc_data['embeddings']
            chunks = doc_data['document']['chunks']
            
            print(f"Processing document: {doc_name}")
            print(f"  - Chunks: {len(chunks)}")
            print(f"  - Embeddings shape: {embeddings.shape}")
            
            # Calculate similarity scores
            similarities = np.dot(embeddings, query_embedding)
            print(f"  - Similarity scores range: {similarities.min():.3f} to {similarities.max():.3f}")
            
            # Get top chunks from this document
            top_indices = np.argsort(similarities)[-top_k:][::-1]
            
            for idx in top_indices:
                similarity_score = similarities[idx]
                print(f"  - Chunk {idx}: similarity = {similarity_score:.3f}")
                
                # Lower the threshold to be more inclusive
                if similarity_score > 0.1:  # Lowered threshold from 0.3 to 0.1
                    relevant_chunks.append({
                        'content': chunks[idx],
                        'score': similarity_score,
                        'document': doc_name,
                        'chunk_id': idx
                    })
        
        # Sort all chunks by relevance score
        relevant_chunks.sort(key=lambda x: x['score'], reverse=True)
        
        print(f"Found {len(relevant_chunks)} relevant chunks")
        for i, chunk in enumerate(relevant_chunks[:3]):  # Show top 3
            print(f"  Top {i+1}: {chunk['document']} (score: {chunk['score']:.3f})")
        
        return relevant_chunks[:top_k]
    
    def generate_response(self, query: str) -> str:
        """Generate response using cached documents and Gemini"""
        print(f"🔍 Processing query: {query}")
        
        # Debug: Check if documents are loaded
        if not hasattr(self, 'documents'):
            return "Error: Documents not loaded. Please run load_documents() first."
        
        if not self.documents:
            return "Error: No documents are available. Please check your data folder and ensure it contains PDF or TXT files."
        
        # Find relevant chunks
        relevant_chunks = self.find_relevant_chunks(query)
        
        if not relevant_chunks:
            # Provide more helpful error message
            doc_list = list(self.documents.keys())
            total_chunks = sum(len(doc['document']['chunks']) for doc in self.documents.values())
            return f"""I couldn't find sufficiently relevant information to answer your question.

Available documents: {doc_list}
Total chunks available: {total_chunks}

This might happen if:
1. The query doesn't match the document content well
2. The similarity threshold is too high
3. The documents don't contain information related to your query

Try rephrasing your question or asking about more general topics covered in the documents."""
        
        # Prepare context from relevant chunks
        context = ""
        for i, chunk in enumerate(relevant_chunks):
            context += f"\n--- Document: {chunk['document']} (Relevance: {chunk['score']:.3f}) ---\n"
            context += chunk['content'][:800] + ("..." if len(chunk['content']) > 800 else "") + "\n"
        
        # Create prompt for Gemini
        prompt = f"""Based on the following context from cached documents, please answer the user's question.

Context:
{context}

Question: {query}

Please provide a comprehensive answer based on the context provided. If the context doesn't fully answer the question, mention what information is available and what might be missing."""

        try:
            # Generate response using Gemini
            print("🤖 Generating response with Gemini...")
            response = self.model.generate_content(prompt)
            return response.text
        except Exception as e:
            return f"Error generating response: {e}"
    
    def get_cache_stats(self) -> Dict:
        """Get cache statistics"""
        total_docs = len(self.cache.doc_cache)
        total_chunks = sum(doc.get('metadata', {}).get('chunk_count', 0) 
                          for doc in self.cache.metadata_cache.values())
        
        cache_size = 0
        try:
            cache_size = sum(os.path.getsize(f) for f in self.cache.cache_dir.glob("*") if f.is_file()) / (1024*1024)
        except:
            pass
        
        return {
            'cached_documents': total_docs,
            'total_chunks': total_chunks,
            'cache_size_mb': cache_size
        }
    
    def debug_system(self):
        """Debug function to check system state"""
        print("\n" + "="*50)
        print("SYSTEM DEBUG INFO")
        print("="*50)
        
        print(f"Data folder: {self.data_folder}")
        print(f"Data folder exists: {self.data_folder.exists()}")
        
        if self.data_folder.exists():
            all_files = list(self.data_folder.glob("*"))
            print(f"All files in data folder: {[f.name for f in all_files]}")
            
            pdf_files = list(self.data_folder.glob("*.pdf"))
            txt_files = list(self.data_folder.glob("*.txt"))
            print(f"PDF files: {[f.name for f in pdf_files]}")
            print(f"TXT files: {[f.name for f in txt_files]}")
        
        print(f"Documents loaded: {len(self.documents) if hasattr(self, 'documents') else 0}")
        if hasattr(self, 'documents') and self.documents:
            for doc_name, doc_data in self.documents.items():
                chunks = len(doc_data['document']['chunks'])
                print(f"  - {doc_name}: {chunks} chunks")
        
        stats = self.get_cache_stats()
        print(f"Cache stats: {stats}")


# Demo usage
def demo_cag_system():
    """Demo function to show how to use the CAG system"""
    
    # Replace with your Gemini API key
    API_KEY = os.getenv("GEMINI_API_KEY")
    
    if not API_KEY:
        print("❌ Error: GEMINI_API_KEY not found in environment variables")
        print("Please set your Gemini API key in your .env file or environment")
        return
    
    # Initialize CAG system
    cag = CAGSystem(api_key=API_KEY, data_folder="data")
    
    # Debug system state
    cag.debug_system()
    
    # Load documents (this will cache them)
    print("\n" + "=" * 50)
    print("LOADING DOCUMENTS")
    print("=" * 50)
    cag.load_documents()
    
    # Show cache stats
    stats = cag.get_cache_stats()
    print(f"\n📊 Cache Stats:")
    print(f"   Cached documents: {stats['cached_documents']}")
    print(f"   Total chunks: {stats['total_chunks']}")
    print(f"   Cache size: {stats['cache_size_mb']:.2f} MB")

    # Interactive loop
    while True:
        # Get user query
        query = input("\nEnter your question (or 'exit' to quit, 'debug' for debug info): ")
        if query.lower() == 'exit':
            break
        elif query.lower() == 'debug':
            cag.debug_system()
            continue
        
        # Generate response
        print("🤖 Generating response...")
        response = cag.generate_response(query)
        print(f"\nResponse: {response}\n")
        print("-" * 50)


if __name__ == "__main__":
    demo_cag_system()