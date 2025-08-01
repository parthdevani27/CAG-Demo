🧠 CAG-System: Cache Augmented Generation
This project is a Python-based Cache Augmented Generation (CAG) system. It leverages a caching mechanism and vector embeddings to provide context-aware responses from large documents using the Gemini API.

The system is designed to efficiently process and query large collections of documents (PDFs and TXT files). It does this by:

Caching: Storing processed documents and their embeddings to avoid redundant work.

Chunking: Breaking down documents into smaller, manageable chunks.

Embedding: Converting text chunks into numerical vectors for fast similarity searches.

Retrieval-Augmented Generation (RAG): Using the most relevant chunks as context for a large language model (LLM) to generate a precise and informed response.

✨ Features
Persistent Caching: Documents are processed once and their text and embeddings are saved to disk, speeding up subsequent queries.

Scalable Document Handling: Efficiently manages multiple documents by treating them as a single knowledge base.

Advanced Text Processing: Includes logic for extracting text from PDF and TXT files and splitting it into manageable, overlapping chunks.

Semantic Search: Utilizes sentence transformers to find chunks most relevant to a user's query, ensuring the LLM receives the best possible context.

Gemini Integration: Seamlessly integrates with the Google Gemini API to generate intelligent and context-aware responses.

🚀 Getting Started
Prerequisites
Python 3.8 or higher

A Gemini API key

1. Setup
First, clone the repository and install the required Python packages.

Bash

# Clone the repository
git clone https://github.com/your-username/your-repo-name.git
cd your-repo-name

# Install dependencies
pip install PyPDF2 sentence-transformers google-generativeai numpy
2. Configure Your API Key
Create a .env file in the project's root directory and add your Gemini API key:

.env

GEMINI_API_KEY="YOUR_API_KEY_HERE"
3. Add Your Documents
Place your PDF and/or TXT documents in a folder named data in the project's root directory.

/
├── .env
├── main.py  # or the name of your script
├── data/
│   ├── document1.pdf
│   ├── report.txt
│   └── another_file.pdf
└── cache/  # This folder is created automatically
4. Run the Demo
The demo_cag_system() function provides a command-line interface to interact with the system. It will automatically load, process, and cache your documents the first time it runs.

Bash

python main.py
The output will look like this:

Loading sentence transformer model...
CAG System initialized. Monitoring folder: data
...
==================================================
LOADING DOCUMENTS
==================================================
Found 2 supported files
Processing: data/document1.pdf
📄 Processing new document: document1.pdf
...
✅ Successfully loaded: document1.pdf
✅ Total loaded documents: 2

📊 Cache Stats:
   Cached documents: 2
   Total chunks: 123
   Cache size: 1.50 MB

Enter your question (or 'exit' to quit, 'debug' for debug info): 
Now you can ask questions about the content of your documents!

🛠️ Code Structure
DocumentCache class: Manages the serialization and retrieval of processed documents and their embeddings. It uses MD5 hashes to check if a file has been modified, ensuring the cache is always up-to-date.

CAGSystem class: The main class that orchestrates the entire process. It handles document extraction, chunking, embedding generation, and the final RAG process with the Gemini API.

demo_cag_system() function: A simple function to demonstrate the system's capabilities through an interactive command-line interface.

📝 TODO
[ ] Add support for more file types (e.g., DOCX, Markdown).

[ ] Implement a clear_cache command in the demo.

[ ] Enhance the chunking strategy for better context preservation.

[ ] Add a user-friendly web interface.

This video provides an excellent guide on how to create a comprehensive README file for a Python project.