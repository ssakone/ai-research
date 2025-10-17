# AI Research Repository

## Repository Structure

```
.
├── scripts/              # Python scripts for AI tasks
│   ├── pdf_extractor.py      # Extract and vectorize PDF documents
│   └── csv_vectorizer.py     # Vectorize CSV data
├── data/                 # Raw data files
│   ├── pdfs/                 # PDF documents for processing
│   └── csv/                  # CSV datasets
├── vector_db/            # Vector database storage
│   └── qdrant_data/          # Qdrant database files
├── notebooks/            # Jupyter notebooks for experiments
├── docs/                 # Documentation and research notes
├── .gitignore
└── README.md
```

## Scripts

### PDF Extractor (`scripts/pdf_extractor.py`)
Extracts text from PDF documents, splits them into chunks, and stores them in Qdrant vector database using OpenAI embeddings.

**Features:**
- PDF text extraction using pdfplumber
- Text chunking with LangChain
- OpenAI embeddings (text-embedding-3-small)
- Semantic search capabilities
- GPT integration for Q&A

**Usage:**
```bash
cd scripts
python pdf_extractor.py
```

**Requirements:**
- OpenAI API key in environment: `OPENAI_API_KEY`

### CSV Vectorizer (`scripts/csv_vectorizer.py`)
Processes CSV data and stores it in Qdrant vector database using local Ollama embeddings.

**Features:**
- CSV data processing with pandas
- Local embeddings using Ollama (nomic-embed-text)
- Customer data vectorization
- Semantic search on structured data

**Usage:**
```bash
cd scripts
python csv_vectorizer.py
```

**Requirements:**
- Ollama running locally on port 11434
- nomic-embed-text model installed in Ollama

## Setup

### Prerequisites
```bash
# Install Python dependencies
pip install pdfplumber langchain openai qdrant-client pandas tqdm requests

# Install and start Ollama (for csv_vectorizer.py)
# Visit: https://ollama.ai
ollama pull nomic-embed-text
```

### Environment Variables
Create a `.env` file in the root directory:
```bash
OPENAI_API_KEY=your_openai_api_key_here
```

## Vector Database

This repository uses Qdrant as the vector database, stored locally in `vector_db/qdrant_data/`.

**Collections:**
- `data_csv` - PDF document embeddings (from pdf_extractor.py)
- `csv_data` - CSV data embeddings (from csv_vectorizer.py)

## Adding New Data

### PDFs
1. Place PDF files in `data/pdfs/`
2. Update the filename in `scripts/pdf_extractor.py` if needed
3. Run the script to vectorize

### CSV Files
1. Place CSV files in `data/csv/`
2. Update the filename in `scripts/csv_vectorizer.py` if needed
3. Adjust the `format_row()` function for your CSV structure
4. Run the script to vectorize

## Notebooks

Use the `notebooks/` directory for:
- Experimental code
- Data analysis
- Model testing
- Research findings

## Documentation

Use the `docs/` directory for:
- Research notes
- Findings and insights
- Architecture decisions
- Tutorials and guides

## Future Enhancements

- Add more embedding models
- Support for additional file formats
- Batch processing capabilities
- Web interface for searches
- Advanced RAG implementations
- Model fine-tuning experiments

## License

This is a personal research repository.
