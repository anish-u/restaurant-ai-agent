# 🍕 Restaurant AI Agent (RAG Demo)

This is a small **Retrieval-Augmented Generation (RAG)** demo built with:
- LangChain
- Ollama (LLM + embeddings)
- ChromaDB (Local Vector Store)

It answers questions about a **pizza restaurant**, grounded in real/simulated customer reviews.

---

## 📦 Setup

1. Clone this repo:
   ```bash
   git clone https://github.com/anish-u/restaurant-ai-agent.git
   cd restaurant-ai-agent
   ```

2. Create a virtual environment & install dependencies:
    ```bash
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    ```

3. Copy .env.example → .env and update values if needed:
    ```bash
    cp .env.example .env
    ```
    Example:
    ```dotenv
    OLLAMA_MODEL=llama3.2
    EMBED_MODEL=mxbai-embed-large
    ```

4. Add your dataset in ./data/realistic_restaurant_reviews.csv

   Columns expected:
   - Title 
   - Review 
   - Rating 
   - Date

---

## ▶️ Run

```bash
cp .env.example .env
```

Example:

<img alt="Sample Execution" src="sample-example.png" title="sample-execution" width="800"/>