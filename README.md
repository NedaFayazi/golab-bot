# golab-bot

A command-line RAG (Retrieval-Augmented Generation) chatbot written in Python. It answers questions about disease symptoms using a PDF reference document (`symptoms.pdf`) as its knowledge base, and lets the LLM answer on its own only for non-medical questions.

> **Disclaimer:** this is a learning project. It is not a medical tool and its output is not medical advice.

## How it works

1. **Ingest**: `symptoms.pdf` is read page by page with `pypdf`.
2. **Chunk**: pages are split into token-aware chunks (250 tokens, 30 overlap) using LangChain's `RecursiveCharacterTextSplitter` with the Llama 3.1 tokenizer.
3. **Embed and store**: chunks are embedded with `sentence-transformers/all-mpnet-base-v2` and persisted in a local Chroma vector store. Chunk IDs are content hashes, so re-running does not create duplicates.
4. **Retrieve**: for each question, the 3 most similar chunks are fetched.
5. **Generate**: the chunks and a set of rules are sent to an LLM (`openai/gpt-oss-20b` through OpenRouter), and the answer is streamed to the terminal.

### Answering rules

| Situation | Behavior |
|---|---|
| The answer is in the PDF | Returns the information from the PDF only |
| Not in the PDF, question is not medical | The model answers from its own knowledge and says so |
| Not in the PDF, question is medical | Replies that no relevant information was found |

These rules are enforced through the prompt, so they depend on the model following instructions.

### Conversation memory

Older messages are summarized by the LLM to keep the context short. The summary is used only to understand follow-up questions, never as a source of medical facts. Token usage is tracked and printed at the end of the session.

## Setup

**Prerequisites:** Python 3.10+, [Pipenv](https://pipenv.pypa.io/), an [OpenRouter](https://openrouter.ai/) API key.

1. Install dependencies:

   ```bash
   pipenv install
   ```

2. Create a `.env` file (see `.env.example`):

   ```env
   OPENROUTER_API_KEY=your_key_here
   BASE_URL=https://openrouter.ai/api/v1
   ```

3. The Llama 3.1 tokenizer is gated on Hugging Face. Request access to [`meta-llama/Llama-3.1-8B`](https://huggingface.co/meta-llama/Llama-3.1-8B) and log in with the Hugging Face CLI (or set the `HF_TOKEN` environment variable).

## Usage

```bash
pipenv run python main.py
```

On the first run the PDF is chunked and indexed into `./chroma_langchain_db`. Then type a question and press Enter. Press `q` to quit; the conversation and total token usage are printed on exit.

Example questions:

- `What are the symptoms of hypothyroidism?`
- `Which diseases cause morning stiffness?`
- `What is the capital of France?` (answered by the model, with a notice)

## Tech stack

Python, OpenAI SDK (OpenRouter), pypdf, Hugging Face Transformers and sentence-transformers, LangChain, Chroma.

## Known limitations

- The PDF contains symptoms only, with no treatments, so questions about treatment are not answered from it.
- Retrieval uses only the current message, so follow-up questions that do not name the disease may not find the right chunk.
- Chunks follow page boundaries, so a disease that spans two pages is split in two.
- The answering rules are prompt-based and not a hard guarantee.
