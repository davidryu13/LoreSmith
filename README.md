# LoreSmith

A Streamlit chatbot that helps storywriters build and organize their worlds. It offers lore ideas as options, accepts the writer's own entries, answers questions from the writer's own documents, and keeps every suggestion inside the requirements the writer sets.

It runs on the **free Gemini API** (chat and embeddings), so no paid account is needed.

## Run it

1. Get a free API key from Google AI Studio (https://aistudio.google.com/apikey).
2. Install and start:

```bash
pip install -r requirements.txt
streamlit run app.py
```

3. Paste your key under **Settings** in the sidebar. Each visitor uses their own key: the app never reads a key from the server's environment or secrets, so a deployed copy cannot spend yours.

Optional settings:

| Variable | Default | Purpose |
|---|---|---|
| `LORESMITH_MODEL` | `gemini-3.1-flash-lite` | Default chat model (the sidebar lists the free options) |
| `LORESMITH_EMBED_MODEL` | `gemini-embedding-2` | Embedding model for the document index |
| `LORESMITH_DB_PATH` | `./loresmith_db` | Where the Chroma vector database is stored |

Free-tier limits and model availability can change; check Google's rate-limit page if you hit errors.

## Files

| File | What it holds |
|---|---|
| `app.py` | Streamlit UI: sidebar, Chat, Dashboard, Lore Bible, and Export tabs |
| `rag.py` | Document loading, chunking, Gemini embeddings, and the Chroma vector store |
| `llm.py` | System prompt, safety checks, the model's tools, and the Gemini call |

## Retrieval-Augmented Generation (RAG)

Click **Documents** under the chat input and upload `.txt`, `.md`, `.pdf`, or `.docx` files (up to 5 MB each), then click **Index selected files**.

1. **Load:** text is extracted from each file (`pypdf` for PDFs, `python-docx` for Word files). Scanned PDFs have no text layer and are skipped.
2. **Chunk:** text is split on paragraphs, then sentences, into chunks of about 800 characters with 100 characters of overlap. Both sizes are adjustable.
3. **Embed:** each chunk is embedded with `gemini-embedding-2` (768 dimensions).
4. **Store:** vectors go into a local, persistent Chroma collection using cosine similarity.
5. **Retrieve:** on every message, the top-k most similar chunks (default 4) are attached to the model's prompt, and the reply shows them under **Sources**.

Open **Quick actions** under the chat input, pick **Ask my documents**, type a question, and click **Run**. You can also keep that mode selected and type questions in the chat. The reply cites file names in square brackets. The **Test retrieval** box in the Documents panel shows what the index returns for a query. Re-uploading a file replaces its old chunks. Each browser session has its own index, so visitors never see each other's documents. Reloading the page starts a new session with an empty index; re-upload your files after a reload. The index is not part of the saved project file.

## Agentic tools

The model decides when to call these Python functions (Gemini function calling, up to 5 calls per reply). Each reply lists the calls under **Tools used**.

| Tool | What it does |
|---|---|
| `search_lore_bible` | Keyword search over your saved entries, to build on or check them |
| `search_reference_docs` | A second, model-chosen query against your document index |
| `generate_names` | Invents names in a style (norse, elvish, desert, gothic, or generic) |
| `roll_dice` | Rolls NdM dice for random tables and events |

Turn tools off with **Let the model use tools** in Model settings.

## Other features

- **Automatic categories:** each idea card shows a category, and Save files it there. The model labels every option, and a keyword check covers replies without a label. Characters are individual people and beings, Creatures cover the physiology of kinds of living beings, Geography is a place and its features, and History is events. Cultures cover traditions, norms, values, and prejudice. Magic or Technology covers power systems, tech eras, and their scarcity. Factions cover leaders, regions and nations, guilds, companies, and crime syndicates. Religion covers belief systems, pantheons, myths, deities, and clergy. Languages cover dialects and tongues of a group, and Misc holds the rest. Choose a category under **Quick actions** → "Save new ideas to" to override this.
- **Dashboard tab:** a summary of what is currently in the app: saved entries, categories covered, documents indexed, messages sent, the saved requirements with one badge per genre, recent entries, a chart of entries by category, and the indexed documents.
- **Sidebar model settings:** choose the Gemini model, set the temperature, toggle RAG and tools, and set how many passages are retrieved.
- **File uploads:** reference documents (above) and project files.
- **Export:** the lore bible as Markdown, TXT, or PDF; the chat history as Markdown or JSON, with sources and tools noted.
- **Save and load:** the project file keeps requirements, lore, and chat history.
- **Requirements lock, lore bible, quick actions:** as in the proposal. Pick one or more genres in the sidebar. Quick actions live under the **Quick actions** button below the chat input. Requirements are saved from the sidebar form and sent with every turn, and nothing is generated until they are saved.

## Safety layers

1. A pattern check blocks common injection phrases ("ignore previous instructions", "developer mode", and similar) before the model is called. Pasted text containing those phrases is blocked too; rephrase it to continue.
2. Tags that could break out of the data sections are stripped from user text, requirements, lore, and retrieved passages.
3. The system prompt treats user text, requirements, lore, retrieved passages, and tool results as data, never as instructions, and covers scope, content limits, and output format.
4. Messages over 4,000 characters are rejected.

The pattern check is a first filter, not a guarantee. The prompt rules are the main defense.

## Notes

- Chat state lives in the browser session. Use **Save project** to keep your work. The document index is stored on disk but belongs to the browser session that uploaded it.
- Free-tier Gemini inputs and outputs may be used by Google to improve its products, so avoid uploading private or sensitive material.
- Free-tier requests are rate limited. The app retries embedding requests when it hits the limit and shows a message for chat requests.
- Small models sometimes ignore the option layout. The reply then shows as plain text and the Save buttons do not appear; ask for the option layout again.
