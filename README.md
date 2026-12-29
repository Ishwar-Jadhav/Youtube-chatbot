# YouTube Chatbot

Ask questions about a YouTube video and get answers drawn from its transcript.

This project is a retrieval-augmented generation (RAG) pipeline in a single Jupyter notebook. It fetches a video's captions, indexes them in a vector store, finds the passages most relevant to a question, and passes them to an LLM that is told to answer only from that text.

## How it works

```mermaid
flowchart LR
    A[Video ID] --> B[Fetch transcript]
    B --> C[Split into chunks]
    C --> D[Create embeddings]
    D --> E[(FAISS index)]
    Q[Question] --> F[Retrieve top 4 chunks]
    E --> F
    F --> G[Prompt: context + question]
    Q --> G
    G --> H[LLM]
    H --> I[Answer]
```

| Step | What happens | Settings |
|---|---|---|
| 1a. Ingest | Fetches English captions and joins them into one text | `youtube-transcript-api` |
| 1b. Split | Cuts the text into overlapping chunks | 1,000 characters, 200 overlap |
| 1c. Embed | Turns each chunk into a vector | `text-embedding-3-small` |
| 1d. Store | Saves the vectors for similarity search | FAISS, in memory |
| 2. Retrieve | Finds the chunks closest in meaning to the question | Similarity search, `k=4` |
| 3. Augment | Combines the chunks and the question in a prompt | `PromptTemplate` |
| 4. Generate | Writes the answer, or says it doesn't know | `gpt-4o-mini`, temperature 0.2 |

The last section of the notebook joins retrieval, prompt, model and output parser into one LangChain chain, so a single call goes from question to answer:

```python
main_chain.invoke("Can you summarize the video")
```

## Tech stack

- Python and Jupyter
- LangChain (runnables, prompts, text splitters)
- OpenAI API (embeddings and chat model)
- FAISS (vector search)
- youtube-transcript-api (captions, no YouTube API key needed)

## Getting started

You need Python 3.10 or later and an [OpenAI API key](https://platform.openai.com/api-keys). OpenAI charges for API use.

Run it on your own computer rather than Google Colab. See [Known limitations](#known-limitations).

```bash
git clone https://github.com/Ishwar-Jadhav/Youtube-chatbot.git
cd Youtube-chatbot
python3 -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install jupyter youtube-transcript-api langchain-community langchain-openai langchain-text-splitters faiss-cpu tiktoken python-dotenv
jupyter notebook YouTube_Chatbot.ipynb
```

Then, in the notebook:

1. Put your OpenAI key in the first cell. Remove it again before you commit or share the notebook.
2. Set `video_id` to the part of the YouTube URL after `v=`. For `https://www.youtube.com/watch?v=Gfr50f6ZBvo`, that is `Gfr50f6ZBvo`.
3. Skip the `vector_store.get_by_ids(...)` cell. Its ID comes from an earlier run and won't exist in yours.
4. Run the other cells in order, then change the question in the final cell.

## Known limitations

- **Colab is often blocked.** YouTube refuses most transcript requests from cloud servers, which raises a `RequestBlocked` error. The saved output of the transcript cell shows this.
- **Saved outputs are from the original tutorial.** Most outputs in the notebook, including the sample answers, came with the tutorial notebook and are about different videos. Run the cells to get your own.
- **Captions are required.** The notebook asks for English captions and handles only videos where captions are turned off.
- **Summaries are partial.** The model sees only the 4 retrieved chunks, so "summarize the video" doesn't cover the whole video.
- **The chat model is being retired.** OpenAI shuts down `gpt-4o-mini` in its API on January 14, 2027. The recommended replacement is `gpt-6-luna`.
- **No conversation memory.** Each question is answered on its own.

## Changes from the tutorial

The original code no longer runs on current library versions. This version updates:

- `YouTubeTranscriptApi.get_transcript(...)` to `YouTubeTranscriptApi().fetch(...).to_raw_data()`
- `langchain.text_splitter` to `langchain_text_splitters`

## Roadmap

- [ ] Accept a full YouTube URL
- [ ] Link each answer to its timestamp in the video
- [ ] Add a Streamlit chat interface
- [ ] Measure answer accuracy on a set of test questions
- [ ] Move to a supported chat model

## Credits

Built while following [YouTube Chatbot using LangChain](https://www.youtube.com/watch?v=J5_-l7WIO_w) by CampusX, part of their Generative AI using LangChain series. The original notebook is theirs.

## Author

**Ishwar Jadhav** · [LinkedIn](https://www.linkedin.com/in/ishwarj/) · [GitHub](https://github.com/Ishwar-Jadhav)
