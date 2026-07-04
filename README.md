# VideoRAG AI

VideoRAG AI is a Flask web application that answers questions from indexed
video transcripts using the existing local RAG pipeline in this project.

## Run the Flask App

1. Make sure Ollama is running locally.
2. Make sure these models are available in Ollama:
   - `bge-m3`
   - `llama3.2`
3. Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

4. Start the app:

```powershell
python app.py
```

5. Open:

```text
http://127.0.0.1:5000
```

## Existing RAG Pipeline

The original scripts are still in the project:

- `video_to_mp3.py` converts course videos into audio files.
- `mp3_to_json.py` transcribes audio into timestamped JSON chunks.
- `preprocess_json.py` creates embeddings from transcript chunks.
- `process_incoming.py` is the original terminal question-answering flow.
- `embeddings.joblib` stores the indexed transcript chunks and embeddings.

The Flask `/ask` route uses `services/rag_service.py`, which wraps the same
retrieval and Ollama generation flow used by the terminal pipeline.

## Routes

- `/` landing page
- `/chat` ChatGPT-style interface
- `/ask` JSON endpoint for RAG answers
- `/videos` indexed/uploaded video library
- `/videos/watch/<filename>` video playback page
- `/history` session chat history page and JSON history with `?format=json`
- `/admin` upload panel for adding new videos

## Admin Uploads

The admin panel saves uploaded videos into `videos/`, converts them to MP3 in
`audios/`, transcribes with Whisper into `jsons/`, creates embeddings with the
same Ollama embedding model used by the chat service, and appends them to
`embeddings.joblib`.

Upload indexing requires `ffmpeg`, `openai-whisper`, and its Torch dependency.
If Whisper is missing, the admin page shows a clear error and does not update
the knowledge base.


