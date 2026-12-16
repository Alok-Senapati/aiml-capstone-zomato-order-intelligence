The Docker CLI is unavailable on this workstation, so the image build could not be executed. The image excludes the local Chroma index and weight cache. Without those artifacts the assistant returns its refusal.

```text
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
GET /health
{"status":"ok"}
```
