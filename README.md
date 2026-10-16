# ai-video-editor

A local-first personal AI video editor. It learns a creator's measurable editing
patterns from their previous projects and applies them to new raw footage, for any
content type (travel videos, vlogs, tutorials, interviews, films).

See [plan.md](plan.md) for the implementation plan and milestone status, and
[docs/adr](docs/adr) for architecture decisions.

## Setup

Requirements: Python 3.11+, FFmpeg/ffprobe on `PATH`.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[scenes,audio,dev]"      # add ,transcribe and/or ,anthropic as needed
cp .env.example .env                       # optional
ave doctor
pytest
```
