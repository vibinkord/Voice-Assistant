# Voice Assistant

A Windows desktop voice assistant with a wake word, speech recognition and synthesis, and locally hosted Ollama models. The modular agent is in `jarvis/`; the original `assistant.py` and `jarvis_tools.py` remain available as legacy backups.

## Requirements

- Windows 10 or 11
- Python 3.10 or newer
- [Ollama for Windows](https://ollama.com/download)
- A working microphone and speakers

The modular assistant uses `qwen2.5:3b` and `gemma4:e2b` locally. Download them after installing Ollama:

```powershell
ollama pull qwen2.5:3b
ollama pull gemma4:e2b
```

Keep Ollama running while using the assistant.

## Modular assistant setup

The project uses the existing Windows virtual environment and the modular package's dependency list:

```powershell
.\venv\Scripts\python.exe -m pip install -r jarvis\requirements.txt
Copy-Item jarvis\.env.example jarvis\.env
```

Add a Groq API key to `jarvis\.env` for heavy reasoning and cloud STT. Heavy local fallback also uses `qwen2.5:3b`; `nomic-embed-text` is optional and keyword memory retrieval works without it. Keep the existing Piper `.onnx` voice model and metadata in the repository root.

`jarvis\config.yaml` is the single source of truth for model selection, audio thresholds, voice paths, and workspace location.

## Run

Run from the repository root using the configured environment:

```powershell
.\venv\Scripts\python.exe -m jarvis.main
.\venv\Scripts\python.exe -m jarvis.main --text
.\venv\Scripts\python.exe -m jarvis.main --text "What time is it?"
.\venv\Scripts\python.exe -m jarvis.main --hud
```

Voice mode listens for “Hey Jarvis.” Text mode asks for confirmation of consequential tools using `[y/N]`. The HUD is optional. Double-click `Launch_Jarvis.bat` to start modular voice mode with `.\venv\Scripts\python.exe -m jarvis.main`.

## Privacy and local data

- `jarvis_memory.json` stores remembered facts and recent conversation turns locally. It is ignored by Git and should not be committed.
- Screen capture and clipboard reading are performed only for the corresponding explicit assistant requests.
- Downloaded `.onnx` model files and Python virtual environments are also ignored by Git.

## Troubleshooting

- If Ollama reports that a model is missing, run the corresponding `ollama pull` command above and ensure Ollama is running.
- If startup reports a missing voice model, download one of the Piper `.onnx` files and place it in the repository folder.
- If the microphone is unavailable, check Windows microphone permissions and the selected default input device.
