# Voice Assistant

A Windows desktop voice assistant with a wake word, speech recognition and synthesis, and a locally hosted Ollama language model. It can also handle spoken timers and alarms, basic Windows app and media controls, web lookups, and (when explicitly asked) screen and clipboard queries.

## Requirements

- Windows 10 or 11
- Python 3.10 or newer
- [Ollama for Windows](https://ollama.com/download)
- A working microphone and speakers

The assistant uses the Ollama models `llama3.2:3b` and `gemma4:e2b`. Download them after installing Ollama:

```powershell
ollama pull llama3.2:3b
ollama pull gemma4:e2b
```

Keep Ollama running while using the assistant.

## Setup

Open PowerShell in this repository folder, then create and activate a virtual environment and install the Python packages:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install ollama numpy sounddevice faster-whisper piper-tts openwakeword PyQt6 mss Pillow pyperclip requests ddgs
```

Download a Piper voice model and place its `.onnx` file in the repository folder. The assistant looks for `en_GB-alan-medium.onnx` first and falls back to `en_US-lessac-medium.onnx`. The corresponding `.onnx.json` voice metadata files are included in this repository.

For example, the English (Great Britain), Alan, medium voice files are available from the [Piper voices collection](https://huggingface.co/rhasspy/piper-voices/tree/main/en/en_GB/alan/medium). Download the `.onnx` model file; keep its matching `.onnx.json` beside it. Model binaries are intentionally excluded from Git.

## Run

From the repository folder, with the virtual environment active and Ollama running:

```powershell
python assistant.py
```

You can also double-click `Launch_Jarvis.bat` after setup; it uses the project's `.venv`, `venv`, or `voice-env` environment if present.

The assistant starts listening for “Hey Jarvis.” Some commands control Windows apps and media; web lookups require an internet connection. GPU acceleration for speech recognition is optional; CPU mode is used when the required NVIDIA libraries are unavailable.

## Privacy and local data

- `jarvis_memory.json` stores remembered facts and recent conversation turns locally. It is ignored by Git and should not be committed.
- Screen capture and clipboard reading are performed only for the corresponding explicit assistant requests.
- Downloaded `.onnx` model files and Python virtual environments are also ignored by Git.

## Troubleshooting

- If Ollama reports that a model is missing, run the corresponding `ollama pull` command above and ensure Ollama is running.
- If startup reports a missing voice model, download one of the Piper `.onnx` files and place it in the repository folder.
- If the microphone is unavailable, check Windows microphone permissions and the selected default input device.
