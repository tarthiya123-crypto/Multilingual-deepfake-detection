# XLS-R Multilingual Deepfake Detection & Any-Language Transcription

A unified FastAPI web application for 3-class speech deepfake detection (**Completely Real**, **Partially Fake** with exact frame-level timestamps, and **Completely Fake**) using `facebook/wav2vec2-xls-r-300m` (`FullIndicLocalizer`) paired with automatic any-language Whisper transcription (`openai-whisper`).

## Model & Language Scope

- **Active Checkpoint:** `checkpoints/xlsr_multilingual_3class_final.pt`
- **Trained Languages (10):** English + 9 SPADE languages (`chinese`, `dutch`, `french`, `german`, `italian`, `polish`, `portuguese`, `russian`, `spanish`)
- **Strict Exclusion:** Zero Hindi (`fully real`, `partially fake`, or `fully fake`) and zero Tamil audio used in training, validation, or checkpoint weights.
- **Transcription:** `openai-whisper-small` auto-detects spoken language across 99+ languages (including Hindi, Tamil, English, etc.) or accepts an explicit language selection in the web UI.

## Run the Website

```powershell
pip install -r requirements.txt
uvicorn app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` in your browser.

## Project Structure

```text
.
├── app.py                                      # FastAPI server (/, /health, /predict)
├── index.html                                  # Web interface
├── detector.py                                 # DeepfakeDetector + MultilingualWhisperTranscriber
├── full_localizer.py                           # FullIndicLocalizer architecture & frame segmentation
├── checkpoints/
│   └── xlsr_multilingual_3class_final.pt       # Final 3-class multilingual checkpoint (zero Hindi/Tamil)
├── requirements.txt                            # Pinned dependencies
└── README.md
```
