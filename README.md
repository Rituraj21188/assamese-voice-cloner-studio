---
title: Assamese Voice Cloner Studio
emoji: 🎙️
colorFrom: yellow
colorTo: red
sdk: gradio
sdk_version: 5.45.0
python_version: 3.10
app_file: app.py
pinned: false
license: apache-2.0
---

# Assamese AI Instant Voice Cloning Studio

Open-source zero-shot **Assamese** voice cloning studio powered by **IndicF5**. Upload or record a short **6–14s Assamese voice sample** and synthesize natural Assamese voiceovers in your own voice—no private tokens required.

## Features
- **Instant Assamese Voice Cloner:** Upload or record any Assamese voice clip (with native **Assamese ASR auto-transcription** into অসমীয়া script) or build a 4-style Assamese Voice Bank (`Conversational`, `Information / News`, `Storytelling`, `Persuasive`) with vowel-rich reading sentences.
- **Studio Reference Preprocessing:** Edge-only silence trimming, smart 12s clean-window selection, optional spectral noise reduction, `-18 dBFS` RMS normalization, and reference audio previews.
- **Native Flow-Matching Speed & Quality Controls:** Adjust speaking speed directly inside `IndicF5` (no metallic time-stretch), tune diffusion steps (`nfe_step`), generate up to 3 takes for A/B comparison, and export both 24 kHz `.wav` and 256 kbps `.mp3`.
- **Run Anywhere:** Works on Hugging Face Spaces, free Google Colab GPUs via `assamese_voice_studio_colab.ipynb`, or local GPUs.

## Run in Google Colab
1. Open [Google Colab](https://colab.research.google.com/) and upload `assamese_voice_studio_colab.ipynb`.
2. Select **Runtime -> Change runtime type -> T4 GPU**.
3. Run Cells 1 -> 2 -> 3 -> 4 in order and click the generated `*.gradio.live` link.
