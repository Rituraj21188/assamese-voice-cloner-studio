---
title: Assamese Voice Studio
emoji: 🎙️
colorFrom: indigo
colorTo: yellow
sdk: gradio
sdk_version: 5.45.0
python_version: 3.10
app_file: app.py
pinned: false
license: apache-2.0
---

# Assamese AI Voice Cloning Studio

Open-source zero-shot **Assamese** voice cloning studio powered by **IndicF5** and **Wav2Vec2-XLSR-Assamese**. Record or upload clean 6–14s voice samples across 4 vowel-rich Assamese styles and synthesize natural Assamese voiceovers—open to all without private tokens.

## Features
- **4-Style Assamese Voice Bank:** Conversational, Information / News, Storytelling, and Persuasive—with phonetically rich Assamese sentences covering all vowels (`অ`–`ঔ`), `ৰ`/`ৱ`, `ঁ`, and conjuncts.
- **Live Reference Cleaning & Preview:** Edge-only silence trimming, boundary-aligned 12s window selection, optional spectral noise reduction, `-18 dBFS` RMS normalization, silent-mic detection, and instant live previews.
- **Native Assamese ASR Auto-Transcription:** Optional `manandey/wav2vec2-large-xlsr-assamese` transcription into native Assamese script for custom uploaded audio.
- **Native Flow-Matching Speed & Multi-Take Output:** Adjust speed natively inside `IndicF5`, tune `nfe_step` & `cfg_strength`, compare up to 3 takes, and export 24 kHz `.wav` + 256 kbps `.mp3`.

## Run in Google Colab
- **1-Click Colab Notebook:** https://colab.research.google.com/github/Rituraj21188/assamese-voice-cloner-studio/blob/main/assamese_voice_studio_colab.ipynb
- **GitHub Source:** https://github.com/Rituraj21188/assamese-voice-cloner-studio
