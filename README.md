# Qwen Dictation

Qwen Dictation is a Windows desktop app for offline Mandarin and English dictation. Record from a microphone, pause and resume as needed, then click **Stop** to transcribe and automatically clean up the recording. Each cleaned recording is appended to an editable **Transcript**. You can export the transcript as UTF-8 text or the session audio as WAV.

The app checks both models at startup and keeps them loaded for the session. The glossary provides spelling hints and captures matching Mandarin corrections from edits to the transcript.

## Install on Windows

1. Install [64-bit Python 3.12](https://www.python.org/downloads/windows/). Make sure the Python launcher (`py -3.12`) or a Python 3.12 `python` command works in PowerShell.
2. Clone this repository and open PowerShell in the folder containing `setup.ps1`.
3. Run setup with internet access and wait for both model downloads to finish.

   ```powershell
   .\setup.ps1
   ```

Setup creates separate local Python environments for the app, speech recognition, cleanup, and model downloads. It also creates a **Qwen Dictation** desktop shortcut. Use `-DesktopPython` or `-WorkerPython` when you want to choose an interpreter for a new environment. Both options accept a Python command name.

Standard 64-bit Python 3.12 is sufficient for CPU use. Conda and NVIDIA hardware are optional.

## Download the two models

The model weights are excluded from Git. The setup script downloads both public checkpoints from Hugging Face. Together, the weights require about **3.6 GB**. Allow additional space for Python packages and caches.

| Model | Purpose | Folder created by setup |
| --- | --- | --- |
| [Qwen3-ASR-0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B) | Transcribes Mandarin and English speech | `models/Qwen3-ASR-0.6B/` |
| [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) | Cleans transcripts, fixes punctuation, and uses relevant glossary corrections | `models/Qwen3.5-0.8B/` |

If model setup was interrupted after the downloader environment was created, run the downloader again from the repository folder.

```powershell
.\.venv-download\Scripts\python.exe .\download_models.py
```

Keep the files in each model folder together, including the weights, configuration, tokenizer, and generated `revision.txt`. Once packages and checkpoints are installed, recording, transcription, cleanup, and glossary use work offline.

## Optional NVIDIA acceleration

CPU processing works with the default dependencies. To reuse CUDA-enabled PyTorch, activate a compatible 64-bit Python 3.12 environment before creating the app environments and run the commands below. Use the [PyTorch installation instructions](https://pytorch.org/get-started/locally/) to install CUDA PyTorch into that environment if needed.

```powershell
.\setup.ps1 -WorkerPython python
.\setup-gpu.ps1
```

The app looks for CUDA PyTorch in each worker environment and in the Python installation that created it. The second command checks CUDA for both workers. With CUDA available, the app attempts to keep both models in GPU memory at startup. If it runs out of VRAM, it switches to using one GPU model at a time and retries the interrupted step. Other GPU errors can trigger CPU fallback.

## Use the app

Open the **Qwen Dictation** desktop shortcut, or run this command from the repository folder.

```powershell
.\.venv-desktop\Scripts\python.exe .\app.py
```

1. Wait for both model checks to pass. If a check fails, fix the reported issue and select **Retry Model Checks**.
2. Select a microphone, click **Record**, and speak. Use **Pause** and **Resume** as needed.
3. Click **Stop** to start transcription and cleanup. The cleaned text appears in **Transcript**.
4. Edit the result, choose **Save Text** to export it, or choose **Save Audio** to export the recording.

Open **Glossary** to edit vocabulary and corrections or import and export them as JSON. The personal glossary is saved locally as `glossary.json` and is ignored by Git, along with model weights, caches, and generated Python environments. Run setup in each fresh checkout to create that checkout's environments and shortcut.

## Edit the cleanup prompt

Edit `cleanup_prompt.json` in the app folder with a UTF-8 text editor. Each field is a JSON array with one quoted string per line. The `default` field applies to all transcripts. Passages containing Chinese also use `mandarin_intro` and `mandarin_punctuation`. The app uses `glossary_instructions` when a passage matches glossary corrections, and `model_check` for the short startup check.

Save the file and restart the app to apply your edits. If the app reports a problem with the file during startup, fix it and select **Retry Model Checks**.

## Moving the project

The scripts locate files relative to the checkout. Python virtual environments and desktop shortcuts contain locations specific to the computer that created them, so create fresh ones with setup after cloning or moving the project. You can copy both complete model folders and your glossary to the new checkout.
