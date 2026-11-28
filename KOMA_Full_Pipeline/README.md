# KOMA full pipeline

This is a map of every file the final version of KOMA runs, grouped by pipeline stage. It runs on a Jetson Orin Nano 8GB with Gemma 4 E2B INT8 on TensorRT Edge-LLM, and it works fully offline.

Files marked **local only** are not in this repository: model weights and engines are too large for git, and some files live outside the repo.

```
 Jabra mic ──► wake_listener.py (Vosk + Whisper) ──"REQUEST <text>"──┐
                                                                     ▼
 Camera ─────► camera thread ──► YOLO TensorRT engine ──►     koma_voice.py   ◄── KomaRAG pack
                                  (tool held? → scripted line)  (the "brain")     (lore + system prompt)
                                                                     │
                                                   HTTP :8080        ▼
                                              YOLO-VLM_RT server (Gemma E2B INT8 TensorRT)
                                                                     │ streamed sentences
                                                                     ▼
                                          tts_worker.py (Piper) ──► Jabra speaker
```

## 1. Launch

| File | Role |
|---|---|
| [run_koma_usb.sh](../run_koma_usb.sh) | Finds the USB camera and starts KOMA with it |
| [run_koma_csi.sh](../run_koma_csi.sh) | Starts KOMA with the IMX219 CSI camera |
| [run_koma_int8.sh](../run_koma_int8.sh) | Starts the Gemma server, waits until it's ready, runs KOMA, and stops the server on exit |

## 2. Brain

| File | Role |
|---|---|
| [koma_voice.py](../koma_voice.py) | Main app: camera, tool triggers, conversation memory, prompt building, streaming replies to the voice |
| [koma.py](../koma.py) | Shared helpers: `stream_vlm` (HTTP client for the VLM), `Speaker`, frame encoding |
| [brain.py](../brain.py) | `classify()` sorts requests into question / safety / handover / new visitor |
| [KomaRAG/](../KomaRAG/) | Lore pack: system prompt, handover script, 154 retrieval chunks, and the `koma_demo.py` retriever |
| [Koma-storyrag/koma_exhibition_prompts.py](../Koma-storyrag/koma_exhibition_prompts.py) | Older prompt module that `brain.py` still loads at startup |
| `~/voiceAssistant/camera_color.py` | IMX219 lens colour correction (**local only**) |

## 3. Vision: YOLO tool detection

| File | Role |
|---|---|
| [yolo_trt.py](../yolo_trt.py) | Light TensorRT detector (no PyTorch) |
| `YOLO26toolmodel/toolppe-new.engine` | Custom-trained YOLO26 tool and face model (**local only**) |

## 4. VLM: Gemma 4 E2B INT8 on TensorRT Edge-LLM

| File | Role |
|---|---|
| `YOLO-VLM_RT/start_gemma_int8.sh` | Starts the server with the INT8 engines (**local only**) |
| `YOLO-VLM_RT/serve_gemma.py` | Keeps Gemma loaded on the GPU and serves an OpenAI-style API on `127.0.0.1:8080` (**local only**) |
| `YOLO-VLM_RT/build_int8.sh` | Builds the engine from [glenic/gemma-4-E2B-it-W8A8-INT8](https://huggingface.co/glenic/gemma-4-E2B-it-W8A8-INT8) (**local only**) |
| `YOLO-VLM_RT/int8/engines/` + `~/gemma-trt-test/engines/visual` | Language and vision TensorRT engines (**local only**, about 9 GB) |

## 5. Hearing

| File | Role |
|---|---|
| [wake_listener.py](../wake_listener.py) | Vosk listens for "Koma", then Silero VAD + Whisper transcribe the request |
| `vosk-model-small-en-us-0.15` | Wake-word model (**local only**) |
| [Systran/faster-whisper-base.en](https://huggingface.co/Systran/faster-whisper-base.en) | Speech-to-text model, stored in the Hugging Face cache (**local only**) |

## 6. Voice

| File | Role |
|---|---|
| [tts_worker.py](../tts_worker.py) | Keeps the Piper voice loaded and plays speech on the Jabra |
| `voices/koma_lessac_high.onnx` | Custom KOMA Piper voice (**local only**) |

## 7. Scripted lines

| File | Role |
|---|---|
| [tool_prompts/](../tool_prompts/) | Line spoken word for word when a visitor holds up each tool |
| [welcome.txt](../welcome.txt) | Spoken after the TradesMaster ID card is accepted |

## Python environments

Each stage runs in its own environment, so they run as separate processes:

| Environment | Runs |
|---|---|
| `~/ultralytics-env` | `koma_voice.py` (brain, camera, YOLO) |
| `~/stt-env` | `wake_listener.py` |
| `~/tts-env` | `tts_worker.py` |
| `YOLO-VLM_RT/.venv` | Gemma server |
