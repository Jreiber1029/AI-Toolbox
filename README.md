# KOMA — Kit for Offline Maintenance Assistance

**Edge AI for Interactive Design**

KOMA is a handmade, talking toolbox that runs artificial intelligence locally on a single NVIDIA Jetson Orin Nano Super. It uses computer vision, speech recognition, a local knowledge base and a custom voice to create an interactive exhibition experience without relying on a cloud service.

I developed KOMA as part of my master's research at London College of Fashion, University of the Arts London, exploring the possibilities and limits of worker autonomy and privacy through local AI and speculative storytelling.

![KOMA, a handmade brown textile and leather toolbox with an integrated camera and electronics enclosure](https://jreiber1029.github.io/images/koma-side-studio.webp)

**Jason Reiber** · [Portfolio](https://jreiber1029.github.io/) · [LinkedIn](https://www.linkedin.com/in/jason-reiber-997223199/)

## Try KOMA at Maker Faire Shenzhen 2026

**Booth D06 · 12–13 December 2026**

The installation invites visitors to explore a fictional future in which most people rent their intelligence from cloud providers and ownership of capable local AI has become a privilege. KOMA is the toolbox of a newly qualified TradesMaster. Visitors can question it about that world, its equipment and the technology that makes the physical prototype possible.

For Maker Faire, I have also prepared an English and Chinese local directory of exhibits, booth locations, talks and speakers, so KOMA can act as a conversational guide to the event.

1. Choose an ID card for your preferred language and show its QR code to KOMA's camera.
2. Start a question with “KOMA”.
3. Hold up a tool with your face visible to the camera, or show the wearable device and ask what it is.
4. Ask about local AI ownership, the role of a TradesMaster, or exhibits that match your interests.

| Example questions | 示例问题 |
| --- | --- |
| KOMA, why has owning your own AI become a luxury? | KOMA，为什么拥有自己的人工智能成了一种奢侈？ |
| KOMA, what does a TradesMaster do? | KOMA，TradesMaster 的工作是什么？ |
| KOMA, what is this? | KOMA，这是什么？ |
| KOMA, I'm interested in robotics. Which booths should I visit? | KOMA，我对机器人感兴趣，应该参观哪些展位？ |
| KOMA, what talks are on today? | KOMA，今天有哪些演讲？ |

The event-specific bilingual directory and language integration are part of the exhibition work. The public code in this repository contains the English voice pipeline and the earlier fictional-world knowledge pack. The full event configuration and Mandarin pipeline are not yet included here.

## From workplace safety to interactive design

My starting point was practical: could a small vision-language model assist maintenance workers on portable hardware? I experimented with object detection, local retrieval of workplace safety guidance and wearable exposure monitoring.

The experience of building these systems raised a broader question. When AI is embedded in the tools people carry, who controls the intelligence, the data it receives and the decisions it makes?

KOMA uses a functioning physical prototype to explore that question. It combines traditional textile and leather construction with embedded computing, making local AI something a visitor can see, hold and talk to.

The companion wearable grew out of the [Personal Protection and Exposure System (PPES)](https://www.hackster.io/JSONR/ppes-personal-protection-and-exposure-system-43fd14), an Arduino-based research prototype for environmental sensing and PPE classification.

![The current wearable prototype with tan leather construction and a chest harness](https://jreiber1029.github.io/images/ppes-current.webp)

## How it works

The real toolbox runs the models for vision, speech and conversation on the device. The exhibition's fictional capabilities are explored through its character and knowledge base.

| Function | Implementation |
| --- | --- |
| Object detection | Custom YOLO26 model on TensorRT; detects tools and visitor anchors |
| Visual questions | Gemma 4 E2B vision-language model; a camera frame is attached when needed |
| Language processing | Local Gemma 4 E2B INT8 TensorRT Edge-LLM server; earlier llama.cpp/GGUF model experiments also included |
| Knowledge retrieval | Python BM25 over local JSONL records; no embedding service is needed for the story pack |
| Speech recognition | Vosk wake word, Silero voice activity detection and faster-whisper transcription |
| Speech synthesis | Custom Piper voice, with sentence-by-sentence playback |
| Session control | QR-code entry, recent conversation context and scripted tool responses |

~~~mermaid
flowchart TD
    A[Camera] --> B[QR recognition and YOLO]
    C[Microphone] --> D[Wake word and transcription]
    B --> E[koma_voice.py]
    D --> E
    F[Local knowledge] --> E
    E --> G[Gemma VLM]
    G --> H[Piper speech]
    E --> H
    H --> I[Speaker]
~~~

The orchestrator sends a question, relevant retrieved passages, recent dialogue and, for visual requests, a resized camera frame to the local model server. Generated sentences are streamed to Piper as they complete. Tool recognition can also trigger a scripted response directly, which reduces latency and keeps the exhibition dialogue consistent.

The detector pauses while KOMA is answering or speaking to reduce GPU contention and avoid interrupting an active response. The Jetson has 8 GB shared between CPU and GPU, so model size, quantisation and scheduling matter.

See the [full pipeline and local dependencies](KOMA_Full_Pipeline/README.md) for a file-by-file explanation.

## Hardware and construction

| Component | Role |
| --- | --- |
| NVIDIA Jetson Orin Nano Super, 8 GB | On-device inference and application runtime |
| NVMe SSD | Local model weights, software and knowledge bases |
| USB UVC camera / IMX219 CSI camera | QR scanning, object detection and visual questions |
| Jabra speakerphone | Audio input and output in the documented build |
| Noctua 40 mm fan | Cooling inside the electronics enclosure |
| USB-C PD battery | Portable power |
| Fabric, leather, aluminium and 3D-printed components | Handmade body, handle and removable electronics base |

The toolbox's physical construction integrates the camera into its front panel, with the compute hardware, cooling and audio housed in the base. [More photographs of the build](https://jreiber1029.github.io/#koma) are available on my portfolio.

## Knowledge, privacy and limitations

The checked-in [KomaRAG](KomaRAG/) pack uses separate collections for fictional world knowledge, actual prototype facts and technical definitions. The fictional UK setting in the current public pack is 2070. Its future laws, companies and work arrangements are speculative.

The Maker Faire directory prepared for the installation contains 148 exhibitor profiles, 157 map records, 64 schedule records and 75 speaker records. It is a separate factual collection from the fictional world. The source catalogue and event-specific corpus are not distributed in this repository.

KOMA is designed to work without internet access once its models and knowledge bases are installed. The documented voice pipeline processes camera frames and audio locally and keeps a short window of conversation context. The application also produces terminal and server logs; anyone deploying a modified version should review their own logging, camera streaming and retention settings.

The real wearable is not supplying live exposure data to KOMA in the documented build. Earlier workplace-safety experiments are retained in [safety-rag/](safety-rag/), including a two-pass vision and retrieval prototype using UK workplace safety sources. Retrieval can help ground a model's answer, but does not guarantee accuracy. KOMA cannot certify workplace safety.

## Running the public prototype

This repository is a research codebase rather than a packaged application. A Jetson with the matching JetPack, TensorRT, model engines, Python environments and audio dependencies is required for the full hardware pipeline. Some launch scripts refer to machine-specific paths.

### Gemma INT8 on Jetson

Once the local TensorRT Edge-LLM server and model engines have been installed, start the pipeline using the appropriate camera.

~~~bash
# USB camera
./run_koma_usb.sh

# CSI camera
./run_koma_csi.sh

# Wait for a QR ID card before starting the interaction
./run_koma_usb.sh --qr-code JETSON-START-001 --welcome welcome.txt
~~~

The launcher starts the server on port 8080, waits for its health endpoint and starts the main application. It stops the server when the application exits.

### Earlier llama.cpp model experiments

With the paths and GGUF weights in [serve_model.sh](serve_model.sh) configured:

~~~bash
./run_model.sh gemma --type --mute --no-camera --no-detect
./qr_start.py gemma --camera 0 --no-color-fix
~~~

The first command runs text-only interaction. The second starts the documented QR-gated English pipeline with the USB camera. Qwen, Ministral and Nemotron experiments are also available through the launcher.

### Explore retrieval without a Jetson

The story retriever uses Python's standard library, so its retrieval can be inspected independently of the model and hardware.

~~~bash
python KomaRAG/koma_demo.py --question "Why do you run locally?" --retrieve-only
~~~

The output is retrieved context rather than a generated answer.

Model weights, TensorRT engines, the custom Piper ONNX voice, virtual environments and the local `YOLO-VLM_RT/` server build are excluded from this repository. The [pipeline guide](KOMA_Full_Pipeline/README.md) identifies these dependencies.

## Repository map

| Path | Contents |
| --- | --- |
| [koma_voice.py](koma_voice.py) | Main camera, dialogue, tool detection and speech orchestration |
| [koma.py](koma.py), [brain.py](brain.py) | Model client, frame encoding, audio helpers and request classification |
| [yolo_trt.py](yolo_trt.py), [yolo_view.py](yolo_view.py) | TensorRT object detection and camera debugging |
| [wake_listener.py](wake_listener.py), [tts_worker.py](tts_worker.py) | Offline speech input and output |
| [KomaRAG/](KomaRAG/) | Active public fictional-world corpus, prototype facts and glossary |
| [tool_prompts/](tool_prompts/), [welcome.txt](welcome.txt) | Scripted interactions and introduction |
| [KOMA_Full_Pipeline/](KOMA_Full_Pipeline/) | Runtime architecture and setup dependencies |
| [safety-rag/](safety-rag/) | Earlier workplace-safety retrieval experiments |
| [bench_models.py](bench_models.py), [compare_models.py](compare_models.py), [tests/](tests/) | Benchmarking and model comparison |
| [QWEN_PIPER.md](QWEN_PIPER.md), [REFERENCES.md](REFERENCES.md) | Alternative pipeline and research references |

## About

I design and build custom edge-AI installations, prototypes and interactive exhibits. I'm interested in how local computation can give artists, designers and the people using their creations more control over intelligent systems.

If you're interested in collaborating or bringing local AI to an exhibition, feel free to [get in touch on LinkedIn](https://www.linkedin.com/in/jason-reiber-997223199/).

[Jason Reiber — portfolio and selected projects](https://jreiber1029.github.io/)
