# KOMA — Kit for Offline Maintenance Assistance

**Edge AI for Industrial Safety and Maintenance**

KOMA is a portable, offline multimodal AI research platform built on an NVIDIA Jetson Orin Nano Super. It investigates how vision-language models (VLMs) and retrieval-augmented generation (RAG) can help workers identify potential hazards and access context-specific workplace safety guidance without relying on cloud infrastructure.

The project combines computer vision, local knowledge retrieval, speech recognition, speech synthesis and embedded hardware. It began with practical workplace safety and maintenance experiments and was later adapted into a conversational installation for my master's research into worker autonomy and privacy.

![KOMA, a handmade brown textile and leather toolbox with an integrated camera and electronics enclosure](https://jreiber1029.github.io/images/koma-side-studio.webp)

**Jason Reiber** · [Portfolio](https://jreiber1029.github.io/) · [LinkedIn](https://www.linkedin.com/in/jason-reiber-997223199/)

## Motivation

My experience working in marine maintenance motivated me to explore how AI could support workers in physically demanding environments. Safety information can be difficult to access at the point of work, particularly when connectivity is limited. Sending workplace images and conversations to a remote service also introduces privacy concerns.

KOMA explores whether a portable device can interpret a scene, retrieve relevant technical or safety documentation, and communicate useful information locally. Potential applications include contextual PPE guidance, workplace hazard awareness and hands-free access to equipment manuals. These are research objectives rather than validated industrial capabilities.

## Workplace safety: TensorRT vision-language models and RAG

KOMA's industrial architecture builds on the original [workplace safety RAG prototype](safety-rag/) and the later TensorRT-accelerated multimodal runtime. The design combines Gemma 4 E2B INT8 for visual reasoning with a custom YOLO26 detector for additional object-level context, and retrieves relevant workplace safety guidance from a local vector database.

~~~mermaid
flowchart TD
    A["Camera frame"] --> B["YOLO26 TensorRT"]
    A --> C["Gemma 4 E2B INT8"]
    B -->|"Detected objects and tools"| C
    C --> D["Structured scene assessment"]
    D --> E["Retrieve relevant safety passages"]
    F["Local safety document index"] --> E
    D --> G["Gemma: contextual recommendation"]
    E --> G
    G --> H["Text or Piper voice response"]
~~~

YOLO provides supplementary context about recognised objects and tools, while Gemma interprets the wider scene and relationships between objects. The scene assessment informs retrieval of relevant safety documentation. Gemma then receives the assessment and retrieved source passages to generate a contextual recommendation. This approach combines specialised object detection with multimodal reasoning and domain-specific knowledge rather than relying on any one model alone.

| Component | Implementation |
| --- | --- |
| Visual reasoning and recommendation | Gemma 4 E2B INT8, TensorRT Edge-LLM |
| Additional visual context | Custom YOLO26 object detector, TensorRT |
| Camera acquisition | USB UVC or IMX219 CSI camera |
| Document ingestion | LlamaIndex; 400-token chunks with 50-token overlap |
| Local embeddings | FastEmbed, BAAI/bge-small-en-v1.5 |
| Vector storage | Qdrant, stored locally |
| Retrieval service | Local HTTP endpoint returning source passages and metadata |
| Voice interaction | Faster-whisper speech recognition and Piper speech synthesis |

### Implementation and research status

The Gemma INT8 and YOLO26 TensorRT runtime is implemented in the toolbox, while the original two-pass safety retrieval experiment is available separately. The architecture above describes how these components can be combined for industrial safety assistance; the integrated safety configuration has not yet been validated in real workplaces. The current public conversational configuration uses the exhibition knowledge pack.

- [koma_voice.py](koma_voice.py) — multimodal orchestration and voice interaction.
- [yolo_trt.py](yolo_trt.py) — TensorRT object detection.
- [Full pipeline](KOMA_Full_Pipeline/) — Gemma runtime architecture and dependencies.
- [ingest.py](safety-rag/scripts/ingest.py) — safety document ingestion and vector index creation.
- [rag_server.py](safety-rag/scripts/rag_server.py) — local safety retrieval service.
- [retrieve.py](safety-rag/scripts/retrieve.py) — standalone retrieval testing.
- [Safety documents](safety-rag/documents/) — source material for the prototype.
- [smolvlm_camera.py](safety-rag/scripts/smolvlm_camera.py) — earlier SmolVLM-based proof of concept for conditional retrieval.

## Wearable exposure monitoring

The toolbox was developed alongside the [Personal Protection and Exposure System (PPES)](https://www.hackster.io/JSONR/ppes-personal-protection-and-exposure-system-43fd14), an Arduino-based prototype for environmental sensing and PPE classification. It investigates how physical exposure measurements could complement visual workplace assessment.

![The current wearable prototype with tan leather construction and a chest harness](https://jreiber1029.github.io/images/ppes-current.webp)

## On-device multimodal runtime

The later toolbox implementation runs vision, speech and conversational inference locally. It demonstrates the on-device runtime that was developed after the original safety experiments; its public knowledge pack is configured for the exhibition rather than live safety advice.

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

## Privacy and limitations

KOMA is designed to work without internet access once its models and knowledge bases are installed. The documented voice pipeline processes camera frames and audio locally and keeps a short window of conversation context. The application also produces terminal and server logs; anyone deploying a modified version should review their own logging, camera streaming and retention settings.

The wearable is not supplying live exposure measurements to KOMA in the documented build. Retrieval can help ground a model's answer but does not guarantee accuracy; visual models can miss hazards, and source documents can be incomplete or outdated. KOMA is a research prototype, not a certified safety system or a substitute for professional risk assessment.

## Running the public prototype

### Original safety pipeline

The [safety-rag/](safety-rag/) directory contains the original safety experiments. Install the dependencies listed in its requirements file, configure the machine-specific project paths, ingest the source documents and start the local retrieval server. The camera script also requires a compatible SmolVLM server on port 8080 and an IMX219 camera with the documented GStreamer pipeline. Inspect the linked scripts for configuration details.

### Conversational toolbox

The commands below run the later conversational exhibition prototype, not the original safety pipeline. This repository is a research codebase rather than a packaged application. A Jetson with the matching JetPack, TensorRT, model engines, Python environments and audio dependencies is required for the full hardware pipeline. Some launch scripts refer to machine-specific paths.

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
| [safety-rag/](safety-rag/) | Original workplace-safety VLM and vector retrieval prototype |
| [bench_models.py](bench_models.py), [compare_models.py](compare_models.py), [tests/](tests/) | Benchmarking and model comparison |
| [QWEN_PIPER.md](QWEN_PIPER.md), [REFERENCES.md](REFERENCES.md) | Alternative pipeline and research references |

## Exhibition: Maker Faire Shenzhen 2026

**Exhibited at Booth D06 · 12–13 December 2026**

The installation invited visitors to explore a fictional future in which most people rent their intelligence from cloud providers and ownership of capable local AI has become a privilege. KOMA is the toolbox of a newly qualified TradesMaster. Visitors could question it about that world, its equipment and the technology that makes the physical prototype possible.

For Maker Faire, I also prepared an English and Chinese local directory of exhibits, booth locations, talks and speakers, so KOMA could act as a conversational guide to the event.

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

The checked-in [KomaRAG](KomaRAG/) pack uses separate collections for fictional world knowledge, actual prototype facts and technical definitions. The fictional UK setting in the current public pack is 2070. Its future laws, companies and work arrangements are speculative.

The Maker Faire directory prepared for the installation contains 148 exhibitor profiles, 157 map records, 64 schedule records and 75 speaker records. It is a separate factual collection from the fictional world. The source catalogue and event-specific corpus are not distributed in this repository.

## About

I design and build edge AI systems that combine embedded computing, machine learning and physical prototyping. My interests include industrial maintenance, occupational safety, local multimodal AI and privacy-preserving intelligent systems.

For collaboration or technical enquiries, [get in touch on LinkedIn](https://www.linkedin.com/in/jason-reiber-997223199/).

[Jason Reiber — portfolio and selected projects](https://jreiber1029.github.io/)
