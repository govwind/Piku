 <p align="center">
  <img src="https://img.shields.io/badge/ASR_WER-18%25-E53935?style=for-the-badge&labelColor=ececec&logoColor=000000" alt="ASR WER: 18%">
  <img src="https://img.shields.io/badge/TTS_WER-10%25-E53935?style=for-the-badge&labelColor=ececec&logoColor=000000" alt="TTS WER: 10%">
  <img src="https://img.shields.io/badge/E2E_Latency-%3C550_ms-3F51B5?style=for-the-badge&labelColor=ececec&logoColor=000000" alt="End-to-end latency: under 550 ms">
</p>

<p align="center">
  <img width="300" alt="Piku logo" src="https://github.com/user-attachments/assets/72ce47f5-7f64-45b5-89d1-fb8856534b10" />
</p>

<h3 align="center">Real-time Hinglish conversational AI with cascaded speech models</h3>

<br/>

<p align="center">
  <a href="https://youtu.be/1NtJk7uoOV4">
    <img width="300" alt="Piku Demo 1" src="https://github.com/user-attachments/assets/ac4ec93b-b380-4819-9a74-e19fbcc52e26" />
  </a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://youtu.be/1NtJk7uoOV4">
    <img width="300" alt="Piku Demo 2" src="https://github.com/user-attachments/assets/8900fce3-55b1-406c-9e08-8f65b48b97f9" />
  </a>
</p>


# PIKU — CASCADED AUDIO CONVERSATION MODEL

Piku is a real-time conversational AI system built for natural Hinglish voice interactions. It combines state-of-the-art speech recognition, language modeling, and speech synthesis into a cascaded architecture to deliver low-latency, human-like voice conversations.

Built using NVIDIA Nemotron ASR, Gemma 4, and Magpie TTS, Piku is designed to handle multilingual speech, conversational turn-taking, and multiple voice personalities while remaining fully self-hostable.

The system achieves **sub-550 ms end-to-end latency**, including network overhead, with a **65 ms median latency**.

## Key Capabilities

- **Hinglish Speech Understanding**: Custom-trained ASR pipeline using 200 hours of Bollywood film data to better handle Hindi speech and conversational Hinglish.
- **Low-Latency Conversations**: Sub-550 ms end-to-end response latency, with a 65 ms median latency
- **Cascaded Audio Architecture**: Combines NVIDIA Nemotron ASR, Gemma 4, and Magpie TTS for speech-to-speech conversations
- **Multiple Voice Personalities**: Supports different synthetic voices through the Magpie TTS pipeline
- **Smart Turn Detection**: Uses conversational turn detection to identify when a user has finished speaking and enable natural interaction
- **Self-Hosted Deployment**: Docker-based deployment with vLLM for efficient LLM inference and Pipecat for real-time voice API orchestration

## Architecture and Stack

Piku uses a cascaded architecture where incoming speech is transcribed, processed by a language model, and converted back into speech

| Layer | Technology |
|-------|------------|
| Speech Recognition (ASR) | NVIDIA Nemotron ASR |
| Language Model | Gemma 4 |
| Speech Synthesis (TTS) | NVIDIA Magpie TTS |
| LLM Inference | vLLM |
| Real-time Orchestration | Pipecat |
| Deployment | Docker |
| Training Infrastructure | 4 × 40 GB NVIDIA A100 GPUs (DGX) |

## Model Training and Performance
<img width="700"  src="https://github.com/user-attachments/assets/569877e9-7c5f-4243-b206-0bb8691e8710" />


### Automatic Speech Recognition

- Trained the ASR pipeline using **200 hours of Bollywood film audio data**
- Training performed on **4 × 40 GB NVIDIA A100 GPUs** using a DGX system
- Achieved a **18% Word Error Rate (WER)** on Hindi speech

### Text-to-Speech

- Integrated NVIDIA Magpie TTS for natural speech generation
- Supports multiple synthetic voice personalities
- Achieved a **10% WER on clean read speech** 

### End-to-End Latency

- Achieved **less than 550 ms end-to-end latency**, including network overhead
- Recorded a **65 ms median latency**
- Integrated smart turn detection to support natural conversational flow

## How to Deploy

1. Clone the repository:

   ```bash
   git clone https://github.com/govwind/piku.git
   cd piku
   ```

2. Configure the required environment variables and model endpoints.

3. Ensure the required inference infrastructure is available for Gemma 4 and the speech models.

4. Start the containerized deployment using Docker:

   ```bash
   docker compose up --build
   ```

5. Access the real-time voice API exposed through the Pipecat pipeline.

6. Connect a compatible client to start interacting with Piku.



## How It Works

1. **Speech Input**: The user speaks into a connected audio client.
2. **Speech Recognition**: NVIDIA Nemotron ASR converts incoming speech into text.
3. **Language Understanding**: Gemma 4 processes the transcript and generates a conversational response.
4. **Speech Generation**: Magpie TTS converts the generated response into natural speech.
5. **Audio Streaming**: Pipecat orchestrates the pipeline and streams the generated audio back to the client.

## Performance Highlights

| Metric | Result |
|--------|--------|
| ASR WER (Hindi speech) | 18% |
| TTS WER (clean read speech) | 10% |
| End-to-end latency | <550 ms |
| Median latency | 65 ms |
| ASR training data | 200 hours |
| Training hardware | 4 × 40 GB A100 GPUs |

## Built for Real-Time Voice AI

Piku focuses on making conversational AI more accessible for multilingual voice interactions, particularly Hinglish and Hindi speech.

By combining custom ASR training, efficient LLM inference, and real-time audio orchestration, Piku demonstrates how cascaded speech models can power responsive, self-hosted conversational experiences.

## Tech Stack

**PyTorch · NVIDIA Nemotron · Gemma 4 · Magpie TTS · vLLM · Pipecat · Docker**

## License

See the repository for licensing information.
