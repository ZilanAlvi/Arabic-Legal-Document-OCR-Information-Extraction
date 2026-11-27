
# Arabic Legal Document OCR & Information Extraction

A Vision-Language Model (VLM) fine-tuned for OCR and structured information extraction from complex Arabic legal documents using **Gemma 3 4B IT** and **LoRA**.

## Overview

This project focuses on extracting textual and structural information from scanned Arabic legal documents, including low-quality document images.

The fine-tuned model processes document images and generates structured JSON containing extracted information.

### Key Features

- Arabic legal document OCR.
- Structured information extraction in JSON format.
- Multimodal document understanding using Gemma 3.
- Image preprocessing for improved OCR input quality.
- LoRA-based fine-tuning.
- Local inference using Hugging Face Transformers.
- High-performance inference using vLLM.
- OpenAI-compatible API serving.

## Model Information

| Component | Details |
|---|---|
| Base Model | Google Gemma 3 4B IT |
| Fine-tuned Model | Arabic Legal Documents OCR 1.0 |
| Architecture | Vision-Language Model |
| Fine-tuning Method | LoRA |
| Model Framework | Hugging Face Transformers |
| Adapter Framework | PEFT |
| Inference Framework | Transformers / vLLM |
| Output Format | Structured JSON |



## Technology Stack

- Python
- PyTorch
- Hugging Face Transformers
- Gemma 3
- PEFT
- LoRA
- vLLM
- Pillow (PIL)
- JSON Repair

## Project Workflow

1. **Document Input:** Accept scanned Arabic legal document images.
2. **Image Preprocessing:** Convert images to grayscale, resize them, and enhance contrast.
3. **Visual Understanding:** Process document images using the fine-tuned Gemma 3 model.
4. **Information Extraction:** Generate OCR text and structured document information.
5. **JSON Processing:** Parse and repair generated JSON output.
6. **Deployment:** Run inference locally or serve the model through a vLLM API.

## Image Preprocessing

The project applies the following preprocessing operations:

- Convert document images to grayscale.
- Resize images to a maximum width of 1024 pixels while preserving aspect ratio.
- Enhance image contrast by a factor of 1.5.

```python
import base64
from io import BytesIO
from PIL import Image, ImageEnhance

def preprocess_image(
    image_path,
    max_width=1024,
    do_enhance=True,
    return_base64=False
):
    image = Image.open(image_path)

    # Convert to grayscale
    image = image.convert("L")

    # Resize while preserving aspect ratio
    if image.width > max_width:
        ratio = max_width / float(image.width)
        new_height = int(image.height * ratio)

        image = image.resize(
            (max_width, new_height),
            Image.LANCZOS
        )

    # Enhance contrast
    if do_enhance:
        image = ImageEnhance.Contrast(image).enhance(1.5)

    if return_base64:
        buffer = BytesIO()
        image.save(
            buffer,
            format="JPEG",
            quality=95,
            optimize=True
        )

        encoded = base64.b64encode(
            buffer.getvalue()
        ).decode("utf-8")

        return f"data:image/jpeg;base64,{encoded}"

    return image
```

## Installation

### Transformers

```bash
pip install transformers==4.57.6
pip install optimum==1.26.0
pip install accelerate==1.8.0
pip install peft==0.17.0
pip install json-repair
pip install Pillow
```

### vLLM

```bash
pip install transformers==4.57.6
pip install optimum==1.26.0
pip install datasets==4.4.0

pip install torch==2.8.0
pip install torchvision==0.23
pip install torchaudio==2.8.0

pip install vllm==0.15.0
pip install json-repair
```

## Inference Using Transformers

```python
import torch
import json_repair

from transformers import (
    AutoProcessor,
    Gemma3ForConditionalGeneration
)

model_id = "bakrianoo/arabic-legal-documents-ocr-1.0"

# Load model
model = Gemma3ForConditionalGeneration.from_pretrained(
    model_id,
    device_map="auto",
    torch_dtype=torch.bfloat16
)

processor = AutoProcessor.from_pretrained(model_id)

# Preprocess document image
image = preprocess_image(
    "document.jpg",
    return_base64=False
)

# Prepare multimodal input
messages = [
    {
        "role": "user",
        "content": [
            {
                "type": "image",
                "image": image
            },
            {
                "type": "text",
                "text": "Extract details to JSON."
            }
        ]
    }
]

# Prepare inputs
inputs = processor.apply_chat_template(
    messages,
    add_generation_prompt=True,
    return_tensors="pt"
).to(model.device)

# Generate output
outputs = model.generate(
    **inputs,
    max_new_tokens=2048
)

# Decode response
raw_output = processor.decode(
    outputs[0],
    skip_special_tokens=True
)

# Parse generated JSON
structured_output = json_repair.loads(raw_output)

print(structured_output)
```

## Inference Using vLLM

The model can also be served through a vLLM OpenAI-compatible API.

### Start the Server

```bash
vllm serve "bakrianoo/arabic-legal-documents-ocr-1.0" \
    --dtype bfloat16 \
    --gpu_memory_utilization 0.8 \
    --enable-chunked-prefill \
    --allowed-local-media-path "/workspace/"
```

The API server is available at:

```text
http://localhost:8000/v1
```

### API Inference

```python
from openai import OpenAI
import json_repair

client = OpenAI(
    api_key="any",
    base_url="http://localhost:8000/v1"
)

# Convert document image to Base64
image_base64 = preprocess_image(
    "document.jpg",
    return_base64=True
)

response = client.chat.completions.create(
    model="bakrianoo/arabic-legal-documents-ocr-1.0",
    messages=[
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": image_base64
                    }
                },
                {
                    "type": "text",
                    "text": "Extract details to JSON."
                }
            ]
        }
    ]
)

# Parse response
result = json_repair.loads(
    response.choices[0].message.content
)

print(result)
```



## Notes

- GPU support is recommended for model inference.
- BF16 requires compatible hardware.
- JSON repair helps recover malformed JSON but does not validate the factual correctness of extracted information.
- OCR accuracy should be evaluated separately using appropriate metrics such as Character Error Rate (CER) and Word Error Rate (WER).

## Acknowledgements

Built upon Google's Gemma 3 vision-language architecture and the Hugging Face ecosystem.
