from transformers import pipeline
from diffusers import StableDiffusionPipeline
from PIL import Image
import torch

# =========================
# LOAD MODELS
# =========================

caption_model = pipeline("image-to-text")

gpt2_model = pipeline(
    "text-generation",
    model="gpt2"
)

image_generator = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5"
)

# =========================
# LOAD IMAGE
# =========================

image = Image.open("image.jpg")

# =========================
# GENERATE CAPTION
# =========================

caption = caption_model(image)[0]["generated_text"]

print("\n=== IMAGE CAPTION ===")
print(caption)

# =========================
# EXPAND DESCRIPTION
# =========================

description = gpt2_model(
    caption,
    max_length=80,
    num_return_sequences=1
)[0]["generated_text"]

print("\n=== DESCRIPTION ===")
print(description)

# =========================
# CREATE SUMMARY
# =========================

summary = description[:100] + "..."

print("\n=== SUMMARY ===")
print(summary)

# =========================
# GENERATE NEW IMAGE
# =========================

new_image = image_generator(description).images[0]

new_image.save("generated_image.png")

print("\n✅ New image saved as generated_image.png")