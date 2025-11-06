import os
from huggingface_hub import InferenceClient
from dotenv import load_dotenv

load_dotenv() 

client = InferenceClient(
    provider="fal-ai",
    api_key=os.getenv('HF_API_KEY'),
)

# output is a PIL.Image object
image = client.text_to_image(
    'Image of Earth Taken from Moon',
    model="black-forest-labs/FLUX.1-dev",
)

image.show()
image.save("output.png")