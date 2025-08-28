import streamlit as st
import re
from google import genai
from google.genai import types
from PIL import Image
from io import BytesIO
import base64
from config import Gemini_api_key
# Initialize Gemini client
client = genai.Client(api_key=Gemini_api_key)
# Safety check
def is_prompt_safe(prompt: str) -> bool:
    forbidden_keywords = [
        "violence", "gun", "blood", "nude", "porn", "drugs", "hate", "racism",
        "sex", "terror", "abuse", "bomb", "kill", "death", "suicide", "self-harm", "hate_speech"
    ]
    pattern = re.compile(r"|".join(forbidden_keywords), re.IGNORECASE)
    return not pattern.search(prompt)

# Image generation
def generate_image(prompt: str):
    if not is_prompt_safe(prompt):
        return None, "Prompt contains unsafe content."
    try:
        model = "gemini-2.0-flash-preview-image-generation"
        contents = [
            types.Content(
                role="user",
                parts=[types.Part.from_text(prompt)]
            )
        ]

        generate_content_config = types.GenerateContentConfig(
            response_modalities=("IMAGE", "TEXT"),
            response_mime_type="text/plain"
        )
        for chunk in client.models.generate_content_stream(
            model=model,
            contents=contents,
            config=generate_content_config
        ):
            if (
                not chunk.candidates or
                not chunk.candidates[0].content or
                not chunk.candidates[0].content.parts
            ):
                continue

            part = chunk.candidates[0].content.parts[0]
            if hasattr(part, 'inline_data') and part.inline_data and part.inline_data.data:
                image_data = base64.b64decode(part.inline_data.data)
                image = Image.open(BytesIO(image_data))
                return image, None
        return None, "No image was generated."
    except Exception as e:
        return None, f"Error during image generation: {str(e)}"

# Streamlit UI
def main():
    st.set_page_config(page_title="AI Image Generator", layout="centered")
    st.title("Safe Image Generation")
    st.write("Enter a description to generate a realistic and safe image.")

    with st.form(key="image_gen_form"):
        prompt = st.text_area(
            "Image Description", height=120,
            placeholder="Describe the image you want to generate. Be specific for better results."
        )
        submit = st.form_submit_button("Generate Image")

        if submit:
            if not prompt.strip():
                st.warning("Please enter an image description.")
            else:
                with st.spinner("Generating Image..."):
                    image, error = generate_image(prompt.strip())

                if error:
                    st.error(error)
                elif image:
                    st.image(image, caption="Generated Image", use_container_width=True)
                    st.session_state.generated_image = image
                else:
                    st.error("Failed to generate image.")

    if hasattr(st.session_state, "generated_image") and st.session_state.generated_image:
        buf = BytesIO()
        st.session_state.generated_image.save(buf, format="PNG")
        byte_io = buf.getvalue()
        st.download_button(
            label="Download Generated Image",
            data=byte_io,
            file_name="generated_image.png",
            mime="image/png",
            help="Click to download the generated image."
        )

if __name__ == "__main__":
    main()