import os
import spaces

os.environ["GRADIO_SSR_MODE"] = "false"

import gradio as gr
from google import genai
from google.genai import types


api_key = (
    os.getenv("GEMINI_API_KEY")
    or os.getenv("Gemini_API_Key")
)


client = genai.Client(api_key=api_key) if api_key else None

print("Starting Simple Chatbot...")
print("Gemini API key configured:", bool(api_key))


@spaces.GPU
def simple_llm(prompt, persona):

    if not prompt or not prompt.strip():
        return "Please enter a prompt."

    if not client:
        return (
            "Gemini API key is missing. "
            "Please configure GEMINI_API_KEY "
            "in Hugging Face Secrets."
        )

    try:
        response = client.models.generate_content(
            model="gemini-3.6-flash",
            config=types.GenerateContentConfig(
                system_instruction=(
                    f"You are a helpful, intelligent, accurate, "
                    f"and {persona} AI assistant."
                ),
                temperature=0.6,
                max_output_tokens=1500
            ),
            contents=prompt
        )

        return response.text or "No response generated."

    except Exception as e:
        print("Gemini API Error:", repr(e))
        return f"Error: {str(e)}"


demo = gr.Interface(
    fn=simple_llm,
    inputs=[
        gr.Textbox(
            label="Prompt",
            lines=3,
            placeholder="Enter prompt..."
        ),
        gr.Radio(
            label="Persona",
            choices=["Friendly", "Professional"],
            value="Friendly"
        )
    ],
    outputs=gr.Textbox(
        label="Response",
        lines=10
    ),
    title="Simple Chatbot",
    description="Helpful, Intelligent AI Assistant"
)


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        ssr_mode=False
    )
