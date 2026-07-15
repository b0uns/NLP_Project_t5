import gradio as gr
import sys
import os

sys.path.append(os.path.dirname(__file__))

from src.extract_text import extract_from_pdf, extract_from_audio, extract_from_text
from src.summarize import summarize
from src.keywords import extract_keywords
from src.questions import generate_questions

def process(text_input, file_input):
    # Step 1 - get text from whatever input was given
    if file_input is not None:
        ext = os.path.splitext(file_input.name)[1].lower()
        if ext == ".pdf":
            text = extract_from_pdf(file_input.name)
        elif ext in [".mp3", ".wav", ".m4a"]:
            text = extract_from_audio(file_input.name)
        else:
            text = extract_from_text(open(file_input.name).read())
    elif text_input.strip():
        text = extract_from_text(text_input)
    else:
        return "Please provide text or upload a file.", "", ""

    # Step 2 - run all three models
    summary   = summarize(text)
    keywords  = extract_keywords(text)
    questions = generate_questions(text)

    # Step 3 - format output
    keywords_str  = "\n".join([f"• {kw}" for kw in keywords])
    questions_str = "\n".join([f"{i+1}. {q}" for i, q in enumerate(questions)])

    return summary, keywords_str, questions_str

# install gradio first: pip install gradio
with gr.Blocks(title="Multimodal Learning Assistant") as demo:
    gr.Markdown("# 📚 Multimodal Learning Assistant")
    gr.Markdown("Upload a PDF, audio file, or paste text to get a summary, keywords, and study questions.")

    with gr.Row():
        text_input = gr.Textbox(label="Paste text here", lines=8, placeholder="Paste your lecture notes or article...")
        file_input = gr.File(label="Or upload PDF / Audio", file_types=[".pdf", ".mp3", ".wav", ".m4a"])

    btn = gr.Button("Analyze", variant="primary")

    with gr.Row():
        summary_out   = gr.Textbox(label="Summary", lines=5)
        keywords_out  = gr.Textbox(label="Keywords", lines=5)
        questions_out = gr.Textbox(label="Study Questions", lines=5)

    btn.click(fn=process, inputs=[text_input, file_input], outputs=[summary_out, keywords_out, questions_out])

if __name__ == "__main__":
    demo.launch()