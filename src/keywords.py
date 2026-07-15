from transformers import T5ForConditionalGeneration, T5Tokenizer
import torch
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = T5ForConditionalGeneration.from_pretrained(os.path.join(BASE_DIR, "models/keywords-model/final"))
tokenizer = T5Tokenizer.from_pretrained(os.path.join(BASE_DIR, "models/keywords-model/final"))

model = model.to(device)

def extract_keywords(text):
    inputs = tokenizer("extract keywords: " + text, return_tensors="pt",
                       max_length=512, truncation=True).to(device)
    outputs = model.generate(
        **inputs,
        max_length=128,
        min_length=5,
        num_beams=4,
        early_stopping=True,
        no_repeat_ngram_size=2
    )
    keywords = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return [kw.strip() for kw in keywords.split(",")]