from transformers import T5ForConditionalGeneration, T5Tokenizer
import torch
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = T5ForConditionalGeneration.from_pretrained(os.path.join(BASE_DIR, "models/summarization-model/final"))
tokenizer = T5Tokenizer.from_pretrained(os.path.join(BASE_DIR, "models/summarization-model/final"))

model = model.to(device)

def summarize(text):
    inputs = tokenizer("summarize: " + text, return_tensors="pt", max_length=512, truncation=True).to(device)
    outputs = model.generate(**inputs, max_length=130, min_length=30)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)