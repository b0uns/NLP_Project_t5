from transformers import T5ForConditionalGeneration, T5Tokenizer
import torch
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = T5ForConditionalGeneration.from_pretrained(os.path.join(BASE_DIR, "models/questions-model/final"))
tokenizer = T5Tokenizer.from_pretrained(os.path.join(BASE_DIR, "models/questions-model/final"))

model = model.to(device)

def generate_questions(text, num_questions=5):
    sentences = text.split(".")
    sentences = [s.strip() for s in sentences if len(s.strip()) > 20]

    questions = []
    for sentence in sentences[:num_questions]:
        inputs = tokenizer("generate question: " + sentence, return_tensors="pt",
                           max_length=512, truncation=True).to(device)
        outputs = model.generate(
            **inputs,
            max_length=64,
            min_length=5,
            num_beams=4,
            early_stopping=True
        )
        question = tokenizer.decode(outputs[0], skip_special_tokens=True)
        questions.append(question)

    return questions