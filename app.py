from flask import Flask, render_template, request, jsonify
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

app = Flask(__name__)

# Carga el modelo y el tokenizer
model_name = "./gptneo-llm"
tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side='left')
model = AutoModelForCausalLM.from_pretrained(model_name)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

def responder(prompt):
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=128,
        padding="max_length"
    )
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)
    with torch.no_grad():
        outputs = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=64,
            pad_token_id=tokenizer.eos_token_id,
            do_sample=True,
            top_p=0.95,
            temperature=0.8,
            num_return_sequences=1
        )
        response_full = tokenizer.decode(outputs[0], skip_special_tokens=True)
        # Extrae solo lo generado después de "Bot:"
        if "Bot:" in response_full:
            response = response_full.split("Bot:")[1].strip()
        else:
            response = response_full
        return response

@app.route("/", methods=["GET", "POST"])
def index():
    return render_template("index.html")

@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json()
    prompt = data.get("prompt", "")
    respuesta = responder(prompt)
    return jsonify({"respuesta": respuesta})

if __name__ == "__main__":
    app.run(debug=True)