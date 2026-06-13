from flask import Flask, render_template, request
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

app = Flask(__name__)

MODEL_NAME = "google/flan-t5-small"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

@app.route("/", methods=["GET", "POST"])
def home():

    summary = ""

    if request.method == "POST":

        text = request.form.get("input_text", "")

        if text.strip():

            prompt = "summarize: " + text

            inputs = tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=512
            )

            with torch.no_grad():
                outputs = model.generate(
                    inputs["input_ids"],
                    max_new_tokens=80,
                    num_beams=4,
                    early_stopping=True
                )

            summary = tokenizer.decode(
                outputs[0],
                skip_special_tokens=True
            )

    return render_template(
        "index.html",
        summary=summary
    )

if __name__ == "__main__":
    app.run(debug=True)