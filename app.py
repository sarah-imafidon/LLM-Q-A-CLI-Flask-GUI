from flask import Flask, render_template, request, redirect, url_for, flash
import os, re
import openai

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET", "devsecretkey")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("Please set the OPENAI_API_KEY environment variable.")
openai.api_key = OPENAI_API_KEY

def preprocess(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"[^\w\s\?]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text

def build_prompt(processed_question: str) -> str:
    prompt = (
        "You are an assistant that answers clearly and concisely.\n"
        f"User question: \"{processed_question}\"\n\n"
        "Provide a short, direct answer. If you need clarification, ask one specific clarifying question."
    )
    return prompt

def call_llm(prompt: str, model: str = "gpt-3.5-turbo") -> str:
    try:
        response = openai.ChatCompletion.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=600,
            temperature=0.2,
            n=1,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"ERROR calling LLM API: {str(e)}"

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        question = request.form.get("question", "").strip()
        if question == "":
            flash("Please enter a question.", "warning")
            return redirect(url_for("index"))

        processed = preprocess(question)
        prompt = build_prompt(processed)
        llm_response = call_llm(prompt)

        return render_template(
            "index.html",
            question=question,
            processed=processed,
            prompt=prompt,
            llm_response=llm_response,
            answer=llm_response
        )

    return render_template("index.html", question=None)

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=int(os.getenv("PORT", 5000)))

