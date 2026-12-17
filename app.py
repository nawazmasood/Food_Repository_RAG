"""Pakistan Food Composition RAG: Groq + FAISS + fastembed + Gradio."""
import base64, glob, io, json, os, re, sys, time

import faiss
import gradio as gr
import numpy as np
import pypdfium2 as pdfium
from fastembed import TextEmbedding
from groq import BadRequestError, Groq, RateLimitError

KEY = os.environ.get("GROQ_API_KEY") or sys.exit("Set GROQ_API_KEY first.")
client = Groq(api_key=KEY, max_retries=3)
CHAT_MODEL = os.environ.get("CHAT_MODEL", "openai/gpt-oss-120b")
VISION_MODEL = os.environ.get("VISION_MODEL", "qwen/qwen3.8-27b")
CACHE = "ocr_data.json"

# PDF page numbers (1-based). Food tables are spreads: odd page + next page.
LEFT = list(range(13, 46, 2))
RIGHT = [p + 1 for p in LEFT]
TEXT = [2, 3, 4, 9, 10, 11, 42, 48, 49, 50, 51, 52, 54, 55, 56, 57, 58,
        60, 61, 62, 63, 64, 65, 66, 67]
TEXT = [p for p in TEXT if p not in LEFT + RIGHT] + [48, 49, 50, 51, 52]
PAGES = sorted(set(LEFT + RIGHT + TEXT))

LEFT_COLS = ["Energy kcal", "Moisture g", "Protein g", "Fat g",
             "Carbohydrate g", "Fibre g", "Ash g"]
RIGHT_COLS = ["Calcium mg", "Phosphorus mg", "Iron mg", "Zinc mg", "Iodine ppm",
              "Thiamin mg", "Riboflavin mg", "Niacin mg", "Vitamin C mg",
              "Beta-carotene mcg", "Vitamin A RE", "Cholesterol mg"]

PROMPTS = {
    "left": "Transcribe every food row of this table. One line per row, fields "
            "separated by |: SrNo|English|Urdu|Scientific|Energy|Moisture|Protein|"
            "Fat|Carbohydrate|Fibre|Ash. First line: CATEGORY|<section heading>. "
            "Copy numbers exactly, keep '-' and empty fields. No other text.",
    "right": "Transcribe every row of this table. One line per row, fields "
             "separated by |: SrNo|Calcium|Phosphorus|Iron|Zn|Iodine|Thiamin|"
             "Riboflavin|Niacin|VitC|BetaCarotene|VitA|Cholesterol. "
             "Copy numbers exactly, keep '-'. No other text.",
    "text": "Transcribe all text on this page as plain text. Keep each dish name "
            "with its ingredients and values. No commentary.",
}


def ocr_page(pdf, number):
    image = pdf[number - 1].render(scale=1.6).to_pil().convert("RGB")
    image.thumbnail((1400, 1400))
    buf = io.BytesIO()
    image.save(buf, "JPEG", quality=80)
    url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    kind = "left" if number in LEFT else "right" if number in RIGHT else "text"
    args = dict(model=VISION_MODEL, temperature=0, max_completion_tokens=3000,
                messages=[{"role": "user", "content": [
                    {"type": "text", "text": PROMPTS[kind]},
                    {"type": "image_url", "image_url": {"url": url}}]}])
    extra = {"reasoning_effort": "none"}
    while True:
        try:
            reply = client.chat.completions.create(**args, extra_body=extra)
            text = reply.choices[0].message.content or ""
            return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
        except BadRequestError:
            if not extra:
                raise
            extra = {}
        except RateLimitError as err:
            if "per day" in str(err):
                sys.exit("Groq daily limit reached. Progress is saved; rerun later.")
            print("Rate limit, waiting 60s...", flush=True)
            time.sleep(60)


def load_pages():
    pages = {}
    if os.path.exists(CACHE):
        with open(CACHE, encoding="utf-8") as f:
            pages = json.load(f)
    missing = [p for p in PAGES if str(p) not in pages]
    if not missing:
        return pages
    if "RENDER" in os.environ:
        sys.exit(f"{CACHE} is missing or incomplete. Create it in Colab and upload it.")
    pdfs = glob.glob("*.pdf") or sys.exit("Put the PDF next to app.py.")
    pdf = pdfium.PdfDocument(pdfs[0])
    for i, number in enumerate(missing, 1):
        print(f"OCR page {number} ({i}/{len(missing)})", flush=True)
        pages[str(number)] = ocr_page(pdf, number)
        with open(CACHE, "w", encoding="utf-8") as f:
            json.dump(pages, f, ensure_ascii=False, indent=1)
    return pages


def rows(text):
    for line in text.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        sr = cells[0].rstrip(".")
        if sr.isdigit():
            yield int(sr), cells[1:]


def build_data(pages):
    foods, chunks = {}, []
    for left, right in zip(LEFT, RIGHT):
        head = re.search(r"CATEGORY\s*\|\s*(.+)", pages[str(left)])
        category = head.group(1).strip(" |") if head else ""
        for sr, c in rows(pages[str(left)]):
            if len(c) >= 10:
                foods[sr] = {"Sr": sr, "Category": category, "Name": c[0],
                             "Urdu": c[1], "Scientific": c[2],
                             **dict(zip(LEFT_COLS, c[3:10]))}
        for sr, c in rows(pages[str(right)]):
            if sr in foods:
                foods[sr].update(zip(RIGHT_COLS, c))
    for food in foods.values():
        body = "; ".join(f"{k}: {v}" for k, v in food.items())
        chunks.append(f"Per 100 g edible portion. {body} (table pages)")
    for number in sorted(set(TEXT)):
        text = pages[str(number)]
        for start in range(0, len(text), 900):
            chunks.append(f"[PDF page {number}] {text[start:start + 1100]}")
    print(f"Parsed {len(foods)} foods (expected 198), {len(chunks)} chunks.")
    return list(foods.values()), chunks


foods, chunks = build_data(load_pages())
embedder = TextEmbedding("BAAI/bge-small-en-v1.5", threads=1)


def embed(texts):
    vectors = np.array(list(embedder.embed(texts, batch_size=16)), dtype="float32")
    faiss.normalize_L2(vectors)
    return vectors


vectors = embed(chunks)  # embeddings are created on every startup
index = faiss.IndexFlatIP(vectors.shape[1])
index.add(vectors)

NUTRIENTS = {"energy": "Energy kcal", "calorie": "Energy kcal", "protein": "Protein g",
             "fat": "Fat g", "carb": "Carbohydrate g", "fib": "Fibre g",
             "calcium": "Calcium mg", "phosphorus": "Phosphorus mg", "iron": "Iron mg",
             "zinc": "Zinc mg", "iodine": "Iodine ppm", "vitamin c": "Vitamin C mg",
             "vitamin a": "Vitamin A RE", "carotene": "Beta-carotene mcg",
             "cholesterol": "Cholesterol mg", "moisture": "Moisture g",
             "niacin": "Niacin mg", "thiamin": "Thiamin mg", "riboflavin": "Riboflavin mg"}


def number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def rankings(question):
    """Vector search cannot sort, so compute highest/lowest lists in Python."""
    q = question.lower()
    if not re.search(r"high|low|most|least|rich|top|best|max|min|source", q):
        return ""
    groups = ["cereal", "legume", "vegetable", "root", "spice", "fruit", "nut",
              "dairy", "meat", "fish", "egg", "oil", "sweet"]
    wanted = [g for g in groups if re.search(rf"\b{g}", q)]
    pool = [f for f in foods
            if not wanted or any(g in f["Category"].lower() for g in wanted)]
    reverse = not re.search(r"low|least|min", q)
    out = []
    for column in {col for word, col in NUTRIENTS.items() if word in q}:
        valid = [f for f in pool if number(f.get(column)) is not None]
        valid.sort(key=lambda f: number(f[column]), reverse=reverse)
        listing = ", ".join(f"{f['Name']} ({f['Urdu']}) {f[column]}" for f in valid[:12])
        out.append(f"{'Highest' if reverse else 'Lowest'} {column} per 100 g: {listing}")
    return "\n".join(out)


SYSTEM = """You answer questions using the Food Composition Table for Pakistan (2001).
Use only the CONTEXT for facts and numbers. Values are per 100 g edible portion unless
stated. Show your arithmetic for other portions. If the context lacks the answer, say so.
Reply in the user's language. This is reference data, not medical advice."""


def answer(message, history):
    previous = [m["content"] for m in history
                if isinstance(m, dict) and m["role"] == "user"]
    query = " ".join([str(p) for p in previous[-1:]] + [message])
    _, ids = index.search(embed([query]), 8)
    context = rankings(message) + "\n" + "\n".join(chunks[i] for i in ids[0] if i >= 0)
    try:
        reply = client.chat.completions.create(
            model=CHAT_MODEL, temperature=0.1, max_completion_tokens=1500,
            messages=[{"role": "system", "content": SYSTEM},
                      {"role": "user",
                       "content": f"CONTEXT:\n{context}\n\nQUESTION: {query}"}])
        return reply.choices[0].message.content
    except RateLimitError:
        return "Groq free-tier limit reached. Please try again in a minute."


demo = gr.ChatInterface(
    answer, title="Pakistan Food Composition Assistant",
    description="Ask about nutrients, comparisons, weaning foods and traditional dishes.",
    examples=["How much protein is in 100 g of chana?",
              "Which fruit is highest in vitamin C?",
              "Compare chapati and parata", "How is haleem prepared?"])

demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)),
            share="RENDER" not in os.environ)
