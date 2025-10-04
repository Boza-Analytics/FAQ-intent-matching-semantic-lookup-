from openai import OpenAI
import json, numpy as np, os

client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
MODEL = "text-embedding-3-small"

faqs = json.load(open("faqs.json"))
questions = [f["question"] for f in faqs]

embeddings = client.embeddings.create(model=MODEL, input=questions)
for i, e in enumerate(embeddings.data):
    faqs[i]["embedding"] = e.embedding

np.save("faq_matrix.npy", np.array([f["embedding"] for f in faqs]))
json.dump(faqs, open("faqs_with_embeddings.json", "w"), indent=2)
print("✅ Embeddings saved.")
