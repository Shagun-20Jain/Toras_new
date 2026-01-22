#!/usr/bin/env python
# coding: utf-8

# In[1]:


import requests
import xml.etree.ElementTree as ET
from bs4 import BeautifulSoup
import json
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# In[2]:


SITEMAP_URLS = [
    "https://old.torasavigdor.org/sitemap-1.xml",
    "https://torasavigdor.org/question-sitemap.xml"
]


# In[3]:


def parse_sitemap(sitemap_url):
    response = requests.get(sitemap_url, timeout=20)
    response.raise_for_status()

    root = ET.fromstring(response.text)
    urls = []

    for loc in root.findall(".//{http://www.sitemaps.org/schemas/sitemap/0.9}loc"):
        urls.append(loc.text.strip())

    return urls


# In[4]:


def scrape_qa_page(url):
    try:
        r = requests.get(url, timeout=20)
        r.raise_for_status()
        soup = BeautifulSoup(r.text, "lxml")

        text = soup.get_text(separator="\n")
        lines = [l.strip() for l in text.split("\n") if len(l.strip()) > 40]

        if len(lines) < 2:
            return None

        question = lines[0]
        answer = " ".join(lines[1:6])

        return {
            "url": url,
            "question": question,
            "answer": answer,
            "full_text": f"Q: {question} A: {answer}"
        }

    except:
        return None


# In[5]:


def build_knowledge_base(all_urls):
    kb = []

    for i, url in enumerate(all_urls):
        data = scrape_qa_page(url)
        if data:
            kb.append(data)

        if i % 50 == 0:
            print(f"Processed {i}/{len(all_urls)}")

    return kb


# In[6]:


all_urls = []
for sm in SITEMAP_URLS:
    all_urls.extend(parse_sitemap(sm))

knowledge_base = build_knowledge_base(all_urls)

print("KB size:", len(knowledge_base))


# In[7]:


documents = [item["full_text"] for item in knowledge_base]

tfidf_vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=10000
)

tfidf_matrix = tfidf_vectorizer.fit_transform(documents)


# In[8]:


'''
from sentence_transformers import SentenceTransformer
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
embedding_matrix = embedding_model.encode(documents)
'''


# In[9]:


# TF-IDF matrix already acts as sparse index


# In[10]:


def hybrid_search(query, top_k=5):
    query_vec = tfidf_vectorizer.transform([query])
    scores = cosine_similarity(query_vec, tfidf_matrix)[0]

    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []
    for idx in top_indices:
        results.append({
            "score": float(scores[idx]),
            "question": knowledge_base[idx]["question"],
            "answer": knowledge_base[idx]["answer"],
            "url": knowledge_base[idx]["url"]
        })

    return results


# In[11]:


conversation_memory = []

def refine_query(user_query):
    if conversation_memory:
        return conversation_memory[-1] + " " + user_query
    return user_query


# In[12]:


def select_top_documents(query):
    refined_query = refine_query(query)
    results = hybrid_search(refined_query, top_k=3)
    conversation_memory.append(query)
    return results


# In[13]:


def generate_answer(query):
    docs = select_top_documents(query)

    answer = f"Question: {query}\n\nAnswer:\n"
    for d in docs:
        answer += f"\n• {d['answer']}\n(Source: {d['url']})\n"

    return answer


# In[14]:


def confidence_score(results):
    return round(np.mean([r["score"] for r in results]), 3)


# In[15]:


while True:
    user_query = input("\nAsk a question (type exit to stop): ")
    if user_query.lower() == "exit":
        break

    results = select_top_documents(user_query)
    answer = generate_answer(user_query)
    confidence = confidence_score(results)

    print("\n" + answer)
    print("Confidence Score:", confidence)


# In[ ]:


from sentence_transformers import SentenceTransformer
import faiss

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

documents = [item["full_text"] for item in knowledge_base]

embeddings = embedding_model.encode(documents, convert_to_numpy=True)

dimensions = embeddings.shape[1]
faiss.normalize_L2(embeddings)

faiss_index = faiss.IndexFlatIP(dimension)
faiss_index.add(embeddings)


# In[1]:


def faiss_search(query, top_k=5):
    query_embedding = embedding_model.encode([query], convert_to_numpy=True)
    faiss.normalize_L2(query_embedding)

    scores, indices = faiss_index.search(query_embedding, top_k)

    results = []
    for idx, score in zip(indices[0], scores[0]):
        results.append({
            "score": float(score),
            "question": knowledge_base[idx]["question"],
            "answer": knowledge_base[idx]["answer"],
            "url": knowledge_base[idx]["url"]
        })
    return results


# In[2]:


import google.generativeai as genai

genai.configure(api_key="AIzaSyDBqR-DPW2wznl-JEYuCRcUZr54SBlH5Wk")
model = genai.GenerativeModel("gemini-pro")


# In[3]:


def generate_llm_answer(query, docs):
    context = "\n".join([d["answer"] for d in docs])

    prompt = f"""
Answer the question using the context.

Context:
{context}

Question:
{query}
"""

    response = model.generate_content(prompt)
    return response.text


# In[ ]:


from fastapi import FastAPI
from pydantic import BaseModel
from typing import List

app = FastAPI(title="Hybrid RAG Chatbot")

class QueryRequest(BaseModel):
    question: str

class QueryResponse(BaseModel):
    answer: str
    confidence: float
    sources: List[str]

@app.post("/ask", response_model=QueryResponse)
def ask_question(request: QueryRequest):
    docs = faiss_search(request.question, top_k=5)
    answer = generate_llm_answer(request.question, docs)
    confidence = round(sum(d["score"] for d in docs) / len(docs), 3)

    return {
        "answer": answer,
        "confidence": confidence,
        "sources": [d["url"] for d in docs]
    }

