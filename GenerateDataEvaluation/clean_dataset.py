import os
import json
import time
from dotenv import load_dotenv
from google import genai
from pydantic import BaseModel

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env file")

client = genai.Client(api_key=api_key)

# Actualizado para usar Gemma
MODELO_GEMINI = 'gemma-4-31b-it'

class RelevanceFilter(BaseModel):
    delete_entire_query: bool
    indices_to_delete: list[int]

def evaluate_documents_gemini(user_query, documents, max_retries=5):
    if not documents:
        return {"delete_entire_query": True, "indices_to_delete": []}

    evaluation_text = f"User Query: '{user_query}'\n\nRetrieved Documents:\n"
    for i, doc in enumerate(documents):
        evaluation_text += f"[{i}] Title: {doc.get('titulo')}\nAbstract: {doc.get('abstract')}\n\n"

    prompt = f"""
    You are an expert academic research evaluator. Evaluate the relevance of the retrieved documents for the user query.
    
    Rules:
    - If a document's title and abstract DO NOT provide direct, useful context or relevant scientific background to the user query, mark it as irrelevant noise.
    - Identify the exact zero-based indices (0, 1, 2, etc.) of all irrelevant/noisy documents.
    - If NONE of the documents are relevant to the user query, set 'delete_entire_query' to true.
    
    {evaluation_text}
    """

    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=MODELO_GEMINI,
                contents=prompt,
                config={
                    "response_mime_type": "application/json",
                    "response_schema": RelevanceFilter,
                    "temperature": 0.0
                },
            )
            
            # 1. Intentar usar el parseo nativo de Pydantic del SDK
            if response.parsed:
                return response.parsed.model_dump()
            
            # 2. Fallback: Limpiar el texto si Gemma devuelve Markdown o caracteres extra
            clean_json = response.text.strip().removeprefix("```json").removesuffix("```").strip()
            return json.loads(clean_json)
            
        except Exception as e:
            err_msg = str(e)
            
            # 3. Manejo de errores ampliado (timeouts, JSON roto, rate limits)
            if "429" in err_msg or "RESOURCE_EXHAUSTED" in err_msg:
                wait_time = (attempt + 1) * 15
                print(f"  [!] Rate limit (429). Waiting {wait_time}s before retry (Attempt {attempt+1}/{max_retries})...")
            else:
                wait_time = 5  # Espera corta para errores de red o errores de parseo
                print(f"  [!] Error detectado: {err_msg[:100]}... Esperando {wait_time}s (Intento {attempt+1}/{max_retries}).")
            
            time.sleep(wait_time)

    return None

# --- Main Execution ---
INPUT_FILE = 'dataset_papers_crudos.json'
OUTPUT_FILE = 'dataset_limpio_estricto.json'

with open(INPUT_FILE, 'r', encoding='utf-8') as f:
    raw_dataset = json.load(f)

filtered_dataset = []
processed_queries = set()

# PUNTO DE CONTROL: Cargar progreso recortado
if os.path.exists(OUTPUT_FILE):
    print(f"[*] Found existing output file: {OUTPUT_FILE}")
    try:
        with open(OUTPUT_FILE, 'r', encoding='utf-8') as f:
            filtered_dataset = json.load(f)
            processed_queries = {item["query_usuario"] for item in filtered_dataset}
        print(f"[*] Checkpoint loaded. {len(processed_queries)} valid queries ready in memory.")
    except json.JSONDecodeError:
        print("[!] Output file was corrupted. Starting fresh.")

total_queries = len(raw_dataset)
print(f"[*] Starting automated relevance filter using {MODELO_GEMINI} for {total_queries} queries...")

for idx, record in enumerate(raw_dataset):
    query = record.get("query_usuario", "")
    documents = record.get("documentos_recuperados", [])
    
    if query in processed_queries:
        continue

    print(f"\n[{idx+1}/{total_queries}] Analyzing: '{query}'")
    
    eval_result = evaluate_documents_gemini(query, documents)
    
    if eval_result is None:
        print("  [!] Skipping query due to persistent API error.")
        continue

    if eval_result.get("delete_entire_query"):
        print("  -> Entire query marked as irrelevant. Dropping record.")
        processed_queries.add(query)
        continue
    
    noise_indices = eval_result.get("indices_to_delete", [])
    if noise_indices:
        print(f"  -> Dropping documents at indices: {noise_indices}")
    else:
        print("  -> All documents are relevant.")

    clean_documents = []
    for i, doc in enumerate(documents):
        if i not in noise_indices:
            clean_documents.append({
                "titulo": doc.get("titulo"),
                "abstract": doc.get("abstract")
            })
    
    if clean_documents:
        filtered_dataset.append({
            "query_usuario": query,
            "documentos_recuperados": clean_documents
        })
    
    processed_queries.add(query)

    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(filtered_dataset, f, indent=4, ensure_ascii=False)
    
    print(f"  [*] Progress saved to {OUTPUT_FILE}")
    
    # Pausa de 13s para no superar peticiones por minuto
    time.sleep(13)

print(f"\n[+] Processing complete. Cleaned dataset saved to {OUTPUT_FILE}.")