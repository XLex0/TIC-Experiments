import os
import json
import time
from dotenv import load_dotenv
from google import genai
from pydantic import BaseModel, Field

# Cargar variables de entorno
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("GEMINI_API_KEY no encontrada en el archivo .env")

client = genai.Client(api_key=api_key)

# Modelo configurado para alto rendimiento y ventana de contexto larga
MODELO_LLM = 'gemini-3.6-flash'

# --- Definición del Esquema (Structured Outputs) ---
class SyntheticEvaluation(BaseModel):
    pregunta_qg: str = Field(
        description="Pregunta analítica que requiere síntesis, comparación o extracción profunda."
    )
    respuesta_ideal_qa: str = Field(
        description="Respuesta rigurosa basada estrictamente en los documentos provistos."
    )
    fuente_principal: str = Field(
        description="Atribución explícita, ej. 'Doc 1: [Título]' o 'Síntesis Doc 1 y Doc 2'."
    )
    docs_utilizados: list[int] = Field(
        description="Lista de IDs de los documentos utilizados para la respuesta, ej. [1, 2]."
    )

class GeneracionQA(BaseModel):
    query_procesada: str = Field(
        description="La query reformulada en español, ya sea como pregunta natural o como búsqueda de palabras clave."
    )
    evaluaciones_sinteticas: list[SyntheticEvaluation] = Field(
        description="Lista de exactamente 3 pares de evaluación QG/QA."
    )

# --- Función de Procesamiento con LLM ---
def generar_pares_qa(query, documentos, estilo_query, max_retries=5):
    # Formatear el contexto para el LLM
    contexto_texto = f"Query Original (rígida): '{query}'\n\nDocumentos Recuperados:\n"
    for i, doc in enumerate(documentos, start=1):
        contexto_texto += f"[Doc {i}] Título: {doc.get('titulo')}\nAbstract: {doc.get('abstract')}\n\n"

    # Instrucción dinámica controlada por Python (50% conversacional / 50% keyword)
    if estilo_query == "conversacional":
        instruccion_query = "2. Humanización Mixta (Realismo Técnico): Convierte la 'Query Original' rígida en una pregunta natural y conversacional en español (ej. '¿Cómo funciona el fine-tuning en...'). Conserva la jerga técnica, algoritmos y acrónimos en INGLÉS."
    else:
        instruccion_query = "2. Búsqueda por Palabras Clave (Keywords): Mantén la 'query_procesada' como una cadena de palabras clave para un buscador (SIN pronombres, SIN signos de interrogación). Traduce el contexto general al español, pero mantén los términos técnicos en inglés (ej. 'técnicas fine-tuning LLM optimización'). NO la conviertas en una oración humana."

    prompt = f"""
    Eres un ingeniero experto en IA diseñando un dataset 'Ground Truth' para evaluar un sistema RAG (Retrieval-Augmented Generation).
    Tu tarea es procesar la query original y los documentos asociados para generar preguntas y respuestas sintéticas de alta calidad.

    INSTRUCCIONES:
    1. Cross-Lingual (Inglés a Español): Los documentos provistos están en INGLÉS. Analízalos en su idioma original, pero genera la estructura de salida y las respuestas en ESPAÑOL fluido.
    {instruccion_query}
    3. Síntesis (Multi-Document QG/QA): Analiza los abstracts provistos. Genera EXACTAMENTE 3 pares de pregunta/respuesta.
       - Las preguntas deben ser analíticas: busca relaciones, contrastes, complementariedades o comparaciones.
       - Las respuestas deben ser exhaustivas, rigurosas y basadas ESTRICTAMENTE en la información de los abstracts. Cero conocimiento externo. Conserva la terminología técnica en inglés dentro de tus respuestas en español.
    4. Atribución: Identifica de qué documento(s) proviene la respuesta (usando los IDs numéricos provistos). No traduzcas los títulos de los documentos.

    CONTEXTO:
    {contexto_texto}
    """

    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=MODELO_LLM,
                contents=prompt,
                config={
                    "response_mime_type": "application/json",
                    "response_schema": GeneracionQA,
                    "temperature": 0.1 # Temperatura muy baja para asegurar fidelidad extrema al texto base
                },
            )
            
            # 1. Parseo estricto Pydantic (Recomendado)
            if response.parsed:
                return response.parsed.model_dump()
            
            # 2. Fallback de limpieza Markdown si falla el parseo nativo
            clean_json = response.text.strip().removeprefix("```json").removesuffix("```").strip()
            return json.loads(clean_json)
            
        except Exception as e:
            err_msg = str(e)
            if "429" in err_msg or "RESOURCE_EXHAUSTED" in err_msg:
                wait_time = (attempt + 1) * 10
                print(f"  [!] Rate limit (429). Esperando {wait_time}s (Intento {attempt+1}/{max_retries})...")
            else:
                wait_time = 5
                print(f"  [!] Error detectado: {err_msg[:100]}... Esperando {wait_time}s (Intento {attempt+1}/{max_retries}).")
            
            time.sleep(wait_time)

    return None

# --- Pipeline Principal ---
INPUT_FILE = 'dataset_limpio_estricto.json'
OUTPUT_FILE = 'dataset_qg_qa_sintetico.json'

with open(INPUT_FILE, 'r', encoding='utf-8') as f:
    raw_dataset = json.load(f)

dataset_final = []
processed_queries = set()

# Sistema de Checkpoint (Guardado incremental seguro)
if os.path.exists(OUTPUT_FILE):
    print(f"[*] Encontrado archivo de salida: {OUTPUT_FILE}")
    try:
        with open(OUTPUT_FILE, 'r', encoding='utf-8') as f:
            dataset_final = json.load(f)
            processed_queries = {item["query_original"] for item in dataset_final}
        print(f"[*] Checkpoint cargado. {len(processed_queries)} queries ya procesadas en memoria.")
    except json.JSONDecodeError:
        print("[!] El archivo de salida estaba corrupto. Empezando de cero.")

total_queries = len(raw_dataset)
print(f"[*] Iniciando generación de Ground Truth QG/QA con {MODELO_LLM} para {total_queries} queries...")

for idx, record in enumerate(raw_dataset):
    query_original = record.get("query_usuario", "")
    documentos = record.get("documentos_recuperados", [])
    
    if not documentos:
        continue

    # Saltar si ya está procesada (Checkpoint)
    if query_original in processed_queries:
        continue

    # Alternar: 50% Conversacional (índices pares), 50% Palabras Clave (índices impares)
    estilo_actual = "conversacional" if idx % 2 == 0 else "keyword"
    
    print(f"\n[{idx+1}/{total_queries}] Procesando ({estilo_actual}): '{query_original}'")
    
    resultado_llm = generar_pares_qa(query_original, documentos, estilo_actual)
    
    if resultado_llm is None:
        print("  [!] Saltando query debido a un error persistente en la API.")
        continue

    # Mapeo de los documentos fuente respetando el id base 1
    documentos_fuente = []
    for i, doc in enumerate(documentos, start=1):
        documentos_fuente.append({
            "doc_id": i,
            "titulo": doc.get("titulo"),
            "abstract": doc.get("abstract")
        })

    # Construcción final del registro
    registro_final = {
        "query_original": query_original,
        "query_procesada": resultado_llm.get("query_procesada", ""),
        "estilo_query": estilo_actual, # Guardamos el estilo por si necesitas segmentar métricas luego
        "documentos_fuente": documentos_fuente,
        "evaluaciones_sinteticas": resultado_llm.get("evaluaciones_sinteticas", [])
    }
    
    dataset_final.append(registro_final)
    processed_queries.add(query_original)

    # Escritura a disco inmediata
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(dataset_final, f, indent=4, ensure_ascii=False)
    
    print(f"  [*] Guardado. Generados {len(resultado_llm.get('evaluaciones_sinteticas', []))} pares QG/QA.")
    
    # Pausa de 3 segundos ideal para tiers con rate limits estables (ej. 1000 RPM)
    time.sleep(3)

print(f"\n[+] Generación sintética completa. Dataset guardado exitosamente en {OUTPUT_FILE}.")