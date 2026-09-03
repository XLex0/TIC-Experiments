import os
import json
import random
import time
import ollama
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

# =====================================================================
# CARGAR VARIABLES DE ENTORNO
# =====================================================================
load_dotenv()  

# =====================================================================
# CONFIGURACIÓN GLOBAL
# =====================================================================
DATASET_FILE = "dataset_qg_qa_sintetico.json"

OLLAMA_MODEL = "qwen2.5:1.5b"
GEMINI_MODEL = "gemini-3.6-flash" 
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# Parámetros ProTeGi
TRAIN_SPLIT = 0.8
STEPS = 4           
BEAM_WIDTH = 2      
BATCH_SIZE = 3      
LIMITES_PALABRAS = [65, 90, 120]  # <--- Bucle de hiperparámetros

# =====================================================================
# 1. ESQUEMAS Y UTILIDADES DE DATOS
# =====================================================================
class EvaluationResult(BaseModel):
    score: float = Field(description="Puntaje de 0.0 a 1.0. Evalúa calidad, rigor y respeto al XML.")
    critique: str = Field(description="Crítica concisa: ¿Rompió el formato de delimitadores? ¿Faltó rigor?")

class MutatedPrompts(BaseModel):
    new_prompts: list[str] = Field(description="Variaciones del prompt, directas y con reglas XML.")

def load_and_split_dataset(filepath, train_ratio=TRAIN_SPLIT, seed=42):
    print(f"Cargando dataset desde {filepath}...")
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    random.seed(seed)
    random.shuffle(data)
    split_idx = int(len(data) * train_ratio)
    return data[:split_idx], data[split_idx:]

# =====================================================================
# 2. INFERENCIA, EVALUACIÓN Y RETRIES (NUEVO)
# =====================================================================
def call_gemini_with_retries(prompt_text, response_schema_class, max_retries=5):
    """Maneja los errores 503/429 con retraso exponencial (2s, 4s, 8s, 16s, 32s)."""
    delay = 2
    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL, 
                contents=prompt_text,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json", 
                    response_schema=response_schema_class, 
                    temperature=0.0 if response_schema_class == EvaluationResult else 0.7
                )
            )
            return response_schema_class.model_validate_json(response.text)
        except Exception as e:
            if attempt < max_retries - 1:
                print(f"    [!] Gemini ocupado/error ({e}). Intento {attempt+1}/{max_retries}. Esperando {delay}s...")
                time.sleep(delay)
                delay *= 2
            else:
                print(f"    [!] Fallo definitivo de Gemini tras {max_retries} intentos: {e}")
                return None

def run_ollama_slm(system_prompt: str, docs_context: str, user_query: str) -> str:
    user_content = f"[BÚSQUEDA DEL USUARIO]\n{user_query}\n\n[DOCUMENTOS RECUPERADOS]\n{docs_context}"
    try:
        res = ollama.chat(
            model=OLLAMA_MODEL, 
            messages=[
                {'role': 'system', 'content': system_prompt},
                {'role': 'user', 'content': user_content}
            ]
        )
        return res['message']['content'].strip()
    except Exception as e:
        print(f"    [!] Error en Ollama: {e}")
        return ""

def evaluate_with_gemini(slm_response: str, expected_qas: str, user_query: str) -> EvaluationResult:
    if not slm_response.strip():
        return EvaluationResult(score=0.0, critique="El SLM no generó ninguna respuesta.")

    judge_prompt = f"""
    Eres un juez evaluando un motor de recomendación para un buscador académico.
    
    [BÚSQUEDA DEL USUARIO]: {user_query}
    [PREGUNTAS/RESPUESTAS IDEALES]: {expected_qas}
    [LO QUE GENERÓ EL SLM]: \n{slm_response}
    
    CRITERIOS DE CALIDAD:
    1. Relevancia y Rigor: ¿Generó preguntas pertinentes y respuestas fieles a los documentos?
    2. FORMATO OBLIGATORIO (CRÍTICO): ¿Usó delimitadores claros (ej. <pregunta> y <respuesta>) para separar cada elemento? 
       - Si generó texto plano sin XML claro, el score DEBE ser menor a 0.3.
    Asigna un score de 0.0 a 1.0 y una crítica.
    """
    result = call_gemini_with_retries(judge_prompt, EvaluationResult)
    if result:
        return result
    return EvaluationResult(score=0.0, critique="Error persistente en API Evaluador.")

def mutate_prompt(current_prompt: str, combined_critique: str, num_candidates: int, limite_palabras: int) -> list[str]:
    mutator_prompt = f"""
    Eres un optimizador de prompts para SLMs en un buscador académico.
    [PROMPT ACTUAL]: "{current_prompt}"
    [ERRORES DEL SLM CON ESTE PROMPT]: "{combined_critique}"
    
    Genera {num_candidates} variaciones del prompt. 
    REGLAS ESTRICTAS:
    1. NO ELIMINES LA REGLA DE FORMATO XML (<pregunta>...</pregunta> y <respuesta>...</respuesta>).
    2. Mantén el prompt conciso (máximo {limite_palabras} palabras).
    """
    result = call_gemini_with_retries(mutator_prompt, MutatedPrompts)
    if result:
        return result.new_prompts
    return [current_prompt]

def apply_length_penalty(score: float, prompt: str, max_words: int, penalty_rate=0.02) -> float:
    word_count = len(prompt.split())
    if word_count > max_words:
        penalty = (word_count - max_words) * penalty_rate
        return max(0.0, score - penalty)
    return score

# =====================================================================
# 3. MANEJO DE CHECKPOINTS
# =====================================================================
def get_checkpoint_name(limite):
    return f"checkpoint_protegi_{limite}w.json"

def save_checkpoint(step, active_prompts, best_prompt, best_score, limite):
    state = {"step": step, "active_prompts": active_prompts, "best_prompt": best_prompt, "best_score": best_score}
    with open(get_checkpoint_name(limite), 'w', encoding='utf-8') as f:
        json.dump(state, f, indent=4, ensure_ascii=False)
    print(f"[*] Checkpoint de {limite} palabras guardado en iteración {step + 1}.")

def load_checkpoint(limite):
    ckpt = get_checkpoint_name(limite)
    if os.path.exists(ckpt):
        with open(ckpt, 'r', encoding='utf-8') as f:
            return json.load(f)
    return None

# =====================================================================
# 4. BUCLE PRINCIPAL PROTEGI Y AUDITORÍA VISUAL (NUEVO)
# =====================================================================
def run_protegi_pipeline(train_data: list, initial_prompt: str, limite_palabras: int):
    state = load_checkpoint(limite_palabras)
    
    if state:
        if state['step'] >= STEPS - 1:
            print(f"\n[+] Optimización para {limite_palabras}w completada previamente.")
            return state['best_prompt']
        print(f"\n[+] Checkpoint {limite_palabras}w encontrado. Reanudando iteración {state['step'] + 2}...")
        start_step, active_prompts, global_best_prompt = state['step'] + 1, state['active_prompts'], state['best_prompt']
    else:
        start_step, active_prompts, global_best_prompt = 0, [initial_prompt], initial_prompt
    
    for step in range(start_step, STEPS):
        print(f"\n{'='*50}\nLIM: {limite_palabras}W | ITERACIÓN {step + 1} / {STEPS}\n{'='*50}")
        scored_candidates = []
        batch = random.sample(train_data, min(BATCH_SIZE, len(train_data)))
        
        for idx_p, prompt in enumerate(active_prompts, 1):
            print(f"  [{idx_p}/{len(active_prompts)}] Evaluando prompt ({len(prompt.split())} palabras)...")
            total_score = 0.0
            critiques = []
            
            for item in batch:
                user_query = item["query_original"]
                docs_context = "\n".join([f"Doc {d['doc_id']}: {d['titulo']} | {d['abstract']}" for d in item["documentos_fuente"]])
                expected_qas = json.dumps(item["evaluaciones_sinteticas"], ensure_ascii=False)
                
                slm_resp = run_ollama_slm(prompt, docs_context, user_query)
                eval_res = evaluate_with_gemini(slm_resp, expected_qas, user_query)
                
                total_score += eval_res.score
                if eval_res.score < 0.8:
                    critiques.append(eval_res.critique)
            
            avg_score = total_score / len(batch)
            final_score = apply_length_penalty(avg_score, prompt, limite_palabras) 
            
            print(f"    -> Score final: {final_score:.3f}")
            scored_candidates.append({"prompt": prompt, "score": final_score, "critique": " | ".join(critiques[:3])})
            
        scored_candidates.sort(key=lambda x: x["score"], reverse=True)
        best_of_step = scored_candidates[:BEAM_WIDTH]
        global_best_prompt = best_of_step[0]["prompt"]
        
        print(f"\n Mejor del paso {step + 1} ({limite_palabras}w): '{global_best_prompt}'")
        
        active_prompts = []
        for candidate in best_of_step:
            if candidate["critique"] and step < STEPS - 1:
                mutations = mutate_prompt(candidate["prompt"], candidate["critique"], 2, limite_palabras)
                active_prompts.extend(mutations)
            active_prompts.append(candidate["prompt"])
            
        active_prompts = list(set(active_prompts)) 
        save_checkpoint(step, active_prompts, global_best_prompt, best_of_step[0]["score"], limite_palabras)
        
    return global_best_prompt

def auditoria_visual_resultados(mejores_prompts: dict, test_data: list):
    """Corre los 3 mejores prompts en 3 ejemplos y te muestra los textos directamente."""
    print(f"\n\n{'='*70}\n🔬 INICIANDO AUDITORÍA VISUAL (SANITY CHECK)\n{'='*70}")
    
    # Tomamos 3 ejemplos aleatorios del test set
    muestras = random.sample(test_data, min(3, len(test_data)))
    
    for limite, prompt_ganador in mejores_prompts.items():
        print(f"\n\n{'='*60}\n⭐ PROMPT GANADOR CATEGORÍA: {limite} Palabras\n{prompt_ganador}\n{'='*60}")
        
        for i, item in enumerate(muestras, 1):
            print(f"\n--- CASO {i} ---")
            print(f"QUERY DEL USUARIO: {item['query_original']}")
            
            docs_context = "\n".join([f"Doc {d['doc_id']}: {d['titulo']} | {d['abstract']}" for d in item["documentos_fuente"]])
            esperado_json = json.dumps(item["evaluaciones_sinteticas"], ensure_ascii=False, indent=2)
            
            # Ejecutamos el modelo
            generado_slm = run_ollama_slm(prompt_ganador, docs_context, item["query_original"])
            
            print(f"\n[ESPERADO (Ideal Sintético)]:\n{esperado_json}")
            print(f"\n[GENERADO (Qwen 1.5b)]:\n{generado_slm}")
            print("-" * 40)
            
            # Pausa pequeña para que leas la consola si la sigues en tiempo real
            time.sleep(1)

# =====================================================================
# EJECUCIÓN PRINCIPAL
# =====================================================================
if __name__ == "__main__":
    if not os.path.exists(DATASET_FILE):
        print(f"Error: No se encontró '{DATASET_FILE}'.")
    else:
        train_data, test_data = load_and_split_dataset(DATASET_FILE)
        
        prompt_base = (
            "Eres un asistente en un buscador académico. Lee los documentos y genera 3 preguntas relacionadas "
            "con sus respuestas de manera rigurosa. DEBES usar estrictamente el formato: <pregunta>aquí la pregunta</pregunta> "
            "<respuesta>aquí la respuesta</respuesta> para cada par."
        )
        
        diccionario_ganadores = {}
        
        # 1. Bucle exterior buscando el mejor hiperparámetro de longitud
        for limite in LIMITES_PALABRAS:
            mejor_prompt_del_limite = run_protegi_pipeline(train_data, prompt_base, limite)
            diccionario_ganadores[f"{limite}w"] = mejor_prompt_del_limite
            
        # 2. Auditoría visual para que compruebes tú mismo la calidad
        auditoria_visual_resultados(diccionario_ganadores, test_data)