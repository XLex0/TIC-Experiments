import os
import json
import time
import random
import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns

from beir import util as beir_util
from beir.datasets.data_loader import GenericDataLoader
from keybert import KeyBERT
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, util as st_util
import ollama

# CONFIGURACIÓN GLOBAL (TEST BENCH)

LLM_MODEL = "qwen2.5:3b"  # <-- Cambia el modelo aquí 
SAMPLE_SIZE = 70
TOP_K_EVAL = 5

# Crear directorio específico para el modelo
MODEL_SAFE_NAME = LLM_MODEL.replace(":", "_")
OUTPUT_DIR = f"resultados_{MODEL_SAFE_NAME}"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# 1. MODULO TRANSFORMADOR (PROCESAMIENTO DE QUERIES)

class QueryTransformer:
    def __init__(self, llm_model: str, output_dir: str):
        self.llm_model = llm_model
        self.output_dir = output_dir
        self.kw_model = KeyBERT("all-MiniLM-L6-v2") //  gemma 2b gemma 4eb  qwen3.5: 9b llama3.2:latest
        # El caché se guarda dentro de la carpeta del modelo
        self.cache_file = os.path.join(self.output_dir, "queries_cache.json")

    def _call_ollama(self, prompt: str) -> str:
        try:
            res = ollama.chat(model=self.llm_model, messages=[{'role': 'user', 'content': prompt}])
            return res['message']['content'].strip()
        except Exception as e:
            print(f"Error Ollama ({self.llm_model}): {e}")
            return ""

    def transform_queries(self, queries: dict) -> dict:
        transformed = {}
        
        # Cargar checkpoint si existe
        if os.path.exists(self.cache_file):
            print(f"Cargando transformaciones cacheadas desde {self.cache_file}...")
            with open(self.cache_file, "r", encoding="utf-8") as f:
                try:
                    transformed = json.load(f)
                except json.JSONDecodeError:
                    print("Advertencia: El archivo de caché estaba corrupto. Se iniciará de cero.")
                    transformed = {}

        # Filtrar solo las queries que faltan por procesar 
        queries_faltantes = {str(k): v for k, v in queries.items() if str(k) not in transformed}

        if not queries_faltantes:
            print(f"Todas las queries ({len(queries)}) ya están procesadas. Saltando generación.")
            return transformed

        print(f"Generando {len(queries_faltantes)} nuevas transformaciones con {self.llm_model}...")
        
        # Procesar solo las faltantes
        for idx, (q_id, raw_query) in enumerate(queries_faltantes.items(), 1):
            print(f"Procesando {idx}/{len(queries_faltantes)} (Query ID: {q_id})...")
            
            # Normal
            t0 = time.time()
            normal_q = raw_query
            t_normal = (time.time() - t0) * 1000

            # KeyBERT
            t0 = time.time()
            keywords = self.kw_model.extract_keywords(raw_query, top_n=5)
            keybert_q = " ".join([kw[0] for kw in keywords])
            t_keybert = (time.time() - t0) * 1000

            # HyDE
            t0 = time.time()
            prompt_hyde = f"Act as a scientific researcher. Write a 3-sentence abstract of a fictional academic paper that answers the following query: '{raw_query}'. Use rigorous academic tone, go straight to the text with no introductions, and ALWAYS write in English."
            hyde_q = f"{raw_query}\n{self._call_ollama(prompt_hyde)}"
            t_hyde = (time.time() - t0) * 1000

            # Expansión Léxica
            t0 = time.time()
            prompt_exp = f"Act as a domain expert. For the following search query: '{raw_query}', generate a list of 10 technical keywords, advanced synonyms, and related concepts. Return ONLY the terms separated by commas, no explanations, no bullet points, and ALWAYS write in English."
            expansion_q = f"{raw_query}\n{self._call_ollama(prompt_exp)}"
            t_expansion = (time.time() - t0) * 1000

            # Guardar resultados en el diccionario general
            transformed[str(q_id)] = {
                "normal": {"text": normal_q, "prep_time_ms": t_normal},
                "keybert": {"text": keybert_q, "prep_time_ms": t_keybert},
                "hyde": {"text": hyde_q, "prep_time_ms": t_hyde},
                "expansion": {"text": expansion_q, "prep_time_ms": t_expansion}
            }

            # PUNTO DE GUARDADO: Sobrescribir el JSON después de cada query
            with open(self.cache_file, "w", encoding="utf-8") as f:
                json.dump(transformed, f, ensure_ascii=False, indent=4)
                
        return transformed

# 2. MODULO EVALUADOR (RECUPERACIÓN DE DOCUMENTOS)

class RetrieverEvaluator:
    def __init__(self, corpus: dict):
        self.corpus = corpus
        self.corpus_ids = list(corpus.keys())
        self._init_engines()

    def _init_engines(self):
        print("Inicializando BM25 (Léxico)...")
        corpus_texts = [f"{doc['title']} {doc['text']}".lower() for doc in self.corpus.values()]
        tokenized_corpus = [doc.split() for doc in corpus_texts]
        self.bm25 = BM25Okapi(tokenized_corpus)
        
        print("Inicializando SciBERT (Semántico)...")
        self.scibert_model = SentenceTransformer("allenai/scibert_scivocab_uncased")
        
        # Guardamos los embeddings fuera de la carpeta del modelo, ya que son independientes del LLM
        embeddings_file = "scifact_embeddings_global.pt"
        
        if os.path.exists(embeddings_file):
            print("Cargando embeddings de SciBERT previamente calculados...")
            self.corpus_embeddings = torch.load(embeddings_file)
        else:
            print("Calculando embeddings por primera vez (se guardarán para futuros modelos)...")
            self.corpus_embeddings = self.scibert_model.encode(corpus_texts, convert_to_tensor=True, show_progress_bar=True)
            torch.save(self.corpus_embeddings, embeddings_file)

    def search(self, engine: str, query_text: str, top_k: int = TOP_K_EVAL) -> list:
        if engine == "BM25":
            tokenized_query = query_text.lower().split()
            scores = self.bm25.get_scores(tokenized_query)
            top_indices = np.argsort(scores)[::-1][:top_k].copy()
            return [self.corpus_ids[i] for i in top_indices]
            
        elif engine == "Dense":
            q_emb = self.scibert_model.encode(query_text, convert_to_tensor=True)
            cos_scores = st_util.cos_sim(q_emb, self.corpus_embeddings)[0]
            top_results = torch.topk(cos_scores, k=top_k)
            return [self.corpus_ids[idx] for idx in top_results[1].tolist()]
            
        elif engine == "Hybrid":
            tokenized_query = query_text.lower().split()
            scores = self.bm25.get_scores(tokenized_query)
            top_100_idx = np.argsort(scores)[::-1][:100].copy()
            
            candidate_embs = self.corpus_embeddings[top_100_idx]
            candidate_ids = [self.corpus_ids[i] for i in top_100_idx]
            
            q_emb = self.scibert_model.encode(query_text, convert_to_tensor=True)
            cos_scores = st_util.cos_sim(q_emb, candidate_embs)[0]
            actual_top = min(top_k, len(cos_scores))
            top_results = torch.topk(cos_scores, k=actual_top)
            return [candidate_ids[idx] for idx in top_results[1].tolist()]

    def run_factorial_experiment(self, transformed_queries: dict, qrels: dict) -> pd.DataFrame:
        transformations = ["normal", "keybert", "hyde", "expansion"]
        engines = ["BM25", "Dense", "Hybrid"]
        results = []
        
        print("\n--- EJECUTANDO MATRIZ DE EVALUACIÓN ---")
        for trans in transformations:
            for engine in engines:
                aciertos = 0
                latencias_busqueda = []
                latencias_prep = []
                
                for q_id, variants in transformed_queries.items():
                    query_data = variants[trans]
                    query_text = query_data["text"]
                    
                    # Latencia de procesamiento (Transformer)
                    latencias_prep.append(query_data["prep_time_ms"])
                    
                    # Latencia de búsqueda (Evaluator)
                    t0 = time.time()
                    recuperados = self.search(engine, query_text)
                    latencias_busqueda.append((time.time() - t0) * 1000)
                    
                    # Evaluar métrica
                    # qrels tiene keys numéricas o de string según BEIR, normalizamos a string
                    correctos = list(qrels.get(str(q_id), qrels.get(int(q_id), {})).keys())
                    if any(doc_id in correctos for doc_id in recuperados):
                        aciertos += 1
                        
                recall_5 = (aciertos / len(transformed_queries)) * 100
                avg_prep = sum(latencias_prep) / len(latencias_prep)
                avg_search = sum(latencias_busqueda) / len(latencias_busqueda)
                avg_total = avg_prep + avg_search
                
                results.append({
                    "Procesamiento": trans,
                    "Motor_Recuperacion": engine,
                    "Recall_Top5_Pct": round(recall_5, 2),
                    "Latencia_Prep_ms": round(avg_prep, 2),
                    "Latencia_Busqueda_ms": round(avg_search, 2),
                    "Latencia_Total_ms": round(avg_total, 2)
                })
                
                print(f"[{trans} x {engine}] Recall: {recall_5:.1f}% | Total: {avg_total:.1f}ms")
                
        return pd.DataFrame(results)


# 3. MÓDULO VISUALIZADOR

def generate_plots(df: pd.DataFrame, model_name: str, output_dir: str):
    plt.style.use('seaborn-v0_8-whitegrid')
    
    # 1. Heatmap
    plt.figure(figsize=(8, 5))
    pivot = df.pivot(index="Procesamiento", columns="Motor_Recuperacion", values="Recall_Top5_Pct")
    pivot = pivot.reindex(["normal", "keybert", "hyde", "expansion"])[["BM25", "Dense", "Hybrid"]]
    sns.heatmap(pivot, annot=True, fmt=".1f", cmap="YlGnBu", cbar_kws={'label': 'Recall@5 (%)'}, annot_kws={"weight": "bold"})
    plt.title(f"Eficacia de Recuperación (Recall@5 %) - {model_name.upper()}", pad=15)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "heatmap_recall.png"), dpi=300)
    plt.close()

    # 2. Trade-off End-to-End
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=df, x="Latencia_Total_ms", y="Recall_Top5_Pct", hue="Procesamiento", style="Motor_Recuperacion", s=200, palette="Set2")
    for _, row in df.iterrows():
        plt.annotate(f"{row['Procesamiento']} x {row['Motor_Recuperacion']}\n({row['Latencia_Total_ms']:.0f} ms)", 
                     (row['Latencia_Total_ms'], row['Recall_Top5_Pct']), textcoords="offset points", xytext=(7, -5), fontsize=8)
    plt.axvspan(0, 2000, color='green', alpha=0.08, label='Zona Viable (< 2 seg)')
    plt.title(f"Frontera de Eficiencia End-to-End - {model_name.upper()}", pad=15)
    plt.xlabel("Latencia Total End-to-End (ms) - Menor es mejor", labelpad=10)
    plt.ylabel("Recall@5 (%) - Mayor es mejor", labelpad=10)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "tradeoff_latencia.png"), dpi=300)
    plt.close()


# 4. EJECUCIÓN PRINCIPAL DEL FRAMEWORK
def get_scifact_data(sample_size=70):
    dataset = "scifact"
    url = f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{dataset}.zip"
    out_dir = os.path.join(os.getcwd(), "datasets")
    data_path = beir_util.download_and_unzip(url, out_dir)
    corpus, queries, qrels = GenericDataLoader(data_folder=data_path).load(split="test")
    
    # Mantener consistencia en la muestra aleatoria usando semilla
    random.seed(42)
    sampled_qids = random.sample(list(queries.keys()), min(sample_size, len(queries)))
    return corpus, {qid: queries[qid] for qid in sampled_qids}, qrels

if __name__ == "__main__":
    print(f"--- INICIANDO BENCHMARK RAG ---")
    print(f"Modelo LLM: {LLM_MODEL}")
    print(f"Directorio de salida: {OUTPUT_DIR}\n")
    
    # 1. Cargar datos
    corpus, queries, qrels = get_scifact_data(SAMPLE_SIZE)
    
    # 2. Transformar / Cargar caché (con puntos de guardado)
    transformer = QueryTransformer(LLM_MODEL, OUTPUT_DIR)
    transformed_queries = transformer.transform_queries(queries)
    
    # 3. Evaluar
    evaluator = RetrieverEvaluator(corpus)
    df_results = evaluator.run_factorial_experiment(transformed_queries, qrels)
    
    # 4. Guardar y Visualizar dentro de la carpeta del modelo
    csv_filename = os.path.join(OUTPUT_DIR, "resultados_metricas.csv")
    df_results.to_csv(csv_filename, index=False)
    generate_plots(df_results, LLM_MODEL, OUTPUT_DIR)
    
    print(f"\n¡Benchmark Finalizado!")
    print(f"Todos los archivos fueron guardados en la carpeta: ./{OUTPUT_DIR}/")