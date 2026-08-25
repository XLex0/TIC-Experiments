import os
import json
import time
import requests
from dotenv import load_dotenv

# 1. Cambiamos la importación a tu nueva lista
from list import temas_busqueda_dos

load_dotenv()

s2_api_key = os.getenv("S2_API_KEY")
if not s2_api_key:
    raise ValueError("No se encontró S2_API_KEY en el archivo .env")

def buscar_papers_semantic_scholar(query, limit=3, max_retries=5):
    url = "https://api.semanticscholar.org/graph/v1/paper/search"
    parametros = {
        "query": query,
        "limit": limit,
        "fields": "title,abstract,authors"
    }
    
    headers = {
        "x-api-key": s2_api_key
    }
    
    for intento in range(max_retries):
        response = requests.get(url, params=parametros, headers=headers)
        
        if response.status_code == 200:
            return response.json().get('data', [])
        
        elif response.status_code == 429:
            tiempo_espera = (intento + 1) * 2 
            print(f"  [!] Rate limit. Esperando {tiempo_espera}s (Intento {intento+1}/{max_retries})...")
            time.sleep(tiempo_espera)
            
        else:
            print(f"  [!] Error en Semantic Scholar (Código {response.status_code}): {response.text}")
            return []
            
    print(f"  [!] Se agotaron los {max_retries} reintentos. Saltando query.")
    return []

# --- Pasos de Ejecución ---

ARCHIVO_SALIDA = 'dataset_papers_crudos.json'
dataset_completo = []
temas_procesados = set()

# El script ya lee el archivo existente y carga los datos previos en 'dataset_completo'
if os.path.exists(ARCHIVO_SALIDA):
    print(f"[*] Encontrado archivo de guardado previo: {ARCHIVO_SALIDA}")
    try:
        with open(ARCHIVO_SALIDA, 'r', encoding='utf-8') as f:
            dataset_completo = json.load(f)
            temas_procesados = {item["query_usuario"] for item in dataset_completo}
        print(f"[*] Retomando. {len(temas_procesados)} temas ya existen en la base de datos.")
    except json.JSONDecodeError:
        print("[!] El archivo previo estaba corrupto. Se empezará desde cero.")

# 2. Iteramos sobre la nueva lista
for tema in temas_busqueda_dos:
    if tema in temas_procesados:
        continue

    print(f"\n--- Buscando papers para la query: '{tema}' ---")
    papers = buscar_papers_semantic_scholar(tema, limit=3)
    
    registro_query = {
        "query_usuario": tema,
        "documentos_recuperados": []
    }

    if papers:
        for p in papers:
            print(f"  -> Recuperado: {p.get('title')}")
            registro_query["documentos_recuperados"].append({
                "paper_id": p.get('paperId'),
                "titulo": p.get('title'),
                "abstract": p.get('abstract'),
                "autores": p.get('authors')
            })
    else:
        print("  -> No se encontraron papers para este tema.")

    dataset_completo.append(registro_query)
    temas_procesados.add(tema)

    # Sobreescribe el archivo sumando lo viejo (que ya estaba en memoria) + lo nuevo
    with open(ARCHIVO_SALIDA, 'w', encoding='utf-8') as f:
        json.dump(dataset_completo, f, indent=4, ensure_ascii=False)
    
    print(f"[*] Progreso guardado. Total acumulado en archivo: {len(temas_procesados)}")
    
    time.sleep(1.5)
    
print("\n¡Extracción finalizada con éxito! Base de conocimiento ampliada.")