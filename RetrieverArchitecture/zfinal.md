# Experimento 01: Evaluación de Frontera de Eficiencia de Arquitecturas de Recuperación (Retriever)

**Ubicación del Experimento:** `RetrieverArchitecture/`  
**Autor:** Alexander Motoche Viracocha  
**Proyecto:** Tesis - Asistente Sociotécnico basado en LLM / RAG para Centinela V3  

---

## 1. Breve Descripción del Experimento

Este experimento evalúa la frontera de eficiencia *End-to-End* (Calidad de Recuperación vs. Latencia Total) al combinar **cuatro técnicas de procesamiento de consulta** con **tres motores de búsqueda de información**, ejecutados sobre distintas familias y tamaños de modelos de lenguaje pequeños (*Small Language Models* - SLMs).

### Factores Evaluados ($4 \times 3$)

* **Técnicas de Procesamiento de Consulta (Pre-recuperación):**
  1. `normal`: Consulta original del usuario sin transformación.
  2. `keybert`: Extracción de palabras clave priorizando términos relevantes.
  3. `hyde` (*Hypothetical Document Embeddings*): Generación de un documento hipotético por parte del SLM para búsquedas semánticas/léxicas.
  4. `expansion`: Generación de variaciones y expansión de términos mediante el SLM.

* **Motores de Recuperación:**
  1. `BM25`: Búsqueda léxica / basada en frecuencias de términos.
  2. `Dense`: Búsqueda semántica vectorial utilizando *embeddings*.
  3. `Hybrid`: Combinación ponderada de búsqueda léxica y semántica.

* **Modelos Evaluados (Ollama):**
  * LLaMA 3.1
  * Phi-3 Mini
  * Qwen 2.5 (0.5B, 1.5B, 3B)

### Métricas Principalmente Medidas
* **Calidad de Recuperación:** `Recall@5` (%)
* **Eficiencia Operativa:** Latencia Total *End-to-End* (ms)
* **Criterio de Viabilidad:** Umbral de experiencia de usuario de latencia $< 2000\text{ ms}$.

---

## 2. Hallazgos Principales

1. **Dominancia Léxica de BM25:**
   * En todas las ejecuciones, el motor `BM25` superó drásticamente a los enfoques `Dense` y `Hybrid` en `Recall@5` (~70%–77% vs. ~7%–42%), demostrando que en el dominio específico evaluado, el matcheo léxico/frecuencial es significativamente más efectivo.

2. **Comportamiento por Técnica:**
   * **`normal x BM25` / `keybert x BM25`:** Ofrecen una respuesta prácticamente instantánea (9 ms – 26 ms) con un `Recall@5` sólido (~67%–69%).
   * **`hyde x BM25`:** Logró el rendimiento de recuperación más alto de todo el benchmark (~73%–77% `Recall@5`).
   * **`expansion`:** Generó una sobrecarga de tiempo innecesaria sin superar a HyDE en calidad.

3. **Anomalía en Modelos Ultra-ligeros (< 1B):**
   * El modelo **Qwen 2.5:0.5B** al ejecutar `expansion` colapsó en la condición de fin de secuencia (*token EOS*), provocando bucles de generación continua con latencias inaceptables ($> 12\text{ s}$). Esto confirma que SLMs de $< 1\text{B}$ de parámetros carecen de la capacidad de atenuación necesaria para Query Expansion en vivo.

---

## 3. Conclusión y Selección para la Arquitectura

* **Configuración Seleccionada:** **`hyde x BM25` utilizando `Qwen2.5:1.5B`**.
* **Justificación:** Alcanza el punto óptimo (*sweet spot*) de la frontera de eficiencia, ofreciendo el **Recall@5 máximo del benchmark (~77%)** dentro de una latencia acotada de **736 ms**, ubicándose holgadamente dentro de la zona viable de respuesta ($< 2000\text{ ms}$).
* **Siguiente Paso / Infraestructura:** Debido a la variabilidad térmica y de rendimiento en entorno local durante ejecuciones concurrentes de Ollama, se requiere solicitar el despliegue del entorno de inferencia en una máquina virtual (VM) con recursos dedicados (vCPU / GPU).