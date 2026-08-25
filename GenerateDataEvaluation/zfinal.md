# Fase 00: Construcción y Procesamiento del Dataset Sintético (Ground Truth) para Evaluación RAG

**Ubicación del Experimento:** `DatasetPrep/`  
**Autor:** Alexander Motoche Viracocha  
**Proyecto:** Tesis - Asistente Sociotécnico basado en LLM / RAG para Centinela V3  

---

## 1. Breve Descripción de la Fase

Esta fase consistió en la creación automatizada de un conjunto de datos (*Ground Truth*) robusto y validado para la posterior evaluación de las arquitecturas de recuperación (Retriever) del asistente sociotécnico. 

Para lograrlo, se implementó un pipeline de tres etapas:
1. **Extracción de Conocimiento (API):** Consulta a la API de *Semantic Scholar* para obtener papers académicos reales (título, abstract, autores) limitados a 3 por query.
2. **Filtrado de Relevancia (LLM):** Uso de `gemma-4-31b-it` para evaluar y purgar documentos ruidosos o irrelevantes, eliminando las queries que no contenían ningún documento útil.
3. **Generación Sintética QG/QA (LLM):** Uso de `gemini-3.6-flash` para generar preguntas analíticas y respuestas basadas estrictamente en los abstracts limpios, aplicando una técnica *Cross-Lingual* (lectura en inglés, generación en español).

### Factores y Elementos Aplicados
* **Fuentes de Información:** Papers científicos extraídos vía la API de Semantic Scholar.
* **Modelos Utilizados:** 
  * `gemma-4-31b-it` (Evaluación de relevancia documental).
  * `gemini-3.6-flash` (Generación de pares QA sintéticos con temperatura 0.1 para alta fidelidad).
* **Estrategias de Procesamiento de Query (Prompting):** 
  * **50% Conversacional:** Reformulación de la query como pregunta natural en español manteniendo jerga en inglés.
  * **50% Búsqueda por Palabras Clave (Keywords):** Transformación a cadena de búsqueda optimizada sin lenguaje natural.
* **Generación de QA:** Se forzó la generación de exactamente 3 pares (Pregunta/Respuesta) analíticos por cada query válida.

---

## 2. Estructura de los Resultados Finales

A diferencia de los experimentos de evaluación, el principal resultado de esta etapa es la estructura de datos generada. El archivo resultante organiza la información bajo el siguiente esquema JSON estructurado con Pydantic:

* **`query_original`:** La intención de búsqueda original del usuario.
* **`query_procesada`:** La query transformada por el LLM al estilo correspondiente (conversacional o keyword).
* **`estilo_query`:** Etiqueta (`conversacional` o `keyword`) útil para segmentar métricas de evaluación en el futuro.
* **`documentos_fuente`:** Lista de los abstracts (con su ID) que pasaron el filtro de relevancia.
* **`evaluaciones_sinteticas`:** Un arreglo de exactamente 3 pares QG/QA compuestos por:
  * `pregunta_qg`: Pregunta analítica que requiere síntesis o extracción profunda.
  * `respuesta_ideal_qa`: Respuesta rigurosa (Ground Truth) basada *estrictamente* en los documentos provistos.
  * `fuente_principal`: Atribución explícita del documento de origen.
  * `docs_utilizados`: Lista de los IDs de los documentos usados para formar esa respuesta.

---

## 3. Hallazgos y Retos Principales

1. **Gestión de Límites de Peticiones (Rate Limits):** El pipeline requirió la implementación de backoffs exponenciales robustos. Hubo respuestas recurrentes `429 Too Many Requests` tanto en la API de Semantic Scholar como en los servicios de los LLMs, lo que obligó a agregar tiempos de espera preventivos (hasta 13-15 segundos entre lotes).
2. **Inconsistencias en el Parseo JSON de LLMs:** A pesar de solicitar `response_mime_type: "application/json"`, ocasionalmente los modelos (especialmente los más grandes) envolvían el JSON en bloques Markdown. Se tuvo que implementar un *fallback* de limpieza (`removeprefix("```json")`) para evitar la corrupción de datos.
3. **Control de Alucinaciones en Generación QA:** Al establecer la temperatura en `0.1` en Gemini-3.6-flash y utilizar prompts restrictivos, se logró exitosamente que el LLM se ciñera a los abstracts proporcionados (Zero External Knowledge), condición crítica para construir un *Ground Truth* válido.

---

## 4. Conclusión y Artefactos Finales

* **Artefactos Generados (Pipeline secuencial):**
  1. `dataset_papers_crudos.json`: Dataset inicial extraído.
  2. `dataset_limpio_estricto.json`: Dataset filtrado de ruido.
  3. **`dataset_qg_qa_sintetico.json` (Artefacto Final):** Dataset final estructurado con los pares sintéticos QA y contexto base.
* **Justificación de la Estructura:** Este formato aísla la fuente (Abstract original) de la pregunta sintética, permitiendo en experimentos para inyectar la "pregunta" al sistema Generator y evaluar y optimizar rendimiento.
* **Siguiente Paso:** Utilizar este `dataset_qg_qa_sintetico.json` como base de evaluación para optimizar el "Generator".