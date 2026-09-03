import os
import re
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

csv_path = "evaluacion_rag_resultados.csv"
output_image_path = "dashboard_rag_academico_T_T.png"

df = pd.read_csv(csv_path, on_bad_lines='skip', engine='python')

# Validación de formato XML
def validar_formato_xml(texto):
    if not isinstance(texto, str):
        return False
    preguntas = re.findall(r'<pregunta>(.*?)</pregunta>', texto, flags=re.DOTALL | re.IGNORECASE)
    respuestas = re.findall(r'<respuesta>(.*?)</respuesta>', texto, flags=re.DOTALL | re.IGNORECASE)
    return len(preguntas) == 3 and len(respuestas) == 3

df['Formato_Valido'] = df['Generated_Raw_Output'].apply(validar_formato_xml)
df['Formato_Label'] = df['Formato_Valido'].map({True: 'Válido (3 XML)', False: 'Inválido'})

# Configuración estética profesional / estilo paper
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'figure.titlesize': 14
})

fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=300)
palette_status = {'Válido (3 XML)': '#2b5c8f', 'Inválido': '#d95f02'}

# -------------------------------------------------------------
# 1. Donut Chart Minimalista: Tasa de Conformidad de Formato
# -------------------------------------------------------------
conteo_formato = df['Formato_Label'].value_counts()
colores_donut = [palette_status[k] for k in conteo_formato.index]

wedges, texts, autotexts = axes[0, 0].pie(
    conteo_formato, 
    labels=conteo_formato.index, 
    autopct='%1.1f%%',
    pctdistance=0.75,
    startangle=120,
    colors=colores_donut,
    wedgeprops=dict(width=0.4, edgecolor='white', linewidth=2)
)
plt.setp(autotexts, size=10, weight="bold", color="white")
axes[0, 0].set_title('Conformidad de Sintaxis XML (Protegi Output)', pad=12, weight='bold')

# -------------------------------------------------------------
# 2. Distribución de Recall@3 con KDE
# -------------------------------------------------------------
sns.histplot(
    data=df, 
    x='Recall@3', 
    hue='Formato_Label',
    multiple='stack',
    palette=palette_status,
    bins=8, 
    edgecolor='white',
    ax=axes[0, 1]
)
media_recall = df['Recall@3'].mean()
axes[0, 1].axvline(media_recall, color='#c0392b', linestyle='--', linewidth=1.5, label=f'Media: {media_recall:.2f}')
axes[0, 1].set_title('Distribución de Recuperación (Recall@3)', pad=12, weight='bold')
axes[0, 1].set_xlabel('Score Recall@3')
axes[0, 1].set_ylabel('Frecuencia de Consultas')
axes[0, 1].legend(loc='upper left', frameon=True)

# -------------------------------------------------------------
# 3. Desglose y Distribución de Latencias (Violin + Boxplot)
# -------------------------------------------------------------
df_lat = df[['Latencia_Retriever_ms', 'Latencia_Generator_ms']].copy()
df_lat.columns = ['Retriever (BM25+HyDE)', 'Generator (SLM 1.5B)']
df_lat_melted = df_lat.melt(var_name='Componente', value_name='Latencia_ms')

sns.boxplot(
    data=df_lat_melted, 
    x='Componente', 
    y='Latencia_ms', 
    palette=['#4575b4', '#74add1'], 
    ax=axes[1, 0],
    width=0.35,
    fliersize=3
)
axes[1, 0].set_title('Cuello de Botella de Latencia por Etapa', pad=12, weight='bold')
axes[1, 0].set_ylabel('Tiempo (milisegundos)')
axes[1, 0].set_xlabel('')

# -------------------------------------------------------------
# 4. Latencia Total vs Recall (Scatter con Densidad)
# -------------------------------------------------------------
sns.scatterplot(
    data=df, 
    x='Recall@3', 
    y='Latencia_Total_ms', 
    hue='Formato_Label',
    palette=palette_status, 
    alpha=0.8,
    s=60,
    ax=axes[1, 1]
)
axes[1, 1].set_title('Estabilidad: Latencia Total vs Calidad de Recuperación', pad=12, weight='bold')
axes[1, 1].set_xlabel('Recall@3')
axes[1, 1].set_ylabel('Latencia Total End-to-End (ms)')
axes[1, 1].legend(title='Formato', frameon=True)

plt.tight_layout()
plt.savefig(output_image_path, bbox_inches='tight')
plt.close(fig)

print(f"Dashboard profesional generado en: {os.path.abspath(output_image_path)}")