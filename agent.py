"""
Agente Médico con Tool Calling v2
=================================
Un agente que combina APIs externas, análisis de documentos y cálculos clínicos.

Tools:
  1. buscar_pubmed       → Busca artículos en PubMed (API gratuita, sin key)
  2. buscar_medicamento  → Info de drogas en OpenFDA (API gratuita, sin key)
  3. analizar_pdf        → Lee y busca info en un PDF médico local (PyMuPDF)
  4. calcular_riesgo_cv  → Calculadora de riesgo cardiovascular

Stack: LangChain + Groq (free) + PubMed API + OpenFDA API + PyMuPDF
"""

import os
import json
import requests
import fitz  # PyMuPDF
from dotenv import load_dotenv

load_dotenv()  # Carga variables desde .env

from langchain_groq import ChatGroq
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate


# =============================================================================
# CONFIG
# =============================================================================

# Ruta al PDF médico que el agente puede analizar.
# Podés cambiarlo por cualquier PDF médico que tengas.
PDF_PATH = os.environ.get("MEDICAL_PDF_PATH", "documento_medico.pdf")


# =============================================================================
# TOOL 1: PubMed — Búsqueda de literatura médica
# =============================================================================
# Usa E-utilities de NCBI (National Center for Biotechnology Information)
# Documentación: https://www.ncbi.nlm.nih.gov/books/NBK25500/
# 100% gratuita, sin API key para uso básico (hasta 3 requests/segundo)

@tool
def buscar_pubmed(query: str, max_resultados: int = 3) -> str:
    """Busca artículos científicos en PubMed.
    Usar cuando el usuario pregunta por evidencia, estudios, o literatura médica.
    La query debe estar en inglés para mejores resultados."""

    base_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

    try:
        # Paso 1: Buscar IDs de artículos
        search_url = f"{base_url}/esearch.fcgi"
        search_params = {
            "db": "pubmed",
            "term": query,
            "retmax": max_resultados,
            "retmode": "json",
            "sort": "relevance",
        }
        search_resp = requests.get(search_url, params=search_params, timeout=10)
        search_resp.raise_for_status()
        ids = search_resp.json()["esearchresult"]["idlist"]

        if not ids:
            return f"No se encontraron artículos para: '{query}'"

        # Paso 2: Obtener resúmenes de los artículos encontrados
        summary_url = f"{base_url}/esummary.fcgi"
        summary_params = {
            "db": "pubmed",
            "id": ",".join(ids),
            "retmode": "json",
        }
        summary_resp = requests.get(summary_url, params=summary_params, timeout=10)
        summary_resp.raise_for_status()
        results = summary_resp.json()["result"]

        # Paso 3: Formatear resultados
        articulos = []
        for uid in ids:
            if uid in results:
                art = results[uid]
                titulo = art.get("title", "Sin título")
                # Primer autor + "et al." si hay más
                autores = art.get("authors", [])
                autor_str = autores[0]["name"] + " et al." if autores else "Autor desconocido"
                fecha = art.get("pubdate", "Fecha desconocida")
                revista = art.get("fulljournalname", art.get("source", ""))

                articulos.append(
                    f"- {titulo}\n"
                    f"  Autores: {autor_str} | Revista: {revista} | Fecha: {fecha}\n"
                    f"  Link: https://pubmed.ncbi.nlm.nih.gov/{uid}/"
                )

        return f"Se encontraron {len(articulos)} artículos:\n\n" + "\n\n".join(articulos)

    except requests.RequestException as e:
        return f"Error al consultar PubMed: {str(e)}"


# =============================================================================
# TOOL 2: OpenFDA — Información de medicamentos
# =============================================================================
# API gratuita del FDA (U.S. Food and Drug Administration)
# Documentación: https://open.fda.gov/apis/drug/label/
# Sin API key para uso básico (hasta 240 requests/minuto)

@tool
def buscar_medicamento(nombre_droga: str) -> str:
    """Busca información sobre un medicamento en la base de datos de la FDA (OpenFDA).
    Devuelve indicaciones, advertencias y efectos adversos.
    Usar cuando el usuario pregunta sobre un medicamento específico.
    El nombre debe estar en inglés (ej: 'metformin', 'enalapril', 'aspirin')."""

    url = "https://api.fda.gov/drug/label.json"
    params = {
        "search": f'openfda.generic_name:"{nombre_droga}"',
        "limit": 1,
    }

    try:
        resp = requests.get(url, params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()

        if not data.get("results"):
            return f"No se encontró información para '{nombre_droga}'."

        drug = data["results"][0]

        # Extraer campos relevantes (cada uno es una lista de strings)
        def extraer(campo: str, max_chars: int = 500) -> str:
            texto = drug.get(campo, ["No disponible"])
            contenido = texto[0] if isinstance(texto, list) else str(texto)
            if len(contenido) > max_chars:
                contenido = contenido[:max_chars] + "..."
            return contenido

        nombre = drug.get("openfda", {}).get("brand_name", ["Desconocido"])
        nombre_str = nombre[0] if isinstance(nombre, list) else nombre

        return (
            f"=== {nombre_droga.upper()} (Marca: {nombre_str}) ===\n\n"
            f"INDICACIONES:\n{extraer('indications_and_usage')}\n\n"
            f"ADVERTENCIAS:\n{extraer('warnings')}\n\n"
            f"EFECTOS ADVERSOS:\n{extraer('adverse_reactions')}"
        )

    except requests.RequestException as e:
        return f"Error al consultar OpenFDA: {str(e)}"


# =============================================================================
# TOOL 3: Análisis de PDF médico local
# =============================================================================
# Usa PyMuPDF para leer el PDF y buscar secciones relevantes.
# Es como un "mini-RAG" sin embeddings: búsqueda por keywords.

@tool
def analizar_pdf(pregunta: str) -> str:
    """Busca información relevante en el documento PDF médico cargado.
    Usar cuando el usuario pregunta sobre el contenido del documento local
    o sobre guías/consensos que están en el PDF."""

    if not os.path.exists(PDF_PATH):
        return (
            f"No se encontró el archivo '{PDF_PATH}'. "
            f"Configurá la variable MEDICAL_PDF_PATH con la ruta a tu PDF."
        )

    try:
        doc = fitz.open(PDF_PATH)

        # Extraer texto de todas las páginas
        pages_text = []
        for page_num, page in enumerate(doc, 1):
            text = page.get_text()
            if text.strip():
                pages_text.append({"page": page_num, "text": text})
        doc.close()

        if not pages_text:
            return "El PDF no contiene texto extraíble."

        # Búsqueda simple por keywords
        # (en producción usarías embeddings — como en tu proyecto RAG)
        keywords = pregunta.lower().split()
        # Filtrar stopwords básicas
        stopwords = {"qué", "que", "cuál", "cual", "cómo", "como", "el", "la",
                      "los", "las", "de", "del", "en", "un", "una", "es", "son",
                      "para", "por", "con", "se", "al", "y", "o", "a"}
        keywords = [k for k in keywords if k not in stopwords and len(k) > 2]

        # Puntuar cada página según cuántos keywords contiene
        scored_pages = []
        for p in pages_text:
            text_lower = p["text"].lower()
            score = sum(1 for kw in keywords if kw in text_lower)
            if score > 0:
                scored_pages.append((score, p))

        scored_pages.sort(key=lambda x: x[0], reverse=True)

        if not scored_pages:
            return f"No se encontró contenido relevante para: '{pregunta}'"

        # Devolver las 2 páginas más relevantes (truncadas)
        fragmentos = []
        for score, p in scored_pages[:2]:
            texto = p["text"][:1500]  # Limitar para no exceder contexto
            fragmentos.append(
                f"--- Página {p['page']} (relevancia: {score}) ---\n{texto}"
            )

        return (
            f"Contenido relevante del documento ({len(scored_pages)} páginas encontradas):"
            f"\n\n" + "\n\n".join(fragmentos)
        )

    except Exception as e:
        return f"Error al leer el PDF: {str(e)}"


# =============================================================================
# TOOL 4: Calculadora de riesgo cardiovascular
# =============================================================================

@tool
def calcular_riesgo_cv(
    edad: int,
    colesterol_total: int,
    presion_sistolica: int,
    fumador: bool,
    diabetes: bool,
) -> str:
    """Calcula un score simplificado de riesgo cardiovascular.
    Usar cuando el usuario da datos clínicos y pregunta por riesgo CV."""
    score = 0

    if edad > 55:
        score += 2
    elif edad > 45:
        score += 1

    if colesterol_total > 240:
        score += 2
    elif colesterol_total > 200:
        score += 1

    if presion_sistolica > 140:
        score += 2
    elif presion_sistolica > 120:
        score += 1

    if fumador:
        score += 2
    if diabetes:
        score += 2

    if score >= 6:
        nivel = "ALTO"
        recomendacion = "Derivar a cardiología. Considerar inicio de estatinas."
    elif score >= 3:
        nivel = "MODERADO"
        recomendacion = "Cambios en estilo de vida. Reevaluar en 3-6 meses."
    else:
        nivel = "BAJO"
        recomendacion = "Mantener controles anuales y hábitos saludables."

    return (
        f"Score: {score}/10 — Riesgo: {nivel}\n"
        f"Recomendación: {recomendacion}"
    )


# =============================================================================
# AGENTE
# =============================================================================

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0,
)

tools = [buscar_pubmed, buscar_medicamento, analizar_pdf, calcular_riesgo_cv]

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Sos un asistente médico avanzado para profesionales de la salud.\n"
        "Tenés acceso a estas herramientas:\n"
        "- buscar_pubmed: para buscar artículos científicos\n"
        "- buscar_medicamento: para info de drogas (nombres en inglés)\n"
        "- analizar_pdf: para consultar el documento médico cargado\n"
        "- calcular_riesgo_cv: para evaluar riesgo cardiovascular\n\n"
        "Podés combinar múltiples herramientas si es necesario.\n"
        "Siempre citá las fuentes cuando uses PubMed o OpenFDA.\n"
        "Respondé en español.",
    ),
    ("human", "{input}"),
    ("placeholder", "{agent_scratchpad}"),
])

agent = create_tool_calling_agent(llm, tools, prompt)

agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
    max_iterations=8,   # Más margen porque podría encadenar tools
    handle_parsing_errors=True,  # Maneja errores de parsing sin crashear
)


# =============================================================================
# EJECUCIÓN
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  AGENTE MÉDICO v2 — APIs + PDF + Cálculos")
    print("=" * 60)

    ejemplos = [
        # Tool 1: PubMed
        "Buscame estudios recientes sobre el uso de SGLT2 inhibitors en insuficiencia cardíaca",

        # Tool 2: OpenFDA
        "Qué efectos adversos tiene el enalapril?",

        # Tool 3: PDF (si configuraste el PDF_PATH)
        "Qué dice el documento sobre el tratamiento de primera línea?",

        # Tool 4: Calculadora
        "Paciente de 62 años, colesterol 260, PA sistólica 150, fumador con diabetes. ¿Riesgo CV?",

        # Multi-tool: el agente podría decidir usar más de una
        "Tengo un paciente hipertenso con colesterol alto. ¿Qué dice la evidencia sobre enalapril y qué estudios hay sobre combinación con estatinas?",
    ]

    for i, pregunta in enumerate(ejemplos, 1):
        print(f"\n{'─' * 60}")
        print(f"  EJEMPLO {i}")
        print(f"  {pregunta}")
        print(f"{'─' * 60}\n")

        result = agent_executor.invoke({"input": pregunta})
        print(f"\n>>> RESPUESTA: {result['output']}\n")
        print()
