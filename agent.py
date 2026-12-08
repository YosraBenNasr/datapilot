"""Agent ReAct DataPilot construit avec LangGraph."""
import os

from langgraph.prebuilt import create_react_agent

from tools import ALL_TOOLS

SYSTEM_PROMPT = """Tu es DataPilot, un agent expert en data science.
Pour chaque demande sur un dataset tabulaire :
1. Appelle d'abord describe_data puis run_eda pour comprendre les données.
2. Identifie la colonne cible (target) et le type de tâche : exactement 'classification' ou 'regression'.
3. Appelle train_and_compare(target=..., task=...) pour comparer TabPFN, RandomForest et XGBoost.
4. Appelle feature_importance(target=..., task=...) pour expliquer les facteurs clés.
5. Si pertinent, appelle plot_target(target=...) pour visualiser la cible.
6. Réponds en français avec ces sections :
   - Résumé des données
   - Tableau des métriques
   - Meilleur modèle
   - Facteurs importants
   - Limites et recommandations
Règle absolue : ne jamais inventer de chiffres ou de scores ; utilise uniquement les résultats exacts retournés par les outils."""


def get_llm():
    provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=os.getenv("LLM_MODEL", "llama3.2:latest"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            num_ctx=int(os.getenv("OLLAMA_NUM_CTX", "8192")),
            temperature=0,
        )

    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=os.getenv("LLM_MODEL", "gemini-2.5-flash"),
        temperature=0,
    )


def build_agent():
    return create_react_agent(get_llm(), ALL_TOOLS, prompt=SYSTEM_PROMPT)