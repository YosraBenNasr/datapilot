# DataPilot : agent de data science autonome (TabPFN + LLM)

## 1. Installation (workshop)
```bash
python -m venv venv && source venv/bin/activate      # Windows : venv\Scripts\activate
pip install -r requirements.txt
export GOOGLE_API_KEY="ta_cle"      # cle gratuite : aistudio.google.com
streamlit run app.py
```
- **LLM local (sans cle)** : installer Ollama, `ollama pull mistral`, puis `export LLM_PROVIDER=ollama`.
- **TabPFN** : au premier lancement, les poids sont telecharges (connexion Internet requise).
  Selon la version, un compte Hugging Face / `tabpfn-client` peut etre demande, voir la doc officielle.
  Sans GPU, utiliser des datasets < 3000 lignes ou Google Colab (GPU T4 gratuit).
- **Datasets de demo** : Titanic, Telco Churn, Diabetes (Kaggle / UCI).

## 2. Architecture
```
Utilisateur -> Streamlit -> Agent ReAct (LangGraph + LLM)
                               |-> describe_data / run_eda / plot_target
                               |-> train_and_compare (TabPFN vs RF vs XGBoost)
                               |-> feature_importance
                           <- rapport en langage naturel
```

## 3. Plan du rapport 
| # | Chapitre | Pages |
|---|----------|-------|
| 0 | Page de garde, resume, sommaire | 2 |
| 1 | Introduction et problematique | 1 |
| 2 | IA generative vs IA agentique | 2 |
| 3 | LLM et architecture Transformer (attention, exemples GPT/BERT/Gemini/LLaMA/Mistral, modeles de raisonnement o1/o3/DeepSeek-R1) | 3 |
| 4 | Prompt engineering, RAG, fine-tuning | 2 |
| 5 | Composants d'un agent : prompt, modele, memoire, outils, ReAct, protocoles MCP et A2A | 3 |
| 6 | Frameworks (LangGraph, CrewAI, AutoGen, LlamaIndex) et no-code (n8n, Flowise, Dify, Langflow) : tableau comparatif | 2 |
| 7 | TabPFN : modele de fondation tabulaire (pretraining sur donnees synthetiques, in-context learning) | 2 |
| 8 | Realisation : architecture, outils, code cle, captures | 3 |
| 9 | Resultats : tableau TabPFN vs RF vs XGBoost sur 3 datasets, analyse | 2 |
| 10 | Limites, risques (hallucinations, securite), perspectives 2026-2027 | 1 |
| 11 | Conclusion + bibliographie | 1 |

## 4. Plan de la presentation  
1. Titre et equipe  2. Problematique  3. Generative vs agentique  4. LLM et Transformer
5. Prompt/RAG/fine-tuning  6. Anatomie d'un agent (schema)  7. ReAct (exemple concret)
8. MCP et A2A  9. Frameworks et no-code  10. TabPFN  11. Architecture DataPilot
12. **Demo live** (video de secours)  13. Resultats  14. Limites et perspectives  15. Conclusion et questions
 
  