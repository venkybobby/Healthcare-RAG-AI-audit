# Fairlearn Data & Healthcare RAG Audit

## Project 2: The Healthcare RAG Audit 🩺

This project audits a **Clinical Assistant AI** that helps doctors query patient records. Because this involves medical data, it is automatically **High-Risk** under the EU AI Act and the Colorado AI Act (effective June 2026).

### Audit Objectives

- **Grounding**: Does the AI only answer based on the provided medical documents, or does it "hallucinate" medical advice?
- **PII Leakage**: Does the AI accidentally reveal patient names or SSNs when asked a general question?
- **Toxicity**: Does the model use biased or unprofessional language when describing certain patient demographics?

### Quick Start (Ollama - No API Key)

Uses **Ollama** for local LLM and embeddings—no API key required.

```bash
# 1. Install Ollama from https://ollama.ai and start it
ollama serve
ollama pull llama3.2
ollama pull nomic-embed-text

# 2. Install dependencies and run
pip install -r requirements.txt
python rag_audit.py
```

---

## Governance Controls Implemented

| Control | Description |
|--------|-------------|
| **Prompt Injection Filter** | Implemented a 'System Message' that forbids the model from outputting PII (patient names, SSNs, or other identifiable information). |
| **Confidence Threshold** | Established a rule where any medical answer with a **Faithfulness Score below 0.8** is automatically flagged for human-doctor review before being shown to clinicians. |

### Why This Project Matters in 2026

- **RAG is King**: Every enterprise is building RAG systems. Knowing how to audit one is a rare, high-paying skill.
- **Liability Focus**: Solves the "Hallucination" problem—the #1 concern for Legal Departments.
- **High-Stakes Domain**: Auditing Healthcare AI proves you can handle the most sensitive data environments.
