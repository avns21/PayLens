# PayLens

A payment investigation sandbox. Did a customer get charged twice, or did the provider deliver the same notification twice? Inspect the event timeline, compare a deterministic baseline and ask a tool-calling agent to investigate.

This branch repurposes the existing repository for PayLens. Earlier RTL history belongs to a separate project.

## Run locally

Python 3.12. No credentials needed for evidence, rules, tests or retrieval.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r retrieval.txt
sh setup_model.sh
python -m unittest -v
python -m uvicorn api:app --port 8000
```

In a second terminal in the same directory run `.venv/bin/python -m streamlit run ui.py`. Visit http://localhost:8501 or http://localhost:8000/docs. For keyword-only retrieval skip retrieval.txt and the model download. The setup script uses curl and shasum to fetch and check the MiniLM ONNX export and tokenizer.

For live mode, set GROQ_API_KEY in the API process environment before starting it. In zsh use `read -rs 'GROQ_API_KEY?Groq key: '` followed by `export GROQ_API_KEY`. Never commit keys. Only use synthetic data. Live calls send your question and selected evidence to Groq. Each run can use up to six model requests. No requests are made by the baseline or retrieval preview.

## Investigate

| Checkout | Check |
| --- | --- |
| TX-101 | Did authorization arrive after the timeout? |
| TX-102 | Are there two distinct captures? Could they be split shipments? |
| TX-103 | Did capture fail after authorization? |
| TX-104 | How could a captured order remain pending? |
| TX-105 | Does the same webhook ID appear twice? |

The generator adds 50 seeded variants including normal and incomplete cases. It varies times and references across seven templates. These are practice fixtures, not an independent accuracy benchmark.

## How it works

* FastAPI exposes scoped event views. The agent uses the same handlers in process. It cannot choose another checkout or access baseline findings.
* LangGraph lets the model select a source, search guidance or finish. Each report must cite at least one observed event. The server validates IDs, not the meaning of claims. Human review is required.
* Six short runbooks each form one chunk. Hybrid mode combines token overlap and cosine similarity via reciprocal rank fusion. MiniLM runs locally through ONNX Runtime. Set RETRIEVAL_MODE=keyword to compare.
* Data is in memory. No production connections, money movement, persistent vector database or live model accuracy claim. Tests use scripted calls for the model.

[Learn alongside the implementation](STUDY.md)

### Live development

In VS Code, run the PayLens Live build task and enter a Groq key in the masked prompt. The task starts a local API on 8011 and a dashboard on 8511. The default LangGraph loop parses JSON actions from ordinary model text, then runs validated local tools. Native function calling is experimental. Inspect the trace for validation failures and compare citations against actual events before trusting any conclusion.
