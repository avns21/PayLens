# PayLens study guide

Spend 15 minutes per stage. Predict the result before running the experiment.

| Stage and code | Study | Try this | Design question |
| --- | --- | --- | --- |
| 1. Evidence · evidence.py | JSON, APIs, event IDs and ground truth | Compare TX-102 and TX-105 in the dashboard. Count distinct capture IDs. | Why hide the simulator label and rules output from the model? |
| 2. Retrieval · retrieval.py | RAG means retrieving relevant context before generating an answer. A chunk is one searchable piece of text. | Search for “provider responded too late” in both modes. Read RB01 and RB06. | Why keep a whole short runbook together instead of splitting by character count? |
| 3. Embeddings · embeddings.py | An embedding is a vector representing text. Normalization makes a dot product measure cosine similarity. Reciprocal rank fusion combines positions from two rankings. | Compare “webhook” with “notification arrived twice”. | When does exact word matching help more than semantic similarity? |
| 4. Agent · agent.py | Tools are typed functions. State holds messages and observations. A graph controls the next step. | Run python -m unittest test_agent.Integration.test_tool_loop. Trace each scripted call. | Why let the agent choose when to search, but enforce the step limit in Python? |
| 5. Verification · test_agent.py | Grounding, abstention, precision and recall | Find the test for E88. Try citing an existing but irrelevant event. | Why does a valid citation ID fail to prove a claim? |
| 6. Next experiment | Retrieval Recall@2 vs diagnosis accuracy | Write five unseen questions and expected document IDs before testing keyword and hybrid modes. | Could retrieval succeed while the final diagnosis fails? |

First checkpoint: explain why TX-105 supports a repeated delivery finding but cannot establish the customer's final balance. A second capture ID in TX-102 warrants review, but split captures remain possible.

## Live setup · environment variables

Run PayLens Live with Shift+Cmd+B on macOS. The VS Code task prompts for a masked key. Only the API needs it. Compare the local retrieval preview with the live investigation button. Why keep provider credentials out of the dashboard and repository?

## Live debugging · tool selection

Compare the HTTP 400 and 429 tests in test_agent.py. A rejected request needs diagnosis, while rate limiting calls for waiting. Why let the model choose a tool automatically but still require a cited finish action? Try the plain-answer test and follow the correction message through the graph.

## TX-105 · model output vs execution

The live default uses a JSON action in plain text. Pydantic checks the action name, then the corresponding tool validates its inputs. Compare E1 with E2 and E3. Why can a valid tool call still produce an unsupported conclusion? Try test_json_actions_validate_and_recover to see a forbidden action and an empty recommendation rejected.
