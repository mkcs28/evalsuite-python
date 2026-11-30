# Evaluating LLMs and AI systems

```python
import evalsuite as es

# run a model over prompts, with an on-disk cache, concurrency and retries
runs = es.run_model(prompts, "openai:gpt-4.1-mini", system="Answer briefly.", temperature=0)
runs = es.run_model(prompts, "anthropic:claude-haiku-4-5")
runs = es.run_model(prompts, "gemini:gemini-2.5-flash")
runs = es.run_model(prompts, "ollama:llama3.1")                                  # local server
runs = es.run_model(prompts, "compatible:my-model", base_url="http://host:8000/v1")
```

API keys are read only from environment variables (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`,
`MISTRAL_API_KEY`) and are never written anywhere. Rate limits are retried with back-off; a bad key or request
fails at once.

```python
es.agent_report(episodes)                       # success, steps, tool-call accuracy, cost
es.conversation_report(dialogues)               # per-turn and whole-dialogue quality
es.cost_quality_report(runs_by_model, prices=...).pareto()
es.contamination_check(test_items, training_corpus)
es.bradley_terry(pairwise_votes, n_resamples=1000)   # ratings with intervals and rank intervals
```
