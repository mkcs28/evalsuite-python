# Reporting checklists

`report_card` fills in the results items of a reporting guideline from your evaluation and marks which items
still need your own text.

```python
import evalsuite as es

card = es.report_card(y, risk, standard="tripod-ai")    # prediction models
card = es.report_card(y, risk, standard="stard")        # diagnostic accuracy, with the 2×2 table
card = es.report_card(y, risk, standard="consort-ai")   # trials of AI interventions
card = es.report_card(y, risk, standard="tripod-llm")   # studies of large language models
card = es.report_card(y, risk, standard="decide-ai")    # early clinical evaluation
card.save("results.html")
```

Item numbers follow the published checklists (TRIPOD+AI 2024, STARD 2015, CONSORT-AI 2020, TRIPOD-LLM 2025,
DECIDE-AI 2022). The card covers the items EvalSuite can compute; items about study design, the model itself
and its deployment are listed for you to complete.
