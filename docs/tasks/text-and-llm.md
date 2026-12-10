# Text and LLM systems

```python
import evalsuite as es

refs = ["the cat sat on the mat", "a quick brown fox"]
hyps = ["the cat sat on a mat", "a quick brown dog"]

print(es.bleu(refs, hyps), es.chrf(refs, hyps), es.ter(refs, hyps))
print(es.rouge_l(refs, hyps), es.exact_match(refs, hyps), es.token_f1(refs, hyps))
print(es.wer(refs, hyps), es.cer(refs, hyps))  # speech recognition, as jiwer
```

BLEU, chrF and TER match sacreBLEU; ROUGE matches rouge-score. Every corpus metric works with `bootstrap_ci` and
`compare`, which resample examples, so two systems can be compared on the same test set.

**LLM systems.** Retrieval-augmented generation (`rag_report`, context precision and recall, faithfulness),
judges (`judge_agreement`, position and verbosity bias), agents and tool use (`agent_report`, `tool_call_f1`),
safety (refusal and jailbreak rates) and consistency across rephrasings and languages are covered; see
[LLM evaluation](../guides/llm.md).
