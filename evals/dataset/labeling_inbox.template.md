# Labeling inbox

Copy this file to `evals/dataset/labeling_inbox.md`. That copy is gitignored.
Replace every `<placeholder>`, and delete any `PASSAGE` or `OR` lines you do not need.

Start each question with a line that is exactly `---`.

- `split` is `dev` or `test`.
- `answerable` is `yes` or `no`.
- If `answerable` is `yes`, `category` is one of `single_fact`, `table_lookup`, `overlap_dup`, `ug_vs_grad`, `multi_passage`.
- If `answerable` is `no`, `category` is `unanswerable_near_miss` or `unanswerable_out_of_scope`, leave `reference_answer` empty, and delete the passage lines.
- `reference_answer` is your own paraphrase, 40 words max. Do not paste a document sentence into it.
- Each `PASSAGE` must be copied exactly from `data/processed/<doc_id>.txt`.
- Passage lines in a row are all required. A line that is exactly `OR` starts an alternative. Any one group is enough.
- Put a short quote on the `PASSAGE:` line. For more than one line, put `PASSAGE:` on its own line, paste the quote, then a line that is exactly `END PASSAGE`.

---
id: <id>
split: <dev or test>
category: <category>
question: <question>
answerable: <yes or no>
reference_answer: <paraphrase, 40 words max>
notes: <optional>

doc_id: <doc_id>
PASSAGE: <exact quote>

doc_id: <doc_id>
PASSAGE:
<exact quote line one>
<exact quote line two>
END PASSAGE

OR

doc_id: <other_doc_id>
PASSAGE: <alternative exact quote>
