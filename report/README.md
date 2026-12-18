# Report contribution for Overleaf

This package contains Abid Ahmed Reda's detector contribution and shared front matter. It does not include or invent Joris's clustering results or Julian's adaptation results. The three group members are listed as authors so the document can become the shared final report.

## Open in Overleaf

1. Create a new project using Upload Project and select the supplied ZIP.
2. Keep `main.tex` as the main document. Use pdfLaTeX and the normal BibTeX bibliography workflow.
3. Edit `sections/introduction.tex`, `sections/detection.tex` and `sections/conclusion.tex`. Numeric table values and figures already come from verified experiment records.
4. Add the teammates' sections before the conclusion using the commented input lines in `main.tex`. Revise the shared abstract and final conclusion after their results are verified.

The official CVPR style and bibliography style are included, with their exact source revision in `TEMPLATE_SOURCE.txt`. The page size, margins, column widths and main font size follow that template. There is no separate cover or contents page.

## Page budget

The assignment text supplied in the conversation explicitly states: "The page limit is 5 pages (excluding references)." The title and abstract occupy the first normal report page. They are not an extra excluded cover page. No later instructor instruction changing that rule has been supplied.

This detector draft is deliberately compact. Its compiled page count is recorded in the delivery validation. The teammates should add their own sections within the combined five-page body budget. If a stricter five-page total is later imposed, shorten discussion and shared front matter first rather than shrinking CVPR margins or fonts.

To insert only the detector section into another CVPR project, copy `sections/detection.tex`, `numbers.tex`, `tables/primary_results.tex` and the two figure PDFs. Load `numbers.tex` in that project's preamble, merge the six entries from `references.bib`, and insert `\input{sections/detection}` in the body. The introduction and conclusion files can be used as shared material or revised by the group.

## Evidence and interpretation

`evidence_map.json` links every numeric table cell to three completed runs and their metric hashes. `numbers.tex` is generated from the same saved metrics. `figures/pipeline.pdf` describes implemented behavior. `figures/calibration.pdf` uses the frozen original group-mask checkpoints under the two decision rules. The report distinguishes unfamiliar recognition, binary malicious alerts and false positives.

The source of truth is `../docs/evidence/full_study.json` and `../docs/evidence/extension_study.json`. Training used the original recorded source versions; this writing package changes no model or experiment. No new GPU work is required to compile it.

Joris's branch `research/alert-clustering` was reviewed at `1abfe3b`. It contains the discovery implementation but its documentation still reports synthetic tests only. The supplied slides contain real-run discovery numbers without accompanying metric artifacts here. Julian's accessible fork has no new adaptation commits at the review snapshot. Those components remain the respective authors' responsibility in this draft.
