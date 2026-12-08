# License of the paper and the results

The paper (`paper/`), the figures it produces and the result files in `results/` are licensed under the
Creative Commons Attribution 4.0 International License (CC BY 4.0):
https://creativecommons.org/licenses/by/4.0/

The code is licensed under the MIT License (`LICENSE.md`).

The training and validation text comes from FineWeb-Edu (HuggingFaceFW/fineweb-edu), released under the
ODC-By 1.0 license and subject to the Common Crawl terms of use. The CC BY 4.0 license above does not cover that
text or what is directly derived from it, which remain under ODC-By 1.0 and the Common Crawl terms of use:

- the prompts quoted verbatim in `results/circuito/*.json` (field `prompt_modelo`, the first 200 characters of
  validation documents) and the text samples printed in the paper's appendix;
- the BPE tokenizer and the trigram vocabularies in `assets/`, which were trained on FineWeb-Edu text.
