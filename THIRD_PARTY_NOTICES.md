# Third-party notices

CATELib's original code is licensed under MIT. Upstream copyright and permission
notices are retained below for the referenced implementation lineage; they are
not replaced by CATELib's copyright notice. Method papers are cited in source
modules. These acknowledgements do not imply endorsement or exact reproduction.

## Single-Cause Perturbation reference implementations

Source: https://github.com/ZhaozhiQIAN/Single-Cause-Perturbation-NeurIPS-2021

Relevant CATELib modules: `catelib/methods/static/neural/scp.py`, `vsr.py` and
`deconfounder.py`. These are rewritten/adapted implementations of the referenced
baseline constructions. Training, validation and some numerical conventions differ;
see each module's description. The upstream DR-CRN implementation also references
CFR's discrepancy computation, whose notice is retained in the next section.

```text
MIT License

Copyright (c) 2021 Zhaozhi Qian

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Counterfactual Regression reference

Source: https://github.com/clinicalml/cfrnet

Relevant CATELib methods: TARNet/CFR and the SCP DR-CFR first-stage variant.
CATELib uses local PyTorch adaptations rather than distributing the upstream
TensorFlow implementation. The upstream reference notice is retained here.

```text
Copyright 2017 Clinical Machine Learning Group

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

## Separately installed dependencies

NumPy, SciPy, scikit-learn, PyTorch, POT, joblib, pandas, Matplotlib, NetworkX and pydot are installed
as dependencies. Their source distributions, binaries, datasets and licence texts
are not vendored into CATELib. Each remains governed by its own licence, including
any bundled third-party components. CATELib's MIT licence does not relicense them.

The optional notebook environment uses IPython and ipykernel. The test extra
uses pytest. The optional identification cross-check invokes DoWhy in an
isolated uv environment. CATELib uses NetworkX for graph operations and
pydot for parsing directed graph text. See docs/credits.md for project links,
research references and dataset sources.

## Research references versus included code

CISI, CIHSI, NCoRE, TECE and DR are local paper-based implementations, with their
implementation choices documented in the method modules. EconML and CEVAE links
are research/reference links, not bundled copies of those libraries. No CEVAE
source is included in this distribution. Original papers should also be credited
when their methods are used.

## Dosage Combination Network

Architecture adapted from Schweisthal et al.'s MIT-licensed `src/models/dynamic_net.py` at `f781ab56bb044773ffe559f1686ea36ae8cee82a`.

Source: https://github.com/JSchweisthal/ReliableDosageCombi/blob/f781ab56bb044773ffe559f1686ea36ae8cee82a/src/models/dynamic_net.py

```
MIT License

Copyright (c) 2023 Jonas Schweisthal

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

The referenced dynamic_net.py credits the [VCNet implementation](https://github.com/lushleaf/varying-coefficient-net-with-functional-tr/tree/a2e95381577dc3ee73a55e0f569c2335e042455e)
by Nie et al. ([ICLR 2021](https://openreview.net/forum?id=RmB-88r9dL)).
This is an upstream architecture reference. The Schweisthal notice covers
the cited adaptation and makes no grant for third-party VCNet source.

## CausalPFN checkpoint-compatible architecture

CATELib adapts the CausalPFN TabDPT architecture and checkpoint parameter
layout for its own PyTorch implementation. See [the authors' repository](https://github.com/vdblm/CausalPFN)
and [the CausalPFN license](LICENSE-CausalPFN), reproduced from
[upstream LICENSE](https://github.com/vdblm/CausalPFN/blob/b7ed2f1e1d58a83c608d08ced3dee955f0a7c221/LICENSE).
For the earlier architecture see [TabDPT](https://arxiv.org/abs/2410.18164). CATELib uses its own episode
training and inference workflow. Model weights are obtained separately.

## HyperITE and adversarial de-confounding

The HyperITE learners follow Chauhan et al. (AISTATS 2024) and reference
the [MIT-licensed HyperITE repository](https://github.com/jmdvinodjmd/HyperITE).
SNet+ and DRCFR+ were implemented from the architecture and objectives in
[Chauhan et al. (AISTATS 2023)](https://proceedings.mlr.press/v206/chauhan23a.html),
which links the [Code Ocean capsule](https://codeocean.com/capsule/1529546).
The MIT-licensed SNet+ export (copyright
2023 Vinod Kumar Chauhan) was also used as a reference for checking SNet+ and its reversal schedule. The implementations use
CATELib's training loop.

The following notice accompanies the [HyperITE reference](https://github.com/jmdvinodjmd/HyperITE/blob/0b43b857d314a93cf99365868ff24a013ef918e2/LICENSE).
The SNet+ export carries the attribution Copyright (c) 2023 Vinod Kumar Chauhan
under the same MIT permission and warranty terms.

```text
MIT License

Copyright (c) 2024 Vinod Kumar Chauhan

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Research data and evaluation software

The ACTG 175 trial extract is retrieved separately from the Stanford teaching
repository. CATELib does not redistribute its participant records. The
IHDP and ACIC analyses require separately supplied source tables. The diabetes
example uses scikit-learn's installed dataset. The original sources and
distribution links are listed in docs/credits.md.

The selection metrics use independently implemented formulas. The reference
repositories cate-estimator-selection, CATESelection, Caussim and
hyperparam-sensitivity are credited for benchmark definitions and conventions
in docs/metrics.md. Their source code is not part of the CATELib distribution.
