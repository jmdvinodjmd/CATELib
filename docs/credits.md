# Research, software and dataset credits

When reporting an analysis, cite [CATELib](../CITATION.cff), the estimators,
evaluation procedures and datasets you used. A paper describes a method.
A repository link identifies a software source or comparison implementation.
[Third-party notices](../THIRD_PARTY_NOTICES.md) record adaptation credits
and licence terms. The licence links below identify the revisions checked.

## Learners

| CATELib implementation | Research source and software lineage |
| --- | --- |
| H-Learner and independent outcomes | Chauhan, Clifton, Nigam and Clifton, [composite treatments and outcomes](https://arxiv.org/abs/2502.08282) · [H-Learner repository](https://github.com/jmdvinodjmd/HLearner) |
| S, T, X and regression learners | Künzel et al., [meta-learners](https://doi.org/10.1073/pnas.1804597116). The neural and structured learners extend the treatment representation. |
| R and DR learners | Nie and Wager, [R-Learner](https://doi.org/10.1093/biomet/asaa076) · Kennedy, [doubly robust CATE](https://arxiv.org/abs/2004.14497). [EconML](https://github.com/py-why/EconML) is a comparison reference. |
| Causal forests and DML | [Wager and Athey](https://doi.org/10.1080/01621459.2017.1319839) · [Generalized Random Forests](https://doi.org/10.1214/18-AOS1709) · [Double machine learning](https://doi.org/10.1093/ectj/utx013). CATELib implements its own tree growth and local fits. |
| SCP, VSR and deconfounder | [Qian, Curth and van der Schaar](https://proceedings.neurips.cc/paper/2021/hash/c793b3be8f18731f2a4c627fb3c6c63d-Abstract.html) · [adapted baseline repository and licence](https://github.com/ZhaozhiQIAN/Single-Cause-Perturbation-NeurIPS-2021/blob/c1dd837bf4afc91d2a64a3afab759a21cbdc65cb/LICENSE) · [Wang and Blei](https://arxiv.org/abs/1805.06826) |
| TARNet, CFR and SCP discrepancy lineage | [Shalit, Johansson and Sontag](https://proceedings.mlr.press/v70/shalit17a.html) · [CFRNet licence](https://github.com/clinicalml/cfrnet/blob/e5080335b1d0b66ff30de7129ce4c096e84816a6/LICENSE) |
| HyperITE variants | [Chauhan et al., AISTATS 2024](https://proceedings.mlr.press/v238/chauhan24a.html) · [original repository](https://github.com/jmdvinodjmd/HyperITE) · [licence](https://github.com/jmdvinodjmd/HyperITE/blob/0b43b857d314a93cf99365868ff24a013ef918e2/LICENSE) |
| SNet+ and DRCFR+ | [Chauhan et al., AISTATS 2023](https://proceedings.mlr.press/v206/chauhan23a.html) · [companion capsule](https://codeocean.com/capsule/1529546). The SNet+ export helped check the architecture and reversal schedule. |
| DC-Net | [Schweisthal et al.](https://arxiv.org/abs/2305.19742) · [adapted dynamic network](https://github.com/JSchweisthal/ReliableDosageCombi/blob/f781ab56bb044773ffe559f1686ea36ae8cee82a/src/models/dynamic_net.py) · [licence](https://github.com/JSchweisthal/ReliableDosageCombi/blob/f781ab56bb044773ffe559f1686ea36ae8cee82a/LICENSE). That file credits [VCNet](https://openreview.net/forum?id=RmB-88r9dL) and its [repository](https://github.com/lushleaf/varying-coefficient-net-with-functional-tr). |
| CausalPFN | [CausalPFN](https://arxiv.org/abs/2506.07918) · [adapted architecture and checkpoint format](https://github.com/vdblm/CausalPFN) · [TabDPT](https://arxiv.org/abs/2410.18164) · [licence](../LICENSE-CausalPFN). [Pretrained weights](https://huggingface.co/vdblm/causalpfn) are obtained separately. |
| CISI, CIHSI, NCoRE and TECE | Local implementations based on the [CISI workshop paper](https://causal-machine-learning.github.io/kdd2025-workshop/papers/8.pdf), [CIHSI paper](https://arxiv.org/abs/2608.22024), [NCoRE paper](https://arxiv.org/abs/2103.11175) and [task embedding paper](https://doi.org/10.1145/3308558.3313744). See the module docstrings for departures from each specification. |

## Evaluation and study design

- [Model-selection scores and code references](metrics.md#sources) cover
  Mahajan et al., Curth and van der Schaar, Doutreligne and Varoquaux,
  Yu and Sun, and Machlanski et al. The metric implementations use the
  published definitions and document differences from released benchmarks.
- [Dudík, Langford and Li](https://arxiv.org/abs/1103.4601) describe doubly
  robust policy evaluation. [Yadlowsky et al.](https://doi.org/10.1080/01621459.2024.2393466)
  describe targeting curves and rank-weighted treatment effects.
- [Identification](api/identification.md) uses [NetworkX](https://networkx.org/)
  and [pydot](https://github.com/pydot/pydot). [DAGitty](https://dagitty.net/manual-3.x.pdf)
  supplies a syntax reference. [LaPlante and Perković](https://proceedings.mlr.press/v238/laplante24a.html)
  supply the conditional adjustment reference. [DoWhy](https://www.pywhy.org/dowhy/)
  provides an optional independent total-effect report.
- [Assumption checks](api/diagnostics.md) cite the methods and their limits.
  [Eulig et al.](https://arxiv.org/abs/2305.09565) and their [repository](https://github.com/eeulig/dag-falsification)
  motivate graph checks. CATELib uses a separate residual permutation screen. [cobalt](https://cran.r-project.org/package=cobalt)
  is a balance diagnostics reference. The local joint-action window is a
  descriptive CATELib screen.
- [Robustness](api/robustness.md) draws on [DoWhy refutation designs](https://www.pywhy.org/dowhy/main/user_guide/effect_inference/refute.html),
  [negative controls](https://pmc.ncbi.nlm.nih.gov/articles/PMC3053408/),
  [Efron's bootstrap](https://doi.org/10.1214/aos/1176344552) and
  [Tan's sensitivity model](https://doi.org/10.1198/016214506000000023).
  The binary bounds use empirical strata. [B-Learner](https://proceedings.mlr.press/v202/oprescu23a.html)
  is related work. The additive bias envelope and recommendation agreement
  summaries are CATELib calculations.

## Data and example analyses

| Data or study | Credit and use |
| --- | --- |
| ACTG 175 | [Hammer et al., 1996](https://doi.org/10.1056/NEJM199610103351501) and the AIDS Clinical Trials Group Study 175 team. Public extract documented by Michal Juraska and contributors in [speff2trial](https://doi.org/10.32614/CRAN.package.speff2trial). [Stanford teaching CSV](https://github.com/stanford-mse-125/book/blob/9d9cdfa3597ca96807549a98d223e088d70376b3/data/clinical-trial/ACTG175.csv). [Zhang, Tsiatis and Davidian, 2008](https://pmc.ncbi.nlm.nih.gov/articles/PMC2574960/) report the four week-20 means. |
| Diabetes | [Efron, Hastie, Johnstone and Tibshirani, 2004](https://doi.org/10.1214/009053604000000067) · [scikit-learn loader](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_diabetes.html). CATELib reuses baseline features and simulates assignment and outcomes. |
| Holistic modelling | [Causal AI for Personalised Treatments Needs a Holistic Approach](https://openreview.net/forum?id=KPrzYB2IEj), Appendix B and the supplementary simulation notebook. These specify the synthetic responses, feature construction, policy comparisons and metrics in the [analysis](../analyses/holistic_modelling/README.md). |
| IHDP | [Infant Health and Development Program, ICPSR 9795](https://www.icpsr.umich.edu/web/HMCA/studies/9795). The holistic supplement names the [EconML repository](https://github.com/py-why/EconML) and the study-specific path `econml/data/ihdp/sim.csv`. The archive and the derived table need not have identical fields. |
| ACIC 2016 | [Dorie et al., competition description](https://doi.org/10.1214/18-STS667) · [causallib distribution](https://github.com/BiomedSciAI/causallib/tree/master/causallib/datasets/data/acic_challenge_2016). The holistic analysis uses locally supplied inputs and its own simulated outcomes. |
| Composite simulation | The [H-Learner study](https://arxiv.org/abs/2502.08282) motivates the setting. The [CATELib generator](../catelib/datasets/composite.py) is a separate simulation with explicit ground truth. |

## Computing tools

[NumPy](https://numpy.org/), [SciPy](https://scipy.org/), [pandas](https://pandas.pydata.org/),
[scikit-learn](https://scikit-learn.org/), [PyTorch](https://pytorch.org/),
[Python Optimal Transport](https://pythonot.github.io/), [joblib](https://joblib.readthedocs.io/)
and [Matplotlib](https://matplotlib.org/) provide numerical, training and plotting tools.
[Jupyter](https://jupyter.org/) and [IPython](https://ipython.org/) support the notebooks.
[uv](https://docs.astral.sh/uv/) manages environments and [pytest](https://pytest.org/)
supports testing. See [package metadata](../pyproject.toml) for installation requirements.
