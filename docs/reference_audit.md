# ED manuscript reference audit

This audit covers the 28 unique citations in the ED manuscript at `e3636b4`. The revised claims are in [`paper/paper.tex`](../paper/paper.tex); source metadata is in [`paper/references.bib`](../paper/references.bib).

## Corrected or replaced

| Original citation | Finding and disposition |
| --- | --- |
| Chan, Farias & Reyes (2016) | The cited pages fall within Xu, Caramanis & Mannor’s [*Statistical Optimization in High Dimensions*](https://doi.org/10.1287/opre.2016.1504). Replaced with [Hu, Chan & Dong (2025)](https://doi.org/10.1287/mnsc.2021.02781), which studies forecast-driven baseline and surge nurse staffing. |
| Golrezaei et al. (2026) | The published paper is [*Online Resource Allocation with Convex-Set Machine-Learned Advice*](https://doi.org/10.1287/opre.2023.0338), by Negin Golrezaei, Patrick Jaillet, and Zijie Zhou. It studies robustness to inaccurate advice and performance with accurate advice. The adaptive-regret attribution was removed. |
| Hoot et al. (2008) | The [forecasting article](https://doi.org/10.1016/j.annemergmed.2007.12.011) lists Hoot, LeBlanc, Jones, Levin, Zhou, Gadd, and Aronsky. It supports the discrete-event forecasting precedent. |
| Johnson et al. (2023) | The full [MIMIC-IV article](https://doi.org/10.1038/s41597-022-01899-x) does not support NHAMCS calibration. The sensitivity experiment uses [MIMIC-IV Clinical Database Demo v2.2](https://doi.org/10.13026/dp1f-ex47), with hospital admission type as an acuity proxy. The [2022 NHAMCS tables](https://www.cdc.gov/nchs/data/nhamcs/web_tables/2022-nhamcs-ed-web-tables.pdf) support the national triage context. The stress-test inputs are synthetic: `src/calibration.py` fits generated Poisson counts, and the manuscript’s service-time parameters were not estimated from NHAMCS. |
| Sridhar et al. (2013); Golshani et al. (2019) | No matching publications were verified for the listed records. The revised crowding claim is supported by the systematic reviews of [Hoot & Aronsky (2008)](https://doi.org/10.1016/j.annemergmed.2008.03.014) and [Morley et al. (2018)](https://doi.org/10.1371/journal.pone.0203316). |
| Roy et al. (2020) | [PubMed](https://pubmed.ncbi.nlm.nih.gov/33089020/) lists Dan Cutright and Mahesh Gopalakrishnan. The article supports covariate adjustment in radiotherapy plan-quality monitoring; the ED detector instead weights its arrival signal. |
| Zinkevich (2003) | Corrected the page range to 928–935 using the [ACM record](https://dl.acm.org/doi/10.5555/3041838.3041955) and the eight-page [AAAI proceedings paper](https://cdn.aaai.org/ICML/2003/ICML03-120.pdf). The cited regret result pertains to online convex programming. |

## Retained

| Source | Claim supported in the revision |
| --- | --- |
| [Ben-Tal, El Ghaoui & Nemirovski (2009)](https://press.princeton.edu/books/hardcover/9780691143682/robust-optimization); [Bertsimas & Sim (2004)](https://doi.org/10.1287/opre.1030.0065) | Robust optimization and uncertainty budgets as background for the reservation heuristic. |
| [Nohadani & Roy (2017)](https://doi.org/10.1080/24725579.2017.1296907) | Time-dependent uncertainty sets in radiation therapy. |
| [Page (1954)](https://doi.org/10.1093/biomet/41.1-2.100); [Lorden (1971)](https://doi.org/10.1214/aoms/1177693055); [Moustakides (1986)](https://doi.org/10.1214/aos/1176350164) | CUSUM, the classical worst-case delay criterion, and optimality for the corresponding matched change-point model. |
| [Sonesson & Bock (2003)](https://doi.org/10.1111/1467-985X.00256); [Unkel et al. (2012)](https://doi.org/10.1111/j.1467-985X.2011.00714.x) | Prospective public-health surveillance and sequential outbreak-detection methods. |
| [Hazan, Agarwal & Kale (2007)](https://doi.org/10.1007/s10994-007-5016-8); [Besbes, Gur & Zeevi (2015)](https://doi.org/10.1287/opre.2015.1408) | Regret guarantees for specific online convex algorithms and dynamic regret in nonstationary stochastic optimization. The ED policy is evaluated by paired costs. |
| [Sun et al. (2023)](https://doi.org/10.1111/poms.14058) | Anesthesiologist scheduling with distinct workload-equity and demand-risk objectives. |

## Removed

| Original citation | Reason |
| --- | --- |
| [Ben-Tal et al. (2004)](https://doi.org/10.1007/s10107-003-0454-y); [Bertsimas, Brown & Caramanis (2011)](https://doi.org/10.1137/080734510) | The adjustable robust-programming characterization was dropped; the ED policy uses an alarm and a reservation heuristic. |
| [Delage & Ye (2010)](https://doi.org/10.1287/opre.1090.0741); [Wiesemann, Kuhn & Sim (2014)](https://doi.org/10.1287/opre.2014.1314) | The cited work studies distributionally robust methods; it does not establish the runtime comparison previously asserted for this ED model. |
| Besbes, Gur & Zeevi (2014); [Hall & Willett (2015)](https://arxiv.org/abs/1307.5944) | The 2014 journal record was not verified. The narrower statement about dynamic regret uses the verified 2015 Besbes et al. article. Hall & Willett study online convex optimization with dynamical models. |
| Lai (1995); [Tartakovsky, Nikiforov & Basseville (2014)](https://doi.org/10.1201/b17279) | The original Lai title, journal, and pages did not match the [publisher record](https://doi.org/10.1111/j.2517-6161.1995.tb02052.x). The revised CUSUM discussion uses the original criterion and optimality papers. |
| [Green, Savin & Wang (2006)](https://doi.org/10.1287/opre.1060.0242) | The article studies service in a diagnostic facility; the ED-specific simulation precedent is Hoot et al. |

The revision also cites the [AHRQ ESI handbook](https://www.govinfo.gov/app/details/GOVPUB-HE20_6500-PURL-gpo23161) for the five-level scale and [MIMIC-IV-ED v2.2](https://doi.org/10.13026/5ntk-km72) as a future source of recorded triage acuity.
