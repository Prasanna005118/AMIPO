# AMIPO: Novelty Assessment and Related-Work Matrix

**Review date:** 31 December 2026  
**Scope:** Targeted literature review for Gap 2 (comparison against published approaches).  
**Status:** Focused search and candidate selection; not a systematic review and not evidence of priority over every publication.

## 1. AMIPO's research question

AMIPO should be positioned as an **identity-centric, multi-dimensional privacy-risk assessment and protection framework** for social-platform data. Its subject is not merely multimodal content generation or cross-platform account matching. It studies several distinct ways identity can be inferred from a person's digital footprint:

1. Stylometric/authorship inference.
2. Profile/metadata-based identity inference.
3. Temporal fingerprinting.
4. Behavioural/sequence fingerprinting.
5. Cross-platform account linkage.
6. Joint multimodal identity inference.

These are six *attack families* or *inference pathways*, not six completely independent privacy concepts. The multimodal attacker is a joint-signal attack and can overlap with the single-family pathways. The paper must state this explicitly.

AMIPO's intended experimental contribution is to provide specialized attackers and protectors for these pathways, measure family-specific leakage, examine residual leakage after protection (including adaptive attackers), and measure utility separately. Results should remain protocol-specific; an aggregate score such as ILI is only defensible when its inputs are calibrated and comparable.

## 2. What prior work already establishes

The broad claim that no previous work combines multiple social-media privacy risks is **not defensible**. The most important near-neighbours are:

### 2.1 Framework-level and benchmark-level near-neighbours

| Work | What it does | What overlaps with AMIPO | Important distinction / consequence |
|---|---|---|---|
| Alam et al., **Comprehensive Privacy Risk Assessment in Social Networks Using User Attributes, Social Graphs, and Text Analysis**, ACM Hypertext 2025, DOI: [10.1145/3720553.3746686](https://doi.org/10.1145/3720553.3746686) | CPRS combines profile attributes, graph structure and user-generated content into a weighted privacy-risk score; evaluated on SNAP Facebook Ego and Koo. | Very close to the general claim of comprehensive, multi-dimensional social-network privacy-risk assessment and aggregated risk scoring. | CPRS's three components are attribute-, graph- and content-based risk factors; the paper describes temporal dynamics and multimodal content as future directions. It is a risk-scoring/dashboard framework, not AMIPO's six specialized identity-inference attacker/protector tracks and adaptive attack–protect evaluation. This is the **mandatory closest framework comparator**. |
| Peng et al., **What Your Posts Reveal: A Benchmark and Agentic Framework for User-Level Privacy Leakage on Social Media** (SopriBench / Argus), arXiv:2606.06784, 5 June 2026 | User-level, cumulative privacy inference from public posts across text, images and metadata; introduces a synthetic benchmark and Privacy Exposure Score (PES). | Very close to user-level, cross-post, multimodal privacy-risk assessment. | Primary targets are inferred attributes such as home, workplace and routines using cross-post evidence; the framework is an inference benchmark/agent, not a multi-family identity-attribution and protection pipeline. It is a **mandatory benchmark-level comparator**. |
| Sun et al., **MultiPriv: Benchmarking Individual-Level Privacy Reasoning in Vision-Language Models**, ICML 2026, PMLR 306 | Benchmarks privacy reasoning from fragmented multimodal data, including attribute detection, cross-image re-identification and chained inference. | Overlaps with joint inference from distributed information and individual-level privacy assessment. | Focuses on VLM reasoning over image/name/attribute profiles, not the full social-media identity attack taxonomy or protection lifecycle. **Contextual benchmark**, not a matched protector baseline. |
| Maraj et al., **Privacy-Preserving User Profiling Using MLP-Based Data Generalization**, Applied Sciences 16(2), 848 (14 January 2026), DOI: [10.3390/app16020848](https://doi.org/10.3390/app16020848) | Generalizes demographic, location, accessibility, preference and behaviour data using an MLP-based abstraction method; evaluates re-identification risk and utility. | Important overlap with heterogeneous user-profile data, behaviour and privacy–utility protection. | It is a user-profiling/generalization method, not a framework with distinct stylometric, temporal, behaviour, cross-platform and joint identity attackers. Its paper reports limitations involving small/curated data; preference-model examples include only 30 manually generated samples. **Candidate matched method for metadata/profile features**, with cautious interpretation. |
| Jia et al., **Multidimensional social signature de-anonymizes low-sensitivity data**, Scientific Reports 15, 31916 (29 August 2025), DOI: [10.1038/s41598-025-16663-5](https://doi.org/10.1038/s41598-025-16663-5) | Constructs multidimensional signatures from anonymous interaction data and demonstrates user identification across ten datasets. | Shows that seemingly low-sensitivity behavioural/interaction traces can identify users; supports AMIPO's motivation to evaluate more than explicit profile attributes. | It is an identification attack study focused on interaction/social signatures, not a comprehensive protector framework across AMIPO's six families. **Important threat-model/behavioural related work**. |
| Karwatzki & Trenz, **The multidimensional nature of privacy risks**, Information Systems Journal (2022), DOI: [10.1111/isj.12386](https://doi.org/10.1111/isj.12386) | Conceptualizes and measures several perceived privacy-risk dimensions (physical, social, psychological, career, etc.). | Establishes that privacy risk is multidimensional as a general concept. | It studies perceived privacy risks in digital services, not computational identity-inference attack families. **Conceptual background only**, not a technical baseline. |

### 2.2 Family-specific attack and protection literature

| AMIPO family | Relevant published work | Method / finding | Baseline decision |
|---|---|---|---|
| Stylometric | Xing et al., **ALISON: Fast and Effective Stylometric Authorship Obfuscation**, AAAI 2024, DOI: [10.1609/aaai.v38i17.29901](https://doi.org/10.1609/aaai.v38i17.29901), [code](https://github.com/EricX003/ALISON) | Authorship obfuscation intended to preserve semantics while reducing authorship attribution; public code/data. | **Selected matched baseline candidate.** Check short-bio length and language assumptions before implementation. |
| Stylometric (additional) | Bao & Carpuat, **Keep it Private: Unsupervised Privatization of Online Text**, NAACL 2024, [ACL Anthology](https://aclanthology.org/2024.naacl-long.480/) | LLM-based rewriting balancing soundness, sense and privacy; evaluated on Reddit posts from a large author population. | **Contextual / optional matched candidate.** Relevant online-text setting but LLM compute and exact data/protocol may be heavy for the sprint. |
| Metadata/profile | Maraj et al. (2026), above; Gong & Liu, **Attribute inference attacks in online social networks**, ACM TOPS (2018), [IBM publication page](https://research.ibm.com/publications/attribute-inference-attacks-in-online-social-networks) | MLP-based profile generalization is a protection candidate; Gong & Liu demonstrate inference of private profile attributes from public social and behavioural signals. | **Matched adaptation candidate** for profile/metadata protection; preserve the distinction between metadata-based identity pair classification in AMIPO and private-attribute inference in the cited attack paper. |
| Temporal | Zhang et al., **Privacy-Preserving Method for Trajectory Data Publication Based on Local Preferential Anonymity**, Information 14(3), 157 (2023), DOI: [10.3390/info14030157](https://doi.org/10.3390/info14030157) | Chooses among suppression, splitting and dummy trajectory addition using local anonymity gain and location loss. | **Selected matched adaptation candidate** for trajectory/time-sequence data. Original location-privacy objective and utility metrics must be preserved in a reproduction note. |
| Behavioural / sequences | Pensa et al., **Pattern-Preserving k-Anonymization of Sequences and its Application to Mobility Data Mining**, PiLBA 2008, [institutional repository](https://kdd.isti.cnr.it/content/pattern-preserving-k-anonymization-sequences-and-its-application-mobility-data-mining) | Hides infrequent potentially sensitive subsequences while targeting k-anonymity and preserving sequential pattern quality. | **Selected matched adaptation candidate** if AMIPO behavioural input remains sequence-structured. Do not claim direct reproduction if AMIPO's sequence semantics differ from the paper's action/mobility sequences. |
| Behavioural / social interaction | Jia et al. (2025), above | Multidimensional interaction signatures can re-identify users from low-sensitivity traces. | **Threat-model/contextual baseline**, not a protector. Useful for motivating behavioural/interaction risk. |
| Cross-platform | Shen, Wang & Jin, **Defending against User Identity Linkage Attack across Multiple Online Social Networks**, WWW 2014 Companion, DOI: [10.1145/2567948.2577208](https://doi.org/10.1145/2567948.2577208) | k-anonymity-based countermeasure that hides selected user information to prevent linkage while retaining public information. | **Selected matched baseline candidate** for LINKSOCIAL/IC comparison. Older but directly task-aligned. Record any deviation from original UIL threat model. |
| Cross-platform (newer method) | Gao et al., **Adversarial multimodal user-generated contents generation for anti-user identity linkage**, Knowledge-Based Systems 333 (30 January 2026), DOI: [10.1016/j.knosys.2025.114978](https://doi.org/10.1016/j.knosys.2025.114978) | Generates adversarial text and image content to disrupt cross-platform identity linkage. | **Contextual / method-level comparator**, not a framework competitor. Its content-generation and text-image requirements are different from AMIPO's current feature-level protectors; do not claim a matched result unless data and implementation support it. |
| Multimodal representation | Sun et al., **Hybrid Uncertainty Metrics-Based Privacy-Preserving Alternating Multimodal Representation Learning (PAMRL)**, Applied Sciences 15(10), 5229 (2025), DOI: [10.3390/app15105229](https://doi.org/10.3390/app15105229) | Alternating multimodal representation learning with DP-SGD for unimodal encoders; evaluates membership inference on text-image and audio-visual tasks. | **Contextual / possible adaptation only.** Membership inference is not identity attribution; the modalities/tasks differ from AMIPO. |
| Multimodal privacy assessment | SopriBench (2026) and MultiPriv (2026), above | Benchmark user-level multimodal inference/exposure rather than protection. | **Evaluation-context comparators**, not protection baselines. |

## 3. Revised novelty assessment

### Claims that must NOT be made

- “The first multi-dimensional privacy-risk assessment framework for social networks.” CPRS (2025) already combines attributes, graph and content into an overall risk score.
- “The first user-level multimodal social-media privacy benchmark.” SopriBench (2026) explicitly proposes such a benchmark.
- “The first framework to use multiple modalities to infer identity.” Multiple prior identity-linkage and multimodal privacy methods do so.
- “The first adaptive or multi-dimensional privacy-protection system.” The evidence reviewed does not justify this broad priority claim.

### Narrower contribution that remains plausible

> AMIPO develops an identity-inference-centric evaluation and protection framework that operationalizes several distinct social-platform identity attack families—stylometric, profile/metadata-based, temporal, behavioural, cross-platform and joint multimodal—and evaluates family-specific protection under matched and adaptive attackers, with utility and residual leakage reported by attack family. Unlike general privacy-risk scoring systems, the emphasis is on empirical attacker performance and the effectiveness and limitations of corresponding protectors, rather than only estimating disclosure exposure from feature visibility, sensitivity or graph structure.

This is a **candidate contribution statement**, not a proven first-of-its-kind claim. The strongest differentiators to establish experimentally are (i) explicit attack-family-specific identity inference tests, (ii) matched protector-to-attacker evaluation, and (iii) adaptive residual-leakage evaluation. The common protocol/ILI component must not erase family-level differences.

## 4. Comparison design

For every baseline, record:

- target risk/attack family;
- input modality and unit of analysis;
- original dataset and threat model;
- method parameters and public code availability;
- original privacy metric and utility metric;
- whether the method is directly reproduced, adapted to AMIPO, or contextual only;
- deviations from the source paper;
- ACEP evaluation artifacts and independent attacker results.

### Comparison classes

1. **Direct reproduction:** reproduce the source method and its original evaluation protocol. Report source-protocol results separately from ACEP results.
2. **Matched adaptation:** adapt the published transformation to AMIPO's data, then evaluate on the same AMIPO split, target labels, attacker and utility protocol as AMIPO's protector. State every adaptation.
3. **Contextual comparison:** compare research aims, threat models, and published results descriptively. Never claim a numeric win across different datasets, tasks, or metrics.

### Common comparison arms

- Unprotected baseline.
- Selected published baseline.
- Existing AMIPO protector.
- Where relevant, independent family protectors versus coordinated/joint AMIPO protection.

Use the same data records, identity splits, evaluation units and attacker protocol within a matched comparison. Evaluate both frozen and adaptively trained attackers when the source data and time permit. Keep family-specific metrics separate. Do not aggregate to ILI unless score calibration and compatibility are justified.

## 5. What is complete and what remains

| Work item | Status |
|---|---|
| Targeted literature scan and closest-prior-art identification | Completed for this review; not systematic |
| Novelty claim narrowed to identity-inference-centric, family-specific assessment/protection | Completed as a proposed framing |
| Candidate baseline mapped to each family | Completed as a provisional selection |
| Original-paper/code feasibility checked | Partial; selected candidates still require method/code audit |
| Baseline implementations | Not implemented in this package |
| Matched baseline experiments under ACEP | Not run |
| Empirical superiority over published methods | Not established |

**Gap 2 is not fully closed by literature selection alone.** The literature and baseline-selection subtask is complete enough to freeze. The empirical comparison remains open until at least the selected matched baselines are implemented and evaluated. Do not mark the full published-comparison gap closed before those results exist.

## 6. References

1. Alam, M. J., Hossain, I., Puppala, S., & Talukder, S. (2025). *Comprehensive Privacy Risk Assessment in Social Networks Using User Attributes, Social Graphs, and Text Analysis*. Proceedings of ACM Hypertext 2025, 68–75. https://doi.org/10.1145/3720553.3746686. Preprint: https://arxiv.org/abs/2507.15124
2. Peng, Z. et al. (2026). *What Your Posts Reveal: A Benchmark and Agentic Framework for User-Level Privacy Leakage on Social Media*. arXiv:2606.06784. https://arxiv.org/abs/2606.06784
3. Sun, X. et al. (2026). *MultiPriv: Benchmarking Individual-Level Privacy Reasoning in Vision-Language Models*. ICML 2026, PMLR 306. https://proceedings.mlr.press/v306/sun26t.html
4. Maraj, D., Šoić, R., Žaja, A., & Vuković, M. (2026). *Privacy-Preserving User Profiling Using MLP-Based Data Generalization*. Applied Sciences, 16(2), 848. https://doi.org/10.3390/app16020848
5. Jia, W., Zhou, B., Lu, X., & Xu, X. (2025). *Multidimensional social signature de-anonymizes low-sensitivity data*. Scientific Reports, 15, 31916. https://doi.org/10.1038/s41598-025-16663-5
6. Karwatzki, S., & Trenz, M. (2022). *The multidimensional nature of privacy risks: Conceptualisation, measurement and implications for digital services*. Information Systems Journal, 32(6), 1126–1157. https://doi.org/10.1111/isj.12386
7. Xing, E., Venkatraman, S., Le, T., & Lee, D. (2024). *ALISON: Fast and Effective Stylometric Authorship Obfuscation*. AAAI 2024. https://doi.org/10.1609/aaai.v38i17.29901. Code: https://github.com/EricX003/ALISON
8. Bao, C., & Carpuat, M. (2024). *Keep it Private: Unsupervised Privatization of Online Text*. NAACL 2024. https://aclanthology.org/2024.naacl-long.480/
9. Li, X., Chen, L., & Wu, D. (2023). *Adversary for Social Good: Leveraging Adversarial Attacks to Protect Personal Attribute Privacy*. arXiv:2306.02488. https://arxiv.org/abs/2306.02488
10. Gong, N. Z., & Liu, B. (2018). *Attribute inference attacks in online social networks*. ACM Transactions on Privacy and Security. https://research.ibm.com/publications/attribute-inference-attacks-in-online-social-networks
11. Zhang, X., Luo, Y., Yu, Q., Xu, L., & Lu, Z. (2023). *Privacy-Preserving Method for Trajectory Data Publication Based on Local Preferential Anonymity*. Information, 14(3), 157. https://doi.org/10.3390/info14030157
12. Pensa, R. G., Monreale, A., Pinelli, F., & Pedreschi, D. (2008). *Pattern-Preserving k-Anonymization of Sequences and its Application to Mobility Data Mining*. PiLBA 2008. https://kdd.isti.cnr.it/content/pattern-preserving-k-anonymization-sequences-and-its-application-mobility-data-mining
13. Shen, Y., Wang, F., & Jin, H. (2014). *Defending against User Identity Linkage Attack across Multiple Online Social Networks*. WWW 2014 Companion. https://doi.org/10.1145/2567948.2577208
14. Gao, J., Wu, B., Zheng, K., & Wu, C. (2026). *Adversarial multimodal user-generated contents generation for anti-user identity linkage*. Knowledge-Based Systems, 333, 114978. https://doi.org/10.1016/j.knosys.2025.114978
15. Sun, Z. et al. (2025). *Hybrid Uncertainty Metrics-Based Privacy-Preserving Alternating Multimodal Representation Learning*. Applied Sciences, 15(10), 5229. https://doi.org/10.3390/app15105229
