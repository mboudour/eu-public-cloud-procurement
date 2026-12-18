# European Public Cloud Procurement, 2016–2025

Replication material for Boudourides and Siapera, *European Public Cloud Procurement, 2016–2025: Competition, Contract Modification and Cross-Border Dependence on Hyperscalers* (submitted to *Government Information Quarterly*). Release v1.3 corresponds to the revised manuscript; v1.0–v1.2 correspond to earlier versions.

## Unit of analysis

The contract award notice. The TED Search API returns the lot results, offer counts and winners of eForms notices as unlinked lists, so the legacy (2016–2023) and eForms (Nov 2022–2025) sources are harmonised at notice level in the same way: notice procedure, buyer, main CPV and framework flag; largest reported number of offers across lots; total notice value (never summed or split); distinct winners; notice title plus lot titles. Notices without a named winner are excluded (`out/sample_flow.csv`).

## Contents

- `scripts/`: retrieval, harmonisation, classification, linkage and all models (Python 3; pandas, statsmodels, networkx, pygraphviz, matplotlib, Pillow).
- `data/`: derived analysis datasets (Parquet, text fields removed for size; `harmonize_notice.py` and `classify_notice.py` regenerate the full versions).
- `out/`: every table, model output, diagnostic and figure reported in the article and its supplementary material.

## Pipeline

| Step | Script | Output |
|---|---|---|
| 1 | `filter_tedcsv.py` | IT rows of the TED contract award CSV files, 2016–2023 (EU open data portal) |
| 2 | `ted_legacy_titles.py` | notice titles of legacy IT result notices (TED Search API v3) |
| 3 | `ted_eforms_download.py award …`, `ted_eforms_lottext.py` | eForms result notices (Nov 2022–Dec 2025) and their lot titles and descriptions |
| 4 | `ted_eforms_download.py modif …`, `ted_modif_refs.py` | contract modification notices 2016–2025 and their references |
| 5 | `harmonize_notice.py` | `data/notices.parquet`, `data/notice_winners.parquet`, buyer entities, `out/sample_flow.csv` |
| 6 | `classify_notice.py` | channels, cloud subset, validation (`out/classification_report.json`, `out/classification_dictionaries.json`) |
| 7 | `link_modifs.py` | `data/modif_links.parquet` |
| 8 | `competition_notice.py main / robust / cloud / cloud_generic / visibility` | Table 1, robustness, Table 5 and its generic-term variant, visibility check |
| 9 | `modifications_notice.py` | Table 2, Cox models, linkage diagnostics |
| 10 | `persistence_notice.py` | recurrence models, vendor-level recurrence and benchmark |
| 11 | `geography_notice.py`, `geography_extra.py`, `figure_quotient.py` | Table 3, Table 6, bootstrap (2,000 resamples of buyer entities), supplier-level ownership scenarios, Figure 1 (all EU buyer countries as nodes, fixed positions) |
| 12 | `policy.py` | Table 4, Figure S1 |

`common.py` holds the country groups and the parent-company dictionary shared by steps 10–11.

## Mapping to the article

| Article item | File |
|---|---|
| Sample flow (Section 3.1) | `out/sample_flow.csv`, `out/buyer_entities.json` |
| Classification and validation (Section 3.2) | `out/classification_report.json`, `out/classification_dictionaries.json` |
| Modification linkage (Section 3.3) | `out/modif_linkage_flow.csv`, `out/modif_linkage_by_country.csv` |
| Table 1 | `out/table1_descriptives.csv`, `out/table1_models.csv` |
| Table 2 | `out/table2_descriptives.csv`, `out/table2_models.csv`, `out/table2_cox.csv` |
| Section 5.3 | `out/table3_persistence_desc.csv`, `out/table3_persistence_models.csv`, `out/persistence_degree_support.csv`, `out/vendor_level_recurrence.csv` |
| Table 3, Section 5.4 | `out/geography_summary.csv`, `out/geography_by_year.csv`, `out/geography_sensitivity.json`, `out/table_parent_countries.csv`, `out/geography_product_in_title.json`, `out/geography_trend_by_channel.csv` |
| Figure 1a / 1b | `out/fig1a_vendor_linked.pdf`, `out/fig1b_other_it.pdf` |
| Table 4, Figure S1 | `out/table4_policy.csv`, `out/policy_design.json`, `out/figS_policy_paths.pdf` |
| Table 5 | `out/table5_cloud_descriptives.csv`, `out/table5_cloud_models.csv` (generic-term subset: `*_generic.csv`) |
| Table 6 | `out/table6_greece_flows.csv` |
| Section 5.6 | `out/robustness_competition.csv`, `out/visibility_check.csv`, `out/visibility_check.json` |

## Classification rules

Channels are assigned from winner names and notice text (notice title and lot titles) only; eForms procedure and lot descriptions are used solely for validation. A winner counts as vendor direct only if its name matches exactly one vendor. The regular expressions are in `scripts/classify_notice.py` and `out/classification_dictionaries.json`; the parent-company dictionary is in `scripts/common.py`.

## Licence

Code: MIT. Derived data: CC BY 4.0. TED data are reused under the European Commission's reuse policy.
