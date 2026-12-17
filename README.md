# European Public Cloud Procurement, 2016–2025

Replication material for Boudourides and Siapera, *European Public Cloud Procurement, 2016–2025: Competition, Contract Modification and Cross-Border Dependence on Hyperscalers* (submitted to *Government Information Quarterly*).

## Contents

- `scripts/`: retrieval, harmonisation, classification, linkage and all models (Python 3; pandas, statsmodels, networkx, pygraphviz, matplotlib).
- `data/`: derived analysis datasets (Parquet). Raw TED files are not redistributed; the retrieval scripts reproduce them.
- `out/`: every table, model output, diagnostic and figure reported in the article and its supplementary material.

## Pipeline

| Step | Script | Output |
|---|---|---|
| 1 | `filter_tedcsv.py` | IT awards from the TED contract award CSV files, 2016–2023 (EU open data portal) |
| 2 | `ted_eforms_download.py award …` | eForms award notices (Nov 2022 onwards) and all 2024–2025 award notices, TED Search API v3 |
| 3 | `ted_eforms_download.py modif …`, `ted_modif_refs.py` | contract modification notices 2016–2025 and their references |
| 4 | `harmonize2.py` | `data/contracts.parquet` (288,177 IT awards) |
| 5 | `classify.py` | channels, cloud subset, `out/classification_report.json`, `out/classification_dictionaries.json` |
| 6 | `link_modifs.py` | `data/modif_links.parquet`, `out/modif_linkage_flow.csv`, `out/modif_linkage_by_country.csv` |
| 7 | `competition.py`, `robustness.py {eu,legacy,wide,cloud,cloud_channels}` | Table 1, Table 5, robustness estimates |
| 8 | `modifications.py` | Table 2, Cox models |
| 9 | `persistence2.py` | recurrence models |
| 10 | `geography.py`, `geography_sens.py`, `figure_quotient.py` | Table 3, bootstrap (2,000 resamples), ownership-coverage sensitivity, Figure 1 |
| 11 | `policy.py` | Table 4, Figure S1 (`out/figS_policy_paths.pdf`) |

## Mapping to the article

| Article item | File |
|---|---|
| Table 1 | `out/table1_descriptives.csv`, `out/table1_models.csv` |
| Table 2 | `out/table2_descriptives.csv`, `out/table2_models.csv`, `out/table2_cox.csv` |
| Table 3 | `out/geography_summary.csv`, `out/geography_sensitivity.json` |
| Table 4 | `out/table4_policy.csv`, `out/policy_design.json` |
| Table 5 | `out/table5_cloud_channels.csv` |
| Figure 1a / 1b | `out/fig1a_vendor_linked.pdf`, `out/fig1b_other_it.pdf` |
| Figure S1 | `out/figS_policy_paths.pdf` |
| Recurrence (Section 5.3) | `out/table3_persistence_desc.csv`, `out/table3_persistence_models.csv`, `out/vendor_level_recurrence.csv` |
| Coverage and linkage diagnostics | `out/coverage_year_format.csv`, `out/coverage_country_format.csv`, `out/missing_offers_year_format.csv`, `out/modif_linkage_flow.csv` |

## Classification rules

Channels are assigned from supplier names and notice titles only; eForms lot descriptions are used solely for validation. The regular expressions are in `scripts/classify.py` and `out/classification_dictionaries.json`; the parent-company dictionary is in `scripts/geography.py`.

## Licence

Code: MIT. Derived data: CC BY 4.0. TED data are reused under the European Commission's reuse policy.
