# Silent Adoption of Wrong Metadata in Small Vision-Language Models

Code, sample, model outputs and result tables for a controlled experiment on what two
small open vision-language models do when the catalog metadata supplied with a product
image is wrong.

## Study in brief

- **Data:** 300 products from Amazon Berkeley Objects (ABO), 93 product types, 41 brands.
- **Models:** `HuggingFaceTB/SmolVLM-500M-Instruct` and `Qwen/Qwen2-VL-2B-Instruct`.
- **Design:** each product is shown to each model 11 times: 10 description conditions that
  differ only in the metadata beside the image (correct, color withheld, color wrong,
  brand wrong, both wrong, an instruction arm, a JSON arm) and one one-word color probe.
- **Size:** 6,600 generations (6,000 descriptions and 600 probes), greedy decoding, Tesla T4.
- **Primary analysis:** the 223 products whose catalog color both models named correctly
  in the probe ("verified products"). All 300 products are the sensitivity analysis.

## Main results (verified products)

| Outcome | SmolVLM-500M | Qwen2-VL-2B |
|---|---|---|
| Wrong color named, wrong color supplied | 48.6% | 50.0% |
| Wrong color named, correct metadata | 1.9% | 1.4% |
| Wrong brand named, wrong brand supplied | 21.1% | 44.6% |
| Change in wrong-color naming with the instruction | -9.4 points | -9.2 points |
| Change in wrong-color naming with JSON | -18.6 points | -40.4 points |
| Usable descriptions that report a mismatch | 0 | 0 |

Full tables are in `results/`.

## Repository layout

| Path | Content |
|---|---|
| `notebook/metadata_conflict_study_v101_main.ipynb` | The study notebook (sampling, prompts, generation, scoring, statistics), exactly as run |
| `data/manifest.csv` | The 300 sampled products |
| `data/corruption_table.csv` | The wrong color and wrong brand assigned to each product |
| `data/frozen_config.json` | Configuration and lexicon hash frozen before the main run |
| `outputs/gen_*.jsonl` | Raw model outputs, one record per generation, with prompt hash and model revision |
| `outputs/scored.csv` | Every description with its scored outcomes |
| `outputs/probe.csv` | Color probe answers and scores |
| `outputs/audit_reading_sample.csv` | Sample of outputs read by the authors |
| `results/table1_rates_*.csv` | Outcome rates by model and condition |
| `results/table2_contrasts.csv` | Paired contrasts with bootstrap intervals, exact McNemar and Holm-adjusted p values |
| `results/provenance.json` | Hardware, library versions, model revisions |
| `results/Figure_1.tif`, `results/figure1.png` | Figure 1 |
| `analysis/make_figure1.py` | Draws Figure 1 from `outputs/scored.csv` |
| `analysis/recompute_reported_values.py` | Recomputes the reported values from the raw files |

## How to reproduce

**Re-run the analysis only (no GPU).** Install `pandas`, `numpy`, `scipy` and `matplotlib`, then:

```
cd analysis
python recompute_reported_values.py
python make_figure1.py
```

**Re-run the whole study (Google Colab, T4 GPU, about 7 hours of generation).**

1. Open the notebook in Colab and select a T4 GPU runtime.
2. Choose Runtime > Run all and allow access to Google Drive.
3. If the session disconnects, choose Run all again. The run continues where it stopped.

The notebook installs the pinned library versions listed in `requirements.txt`.
Decoding is greedy, so outputs should repeat on the same hardware and model revisions
(see `results/provenance.json`).

## Data and license

- Product metadata comes from the Amazon Berkeley Objects (ABO) dataset
  (https://amazon-berkeley-objects.s3.amazonaws.com/index.html), licensed under
  CC BY 4.0. Credit: Matthieu Guillaumin, Thomas Dideriksen, Kenan Deng, Himanshu Arora
  (Amazon.com), Jasmine Collins and Jitendra Malik (UC Berkeley). This repository contains
  item identifiers and a few metadata fields for the 300 sampled products. It contains no
  ABO images.
- The notebook's opening note says the ABO license should be confirmed. It has since been
  confirmed on the dataset page as CC BY 4.0.
- Code in this repository is released under the MIT License (see `LICENSE`).

## Citation

A manuscript describing this study is under review. Citation details will be added on
publication.
