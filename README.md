# Can Glaucoma Diagnosis Be Simplified?

This repository contains code and documentation for a DOTE 6635 final project studying redundancy, substitutability, and selective testing across ophthalmic examinations for glaucoma diagnosis.

## Summary

The project evaluates whether parts of a multimodal glaucoma diagnostic workflow can be simplified using machine learning. The main dataset is GLEAM, with SLO fundus images, OCT thickness/circumpapillary imaging, visual field maps, and four-stage glaucoma labels. Supplementary analyses use Harvard-GDP RNFLT maps and AIROGS fundus pretraining.

## Key findings

- VF is the least substitutable modality in GLEAM.
- Structural modalities provide complementary information but do not justify global VF elimination.
- A conservative selective workflow can reduce illustrative testing burden while nearly preserving macro-F1.
- Harvard-GDP RNFLT results support structure-function predictability.
- AIROGS fundus pretraining significantly improves the Full ResNet50 GLEAM transfer model.

## Repository structure

```text
scripts/        Reproducibility commands and training pipeline placeholders
results/        Small result tables and summaries only
figures/        Figures used in the paper/slides
README.md       Project overview
DATA.md         Data access and license notes
REPRODUCE.md    Step-by-step reproduction guide
requirements.txt
.gitignore
```

## Data policy

Raw datasets and model weights are not committed to this repository. Download data from the official sources and store them locally under a `data/` directory ignored by git.

## Main submission files

- Project paper: `Cheng_Peng_Mingxia_Li_Final_Project_Paper.pdf`
- Slides: `Final_Project_Slides.pptx`
- Video: submitted separately
- Code & data documentation: this repository
