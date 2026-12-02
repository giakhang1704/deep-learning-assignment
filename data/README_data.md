# Data

Not included in the repository.

| Dataset | Use | Source | Licence |
|---|---|---|---|
| ISIC 2019 training set | train / val / test | https://challenge.isic-archive.com/data/#2019 | CC BY-NC |
| ISIC 2018 Task 1 masks | U-Net for lesion pseudo-masks | https://challenge.isic-archive.com/data/#2018 | CC BY-NC |
| ISIC 2019 artifact masks (Wegley et al.) | artifact labels for evaluation | https://scholarsmine.mst.edu/research_data/15 | CC BY-NC 4.0 |
| Derm7pt | external test set | https://derm.cs.sfu.ca/ | research use |

The split files in `data/splits/` are part of the repository.

Expected layout of the downloaded files (the commands in the main README read these paths):

```
data/raw/ISIC_2019_Training_Input.zip
data/raw/ISIC_2019_Training_GroundTruth.csv
data/raw/ISIC_2019_Training_Metadata.csv
data/raw/ISIC2018_Task1_Training_GroundTruth.zip
data/raw/artifacts/*.zip              # the three zips of Wegley et al.: vignetting, hair/ruler, ink
data/raw/release_v0/                  # Derm7pt release, unpacked (meta/ and images/)
```

`tools/download.py --url <URL> --out <file>` is a resumable downloader for the large zips.

Preprocessed copy: the Kaggle datasets https://www.kaggle.com/datasets/vhuygiakhang/skin-lt-data (resized
images, splits, artifact labels, ISIC 2018 masks, Derm7pt) and
https://www.kaggle.com/datasets/vhuygiakhang/masks-isic2019 (lesion pseudo-masks) hold the output of the data
steps and are the inputs of `kaggle/run_experiments.ipynb`. The licences of the original datasets above apply.
