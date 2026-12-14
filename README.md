# I²HGNN

Reference implementation of **Iterative Interpretable HyperGraph Neural
Network for semi-supervised classification**. [Paper](https://doi.org/10.1016/j.neunet.2024.106929)

## Setup

Use Python 3.11. From the repository root, install the dependencies and
download the [AllSet benchmark data](https://github.com/jianhao2016/AllSet/tree/6281a2f1a91f6f26040777bb0b2578fc035dc57a/data/raw_data).

```bash
python -m pip install -r requirements.txt
mkdir -p data/raw_data
curl -fL https://raw.githubusercontent.com/jianhao2016/AllSet/6281a2f1a91f6f26040777bb0b2578fc035dc57a/data/raw_data/AllSet_all_raw_data.zip -o data/raw_data/AllSet_all_raw_data.zip
unzip -n data/raw_data/AllSet_all_raw_data.zip -d data/raw_data
```

House and Walmart use bundled 100-dimensional features constructed from the
benchmark labels with Gaussian noise, following the AllSet synthetic protocol.

## Reproduce Table 3

Each command trains on 20 random 50/25/25 train, validation, and test splits
with fresh model initialization. The best epoch is selected on validation
accuracy. The script reports mean test accuracy and standard deviation.
Use `--device cpu` or `--device cuda:0` to select a device explicitly.
The release uses the self-loop settings from Table 4 and hyperparameters
selected during reproduction.

```bash
python src/train.py --dataset cora
python src/train.py --dataset citeseer
python src/train.py --dataset pubmed
python src/train.py --dataset cora-ca
python src/train.py --dataset dblp-ca
python src/train.py --dataset zoo
python src/train.py --dataset 20news
python src/train.py --dataset mushroom
python src/train.py --dataset ntu2012
python src/train.py --dataset modelnet40
python src/train.py --dataset yelp
python src/train.py --dataset house-1
python src/train.py --dataset walmart-1
python src/train.py --dataset house-0.6
python src/train.py --dataset walmart-0.6
```

## Citation

If you use I²HGNN in your research, please cite the paper.

```bibtex
@article{zhang2025i2hgnn,
  title   = {{I$^{2}$HGNN}: Iterative Interpretable HyperGraph Neural Network for semi-supervised classification},
  author  = {Zhang, Hongwei and Wang, Saizhuo and Hu, Zixin and Qi, Yuan and Huang, Zengfeng and Guo, Jian},
  journal = {Neural Networks},
  volume  = {183},
  pages   = {106929},
  year    = {2025},
  doi     = {10.1016/j.neunet.2024.106929}
}
```

We thank the AllSet authors for the benchmark data and preprocessing code.
[AllSet repository](https://github.com/jianhao2016/AllSet)

```bibtex
@inproceedings{chien2022allset,
  title     = {You are {AllSet}: A Multiset Function Framework for Hypergraph Neural Networks},
  author    = {Chien, Eli and Pan, Chao and Peng, Jianhao and Milenkovic, Olgica},
  booktitle = {International Conference on Learning Representations},
  year      = {2022},
  url       = {https://openreview.net/forum?id=hpBTIv2uy_E}
}
```
