# prompt-guided-periapical

An updated run of **"Prompt-guided synthetic data generation to mitigate domain shift in periapical lesion detection"** (PeerJ Computer Science 12:e3577, 2026).

The paper asks whether synthetic lesions help a detector find periapical lesions when the lesion sizes in training and testing differ.

GPT-4o, which the paper used to make its synthetic images, has been discontinued. This repo repeats the study with `gpt-image-2.6-sunburst`, which edits lesions into lesion-free DENTEX panoramas, and replaces YOLOv10 with YOLO26l. This time the images, labels, splits, model calls and all trained weights are saved on Hugging Face ([UlkuTuncerKucuktas/prompt-guided-periapical](https://huggingface.co/datasets/UlkuTuncerKucuktas/prompt-guided-periapical)), so every number can be checked and rerun.

## Results

mAP50 on the paper's validation sets over five folds: mean ± standard deviation (min-max).

| Training data | small | medium | large |
|---|---|---|---|
| Real images only | .234 ± .052 (.179-.310) | .473 ± .061 (.370-.525) | .412 ± .091 (.264-.494) |
| + 37 expert-guided images (paper) | .302 ± .050 (.241-.361) | .611 ± .063 (.561-.715) | .583 ± .061 (.516-.660) |
| + 50 GPT edits | .211 ± .043 (.159-.279) | .628 ± .036 (.578-.671) | .595 ± .053 (.534-.648) |
| + 50 GPT edits, only the lesion pasted back | .312 ± .040 (.259-.370) | .643 ± .051 (.564-.691) | .580 ± .034 (.521-.603) |
| + the same 50 images without lesions | .259 ± .060 (.173-.329) | .529 ± .035 (.473-.555) | .408 ± .084 (.270-.499) |
| + plain dark ellipses at the same places | .235 ± .036 (.202-.293) | .489 ± .037 (.452-.538) | .512 ± .006 (.505-.517) |

Patient details burned into the expert-guided images were blacked out before training.

## Run

```bash
apptainer build periapical.sif periapical.def
for s in small medium large; do sbatch slurm/train.sh $s; done   # 11 training sets x 5 folds each, data pulled from Hugging Face
python table.py
```

The other scripts made the synthetic sets and are kept for reference.

## Citation

```bibtex
@article{ozudogru2026prompt,
  title   = {Prompt-guided synthetic data generation to mitigate domain shift in periapical lesion detection},
  author  = {{\"O}z{\"u}do{\u{g}}ru, Semanur and Co{\c{s}}kun, Fikret {\"O}zg{\"u}r and Uysal, Fatih and K{\"u}{\c{c}}{\"u}kta{\c{s}}, {\"U}lk{\"u} Tuncer and Hardala{\c{c}}, F{\i}rat and Kaya, Do{\u{g}}an Ilgaz},
  journal = {PeerJ Computer Science},
  volume  = {12},
  pages   = {e3577},
  year    = {2026},
  doi     = {10.7717/peerj-cs.3577}
}
```
