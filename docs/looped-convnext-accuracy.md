# Accuracy of simplified looped ConvNeXt and ViT models

[ConvNets Beat Transformers in Parameter-Matched Looped Vision
Models](https://arxiv.org/abs/2612.37755) runs the same blocks several times
instead of adding more of them. Unrolled, such a model is a large ONNX graph with
few weights. This report checks that onnxsim keeps these models correct, and
whether their simplified versions, run on a CPU, show the paper's results.

* Simplification does not change the outputs of any model in the two accuracy
  tables: on 20 images each they are bit-identical to those of the exported model.
* onnxsim counts the same computation as the paper, for every model below.
* Accuracy is 10.7 to 12.9 points below the paper's, because **the test images are
  not the same**, see [below](#why-the-numbers-are-lower-than-the-papers).
* The looped ConvNeXts beat the looped ViTs, as in the paper.

## Setup

| | |
|---|---|
| Weights | the authors', from [Looped-ConvNeXt](https://huggingface.co/Looped-ConvNeXt) on Hugging Face |
| Model code | rebuilt from the weights, their configuration and the paper; the authors' code was not used |
| Export | `torch.onnx.export(..., dynamo=False, opset_version=17)`, every pass unrolled |
| Simplification | `onnxsim.simplify(model)`, December 2026 |
| Inference | ONNX Runtime on a CPU, float32, one image at a time |
| Images | 5,000 of the 10,000 of ImageNetV2 matched-frequency, 5 of each class, the same for all models |
| Differences | computed from unrounded accuracies |
| Preprocessing | centre crop of 224 x 224, bicubic, after resizing the short side to 224 (ViT recognition models) or 256 (all others) |

## Recognition

`r` is the number of passes. "Paper" is top-1 accuracy on the ImageNet-1K
validation set. The 95% interval of each measured top-1 value is about ±1.3.
Nodes do not include `Constant`.

| Model | r | Params (M) | GMAC | Nodes | Top-1 (%) | Top-5 (%) | Paper (%) | Difference |
|---|---|---|---|---|---|---|---|---|
| Looped ConvNeXt LC-U1 | 1 | 11.87 | 2.58 | 262 | 68.2 | 87.7 | 79.62 | -11.4 |
| Looped ConvNeXt LC-U2 | 2 | 11.87 | 4.97 | 502 | 69.3 | 88.9 | 81.01 | -11.7 |
| Looped ConvNeXt LC-U4 | 4 | 11.87 | 9.75 | 982 | **70.8** | 89.5 | 81.53 | -10.7 |
| Looped ConvNeXt LC-A | 3, 3, 6 | 3.56 | 4.40 | 450 | 65.0 | 85.9 | 76.37 | -11.4 |
| Looped ConvNeXt LC-F | 1, 1, 4 | 5.54 | 4.40 | 450 | 68.0 | 88.2 | 79.14 | -11.2 |
| Looped ConvNeXt LC-P | 1, 1, 9, 3 | 9.46 | 4.46 | 454 | 68.5 | 88.2 | 79.89 | -11.4 |
| Looped ConvNeXt LC-11.9 | 1, 1, 3, 3 | 11.87 | 4.46 | 454 | 69.5 | 88.6 | 80.95 | -11.5 |
| ViT-5, all blocks looped | 1 | 11.40 | 2.38 | 482 | 62.5 | 84.5 | 75.35 | -12.9 |
| ViT-5, all blocks looped | 2 | 11.40 | 4.70 | 950 | 66.2 | 86.5 | 77.79 | -11.6 |
| ViT-5, all blocks looped | 3 | 11.40 | 7.02 | 1418 | 66.8 | 87.4 | 78.86 | -12.1 |
| ViT-5, all blocks looped | 4 | 11.40 | 9.34 | 1886 | 66.8 | 87.0 | 78.44 | -11.6 |
| ViT-5, all blocks looped | 6 | 11.40 | 13.98 | 2822 | 60.8 | 82.8 | 73.19 | -12.4 |
| ViT-5, middle blocks looped | 4 | 11.40 | 7.02 | 1418 | 68.2 | 87.3 | 79.25 | -11.1 |
| ViT-5, middle blocks looped | 6 | 11.40 | 10.11 | 2042 | 67.6 | 87.7 | 79.50 | -11.9 |
| bViT-style, all blocks looped | 2 | 11.40 | 4.60 | 530 | 64.8 | 86.1 | 77.44 | -12.6 |

## DINO

Self-supervised backbones with the authors' linear classifiers. Parameters are
those of the backbone, from the paper.

| Model | r | Params (M) | GMAC | Nodes | Top-1 (%) | Top-5 (%) | Paper (%) | Difference |
|---|---|---|---|---|---|---|---|---|
| Looped ConvNeXt | 6 | 3.39 | 3.10 | 1606 | **59.2** | 81.0 | 70.59 | -11.4 |
| Looped ViT-5 | 6 | 3.74 | 5.04 | 3758 | 54.6 | 76.2 | 66.81 | -12.2 |

## Which differences are real

All models saw the same images, so two models can be compared more precisely than
the intervals above suggest. These are paired differences in top-1 accuracy with
95% intervals.

| Comparison | Measured | Paper |
|---|---|---|
| LC-U4 - ViT-5 middle, r=4 (best ViT here) | +2.6 ± 1.0 | +2.28 |
| LC-11.9 - ViT-5 all, r=2 (about the same GMAC) | +3.3 ± 1.1 | +3.16 |
| DINO: ConvNeXt - ViT-5 | +4.6 ± 1.1 | +3.78 |
| ViT-5 all: r=3 - r=1 | +4.3 ± 1.0 | +3.51 |
| ViT-5 all: r=3 - r=6 | +6.1 ± 1.0 | +5.67 |
| ViT-5, r=6: middle - all | +6.8 ± 1.1 | +6.31 |
| ViT-5 all: r=3 - r=2 | +0.6 ± 0.9, not settled | +1.07 |
| ViT-5 all: r=3 - r=4 | +0.1 ± 0.9, not settled | +0.42 |
| ViT-5 middle: r=6 - r=4 | -0.6 ± 0.9, not settled | +0.25 |

## Why the numbers are lower than the paper's

The paper reports the ImageNet-1K validation set, which cannot be downloaded
freely. ImageNetV2 can. It was collected later in the same way, and [its
authors](https://arxiv.org/abs/1902.10811) found that ImageNet models lose about
11-14 points on it. The models here lose 10.7 to 12.9, whatever their type and
number of passes.

Neither simplification nor export is the cause. The outputs before and after
simplification are bit-identical, and the ViT and DINO models were also compared
with PyTorch on one random input each: the largest difference was 1.3e-5.

A small loss from the rebuilt model code or from preprocessing cannot be ruled
out. That would take a run on the original validation set.

## Image generation

The two hourglass generators were exported and simplified too. Image quality was
not measured: the paper's FID needs 50,000 images, too many for a CPU.

| Model | GMAC, here and in the paper | Nodes before | Nodes after |
|---|---|---|---|
| Hourglass ConvNeXt (HC-H, 3 x 4) | 18.28 | 1610 | 860 |
| Hourglass transformer (HT-H, 3 x 4) | 19.53 | 3479 | 1369 |

These node counts include `Constant`. Both models make recognizable images of the
requested classes. For one image, after 25 sampling steps with guidance, the
latents of the simplified model and of PyTorch differ by at most 4e-5. How the
ConvNeXt updates its memory between passes was inferred by comparing variants, so
it may differ from the authors' code.
