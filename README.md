# VLE-Quant: Accurate Quantization of Vision–Language Encoders via Diversity-Aware Calibration and Representation Preservation

This project is a PyTorch implementation of **"VLE-Quant: Accurate Quantization of Vision–Language Encoders via Diversity-Aware Calibration and Representation Preservation"** (KDD 2027).
The paper conducts a systematic study of VLE quantization, covering problem definition, evaluation protocol, calibration set selection, and a plug-and-play algorithm for accurate quantization (VLE-Quant). 

![VLE-Quant](./images/method.png)


## Prerequisites

Our implementation is based on PyTorch, accelerate, and transformers libraries.

- Python 3.10.19
- PyTorch 2.9.1
- accelerate 1.12.0
- transformers 4.37.2

We include `requirements.txt`, which contains all the packages used for the experiment. 
We checked the dependency using a workstation with Intel Xeon Gold 6338 and NVIDIA A100 80GB, where its CUDA version was 12.8.
Install the required packages with the following code:

```shell
pip install torch==2.9.1+cu128
pip install -r requirements.txt
```

Then, prepare the datasets following [`eval.md`](./eval.md).

## Usage
For usage, execute the python file `src/main.py`.

```shell
cd src
python main.py
```

We include `src/scripts/run_vlequant.sh`, a running example for 4-bit quantization of CLIP-B/16 model. 

```shell
cd src/scripts
bash run.sh
```

To run with different settings, modify the arguments passed into `src/main.py`.

### Code Description

This repository is written based on the codes from **LLaVA** (NeurIPS '23) \[[Github](https://github.com/haotian-liu/LLaVA)\], **RepQ-ViT** (ICCV '23) \[[Github](https://github.com/zkkli/RepQ-ViT)\], **ERQ** (ICML '24) \[[Github](https://github.com/zysxmu/ERQ)\], and **AdaLog** (ECCV '24) \[[Github](https://github.com/GoatWu/AdaLog)\].

## Citation
You can download [this bib file](./images/KimYKLK27.bib) or copy the following information:

```bibtex
@inproceedings{KimYKLK27,
    title={{VLE-Quant}: Accurate Quantization of Vision–Language Encoders via Diversity-Aware Calibration and Representation Preservation},
    author={Kim, Minjun and Yun, Jeongin and Kim, Jongjin and Lee, Jaeri and Kang, U},
    booktitle={The 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining},
    year={2027}
}
```