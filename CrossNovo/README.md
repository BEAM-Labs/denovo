# Overview

<img width="1206" alt="Clipboard_Screenshot_1747721844" src="https://github.com/user-attachments/assets/9bee3bf6-4f8f-4300-93fd-1244edab2fa1" />

## Environment Setup:

Create a new conda environment and install dependencies:

```
conda create --name CrossNovo python=3.10
conda activate CrossNovo
pip install -r ./requirements.txt
```

installing gcc and g++:

```bash
conda install -c conda-forge gcc
conda install -c conda-forge cxx-compiler
```

then install ctcdecode, which is the package for ctc-beamsearch decoding


```bash
git clone --recursive https://github.com/parlance/ctcdecode.git
cd ctcdecode
pip install .
cd ..  #this is needed as ctcdecode can not be imported under the current directory
rm -r ctcdecode
```
### Copy modified files

Locate the path of the Casanovo package by running:

```
pip show casanovo

# Name: casanovo
# Version: 3.2.0
# Summary: De Novo Mass Spectrometry Peptide Sequencing with a Transformer Model
# Home-page: https://github.com/Noble-Lab/casanovo
# Author: Melih Yilmaz
# Author-email: melih@cs.washington.edu
# License: Apache 2.0
# Location: ./anaconda3/envs/CrossNovo/lib/python3.10/site-packages
```

This will display information about the package, including its installation location. The path should be `${Location}/casanovo`, in this case, it is `./anaconda3/envs/CrossNovo/lib/python3.10/site-packages`.

Copy the modified files to replace the original `model.py` and `model_runner.py`:

```
cp -f ./casanovo/casanovo.py ${Location}/casanovo/casanovo.py
cp -f ./Model/* ${Location}/casanovo/denovo/
```

Then locate the depth charge by:
```
pip show depthcharge
```

Copy the modified files to replace original `transformers` :

```
cp -f ./component/transformers.py ${Location}/depthcharge/components/transformers.py
```

lastly, install CuPy to use our CUDA-accelerated precise mass-control decoding:
| cuda version | command |
|-------|-------|
|v10.2 (x86_64 / aarch64)| pip install cupy-cuda102 |
|v11.0 (x86_64)| pip install cupy-cuda110 |
|v11.1 (x86_64)| pip install cupy-cuda111 |
|v11.2 ~ 11.8 (x86_64 / aarch64)| pip install cupy-cuda11x |
|v12.x (x86_64 / aarch64)| pip install cupy-cuda12x |

## Getting Started:

To evaluate de novo sequencing performance based on known mass spectrum annotations, run:
```
casanovo evaluate annotated_spectra.mgf
```

To train a model from scratch, run:
```
casanovo train --validation_peak_path validation_spectra.mgf training_spectra.mgf
```
Training and validation MS/MS data need to be provided as annotated MGF files, where the peptide sequence is denoted in the SEQ field.
If a training is continued for a previously trained model, specify the starting model weights using --model.
