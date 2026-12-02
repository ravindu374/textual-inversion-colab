# Textual Inversion on a free Colab GPU

This project runs the authors' original code for *An Image is Worth One Word* (Gal et al., 2022) on a free Google Colab T4 GPU, and reproduces the paper's main experiments.

It is a paper implementation for **EN4554 Deep Learning for Computer Vision**.

## The idea in one paragraph

Text-to-image models can draw "a clock", but not *your* clock. Textual Inversion teaches the model a new word for one specific object, using only 3–5 photos. The image model itself is frozen, so none of its weights change. The only thing it learns is the meaning of one new word, written `*` in prompts. That meaning is a list of 1,280 numbers (a 7 KB file) that sits in the model's vocabulary next to the real words. After training, `*` works in any sentence, such as "a photo of * on the beach" or "an oil painting of *".

## Notebooks

| Notebook | What it covers | Open |
|---|---|---|
| `notebooks/01_textual_inversion_steps_1-10.ipynb` | The core method: learn a word for one object (the paper's cat statue), generate images with the paper's test prompts, then combine two learned words in one prompt | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR-USERNAME/textual-inversion-colab/blob/main/notebooks/01_textual_inversion_steps_1-10.ipynb) |
| `notebooks/02_textual_inversion_full_steps_1-12.ipynb` | Everything in notebook 01, plus style transfer, three-word compositions and automatic image curation with CLIP | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR-USERNAME/textual-inversion-colab/blob/main/notebooks/02_textual_inversion_full_steps_1-12.ipynb) |
| `archive/00_first_attempt_out_of_memory.ipynb` | The first version. Its saved output shows the out-of-memory crash that step 4b now fixes | |

The notebooks keep the outputs of my runs (training progress and generated images), so you can see the results on GitHub without running anything.

## What each step does

Step numbers follow notebook 02. Notebook 01 has steps 1–9 plus a two-word version of step 11, which it calls step 10.

| Step | What happens | Paper |
|---|---|---|
| 1–4 | Check the GPU, connect Google Drive, install the 2022 software, and download the paper's pre-trained model once (6.15 GB) | |
| 4b | Make the model fit in the free machine's memory (see below) | |
| 5–7 | Prepare 3–5 photos of one object and train the new word `*` | Sec. 3 |
| 8 | Generate images with the paper's test prompts | Fig. 5 |
| 9 | Download the results as a zip | |
| 10 | Style transfer: learn a word for an artistic style from 5 public-domain Van Gogh paintings | Sec. 4.3, Fig. 6 |
| 11 | Compositions: two or three learned words in one prompt, including the case the paper says fails ("a photo of * next to @") | Sec. 4.4, Fig. 7 |
| 12 | Curation: make 16 candidates per prompt and rank them automatically with CLIP | Sec. 4.7 |

## Making 2022 code run on 2026 Colab

1. **Old software.** The code needs Python 3.8 and PyTorch 1.10.2, but Colab ships a much newer Python. The notebook builds a separate Python 3.8 environment with micromamba and installs the exact versions from the repo's `environment.yaml`. It adds three pins (`protobuf 3.20.3`, `huggingface-hub 0.10.1`, `opencv-python-headless 4.2.0.34`) so pip does not pull newer versions that the old code cannot use. pip itself is held at 24.0, because newer pip refuses to install `pytorch-lightning 1.5.9`.
2. **Training died with no error message.** Linux was killing the process because it ran out of RAM (not GPU memory). `main.py` loads the 6.15 GB checkpoint, and then the model loads the same file a second time. That needs about 15 GB, and the free machine has 12.7 GB. The fix is step 4b. It loads the weights only once, from 8 half-precision pieces (3.1 GB in total), one piece at a time into the already-built model. Peak RAM drops to about 8 GB. The method itself does not change: the model is still frozen and only the word is trained.
3. **Silent failures are now caught.** In the first version, a crashed run could look like a success. Piping the output through `tee` hid the error code, and old images already in Drive were shown as if they were new. The notebooks now check that a learned-word file was actually saved, and they show a generated image only if it was just written. Every training run ends with a red `No test_dataloader()` error. It is harmless because it comes after everything is saved, and the notebook says so.

## Differences from the paper

| | Paper | This project |
|---|---|---|
| Hardware | 2 GPUs | 1 free Colab T4 (16 GB), with a peak of 9.3 GB used during training |
| Training steps | 5,000 | 3,000 (about 1–1.5 hours on a T4) |
| Learning rate | 0.04 | 0.02 by default (one GPU). Set `ACCUMULATE = 2` to get 0.04 |
| Model weights | Full precision | Half precision, loaded in 8 pieces. Small, sensitive values stay at full precision |
| Images per prompt | 16, with the best picked by hand | 4 in step 8. Step 12 makes 16 and ranks them with CLIP |

## How to run

1. Click an **Open in Colab** button above.
2. Choose **Runtime → Change runtime type → T4 GPU**.
3. Run the cells from top to bottom. When Colab asks for Google Drive access, choose **Select all**.

You need about 10 GB free in Google Drive. The model is stored there once and reused in later sessions. Setup takes about 15 minutes the first time and about 10 minutes after that. Training takes 1–1.5 hours per word, and generation takes about 1 minute per prompt.

## Credits

- **Paper:** R. Gal, Y. Alaluf, Y. Atzmon, O. Patashnik, A. H. Bermano, G. Chechik, D. Cohen-Or. *An Image is Worth One Word: Personalizing Text-to-Image Generation using Textual Inversion*, 2022.
- **Code:** [rinongal/textual_inversion](https://github.com/rinongal/textual_inversion). The notebooks download it at run time; it is not copied into this repo. Tested with commit `424192d`.
- **Pre-trained model:** the 1.4-billion-parameter Latent Diffusion text-to-image model by CompVis (Rombach et al., 2022), trained on LAION-400M.
- **Training photos:** the paper's own dataset (clock, cat statue).
- **Style images:** five Van Gogh paintings from Wikimedia Commons (public domain).

```bibtex
@misc{gal2022textual,
  title         = {An Image is Worth One Word: Personalizing Text-to-Image Generation using Textual Inversion},
  author        = {Rinon Gal and Yuval Alaluf and Yuval Atzmon and Or Patashnik and Amit H. Bermano and Gal Chechik and Daniel Cohen-Or},
  year          = {2022},
  eprint        = {2208.01618},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV}
}
```
