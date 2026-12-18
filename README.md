# Benchmarking Multimodal Large Language Models for Zero-Shot Human–Object Interaction
 
Code and question–answer annotations for evaluating multimodal large language models (MLLMs) on human–object interaction (HOI) **recognition** (HICO) and **detection** (HICO-DET, V-COCO), with no HOI training.
 
**[Project page](https://oriol-rabasseda.github.io/mllms-zs-hoi/)** | **[Paper](https://doi.org/10.1016/j.imavis.2026.106235)** (Image and Vision Computing, 2026) | **[arXiv](https://arxiv.org/abs/2610.18161)**
 
<p align="center">
  <img src="docs/figures/Figure_3.png" width="88%" alt="Pipeline: an object detector filters which object classes to ask about, the MLLM answers a yes/no question per interaction, and the score is read from the yes/no token logits.">
</p>
 
Every candidate interaction becomes a yes/no question for the MLLM. The score is read from the logits of the first generated token (“yes”/“Yes” against “no”/“No”), which gives one score per HOI class, so the standard metrics (mAP, AP<sub>role</sub>) apply unchanged. The method and results are described on the [project page](https://oriol-rabasseda.github.io/mllms-zs-hoi/).
 
- [Installation](#installation)
- [Data](#data)
- [How the code is organized](#how-the-code-is-organized)
- [HICO: recognition](#hico-recognition)
- [HICO-DET: detection](#hico-det-detection)
- [V-COCO: detection](#v-coco-detection)
- [Supported models](#supported-models)
- [Object specification modes](#object-specification-modes)
- [Configurations behind the paper's main numbers](#configurations-behind-the-papers-main-numbers)
- [Citation](#citation)

## 🔧 Installation
 
You need an NVIDIA GPU with CUDA 12.4 drivers: every script moves the MLLM and the detector to `cuda`.
 
```bash
git clone https://github.com/oriol-rabasseda/mllms-zs-hoi.git
cd mllms-zs-hoi
 
conda create -n mllms-zs-hoi python=3.11 -y
conda activate mllms-zs-hoi
pip install -r requirements.txt
pip install flash-attn --no-build-isolation
```
 
- `requirements.txt` points pip to the PyTorch CUDA 12.4 wheels.
- `flash-attn` is installed separately because it builds against the installed PyTorch. Disable FlashAttention-2 from the model loading if you want to skip this.
- The YOLO11x detector weights (`yolo11x.pt`) download automatically the first time a script runs.

## 📥 Data
 
Download the datasets once and keep them in a folder of your choice, written `<your-data>` below:
 
| Dataset | Where to get it | What to keep |
| --- | --- | --- |
| HICO (version 20150920) | [HICO website](https://umich-ywchao-hico.github.io/) | `hico_20150920/anno.mat`, `hico_20150920/images/test2015/` |
| HICO-DET (version 20160224) | [HICO website](https://umich-ywchao-hico.github.io/) | `hico_20160224_det/images/test2015/` |
| V-COCO (built on COCO 2014) | [COCO downloads](https://cocodataset.org/#download): *2014 Val images* and *2014 Train/Val annotations* | `coco/val2014/`, `coco/annotations/instances_train2014.json`, `coco/annotations/instances_val2014.json` |
 
Only the test splits are used: the evaluation is pure zero-shot, so nothing is trained or fine-tuned.

## 📂 How the code is organized
 
Each dataset goes through the same three steps:
 
| Dataset | 1. Build the questions | 2. Run the MLLM | 3. Score |
| --- | --- | --- | --- |
| HICO | `datasets/hico/build_hico.sh` | `src/evaluations/hico/evaluate_hico_*.py` | `src/evaluations/hico/map.py` |
| HICO-DET | `datasets/hico_det/possible_questions*.py` | `src/evaluations/hico_det/evaluate_hico_det.py` | `src/evaluations/hico_det/map_bbox.py` |
| V-COCO | `datasets/v-coco/possible_questions*.py` | `src/evaluations/v-coco/evaluate_vcoco.py` | `datasets/v-coco/map.py` |
 
Run every script from its own folder: the paths inside the scripts are relative. Question files go to `annotations/` inside each dataset folder, and predictions go to `results/` inside each evaluation folder.
 
```
mllms-zs-hoi/
├── datasets/
│   ├── hico/          # builds the HICO question–answer files
│   ├── hico_det/      # builds the HICO-DET questions; gt.json holds the test ground truth
│   └── v-coco/        # V-COCO toolkit (adapted from s-gupta/v-coco) and question builders
├── src/
│   ├── evaluations/   # one folder per dataset: run the MLLM, then score
│   ├── models/        # wrappers for each MLLM family
│   └── Constants.py   # token ids, prompts and limits shared by the scripts
├── docs/              # project page (GitHub Pages)
└── requirements.txt
```

## HICO: recognition
 
**1. Build the questions.**
 
```bash
cd datasets/hico
mkdir -p annotations
./build_hico.sh <your-data>/hico_20150920/anno.mat <your-data>/hico_20150920/images/test2015 OD
```
 
The third argument sets how questions about absent objects are skipped:
 
| Mode | Which object classes are asked about | Output in `annotations/` |
| --- | --- | --- |
| `OD` (used in the paper) | Classes YOLO11x detects with confidence ≥ 0.1 | `hico_qa_test_unknown_od.json` |
| `GT` | Ground-truth objects (HICO's *known object* setting) | `hico_qa_test_GT.json` |
| `MLLM` | Classes the MLLM confirms with “Is there a `<object>` in the image? Answer with yes or no.” (threshold 0.5). Pass the model as a 4th argument. | `hico_qa_test_unknown_mllm.json` |
 
For Ensemble of Prompts, build the questions with several templates per class. The 4th argument is the number of templates:
 
```bash
mkdir -p annotations/Ensemble/3
./build_hico_ensemble.sh <your-data>/hico_20150920/anno.mat <your-data>/hico_20150920/images/test2015 OD 3
```
 
To filter with an [MMDetection](https://github.com/open-mmlab/mmdetection) detector instead of YOLO11x, install MMDetection and run `./build_hico_mmdet.sh <anno.mat> <images-dir> <mmdet-model>`, for example with `dino-5scale_swin-l_8xb2-12e_coco`.
 
**2. Run the MLLM.**
 
```bash
cd src/evaluations/hico
python evaluate_hico_classification.py \
  --model-name Qwen/Qwen2-VL-2B-Instruct \
  --img-dir <your-data>/hico_20150920/images/test2015 \
  --qa-filepath ../../../datasets/hico/annotations/hico_qa_test_unknown_od.json \
  --output-filepath ./results/Qwen2-VL-2B-Instruct.json
```
 
Each prompting strategy has its own script; all take the same four arguments.
 
| Script | Strategy | Model families |
| --- | --- | --- |
| `evaluate_hico_classification.py` | Baseline, no strategy | All [supported families](#supported-models) |
| `evaluate_hico_objects_context.py` | Objects as Context | MiniCPM-V, LLaVA-OneVision, Qwen2-VL / Qwen2.5-VL |
| `evaluate_hico_ensemble.py` | Ensemble of Prompts (use an `Ensemble/<N>/` question file) | All supported families |
| `evaluate_hico_caption.py` | Caption as Context | MiniCPM-V, Qwen2-VL / Qwen2.5-VL |
| `evaluate_hico_cot.py` | Multimodal Chain-of-Thought | MiniCPM-V, Qwen2-VL / Qwen2.5-VL |
| `evaluate_hico_combination.py` | Ensemble of Prompts with Objects as Context (use an `Ensemble/<N>/` question file) | MiniCPM-V, LLaVA-OneVision, Qwen2-VL / Qwen2.5-VL |
 
**3. Score.**
 
```bash
python map.py --results-filepath ./results/Qwen2-VL-2B-Instruct.json
```
 
## HICO-DET: detection
 
**1. Build the questions.** Each visual prompt needs its own wording (see [Object specification modes](#object-specification-modes)).
 
```bash
cd datasets/hico_det
mkdir -p annotations
python possible_questions.py          # annotations/questions_per_hoi.json
python possible_questions_bbox.py     # annotations/questions_per_hoi_bbox.json
python possible_questions_blur.py     # annotations/questions_per_hoi_blur.json
python possible_questions_gray.py     # annotations/questions_per_hoi_gray.json
python possible_questions_marker.py   # annotations/questions_per_hoi_marker.json
```
 
**2. Run the MLLM.** YOLO11x supplies the human and object boxes; `--mode` sets how the queried pair is pointed out to the model.
 
```bash
cd src/evaluations/hico_det
python evaluate_hico_det.py \
  --model-name Qwen/Qwen2-VL-2B-Instruct \
  --img-dir <your-data>/hico_20160224_det/images/test2015 \
  --gt-filepath ../../../datasets/hico_det/gt.json \
  --q-hoi-filepath ../../../datasets/hico_det/annotations/questions_per_hoi_blur.json \
  --mode Blur \
  --output-filepath ./results/Qwen2-VL-2B-Instruct_Blur.json \
  --save-folderpath <your-data>/visual_prompts/hico_det/Blur/
```
 
| Argument | Meaning |
| --- | --- |
| `--model-name` | Hugging Face model ID (see [Supported models](#supported-models)) |
| `--img-dir` | HICO-DET test images |
| `--gt-filepath` | `datasets/hico_det/gt.json`; this step only reads the image list from it |
| `--q-hoi-filepath` | Question file that matches `--mode` |
| `--mode` | Object specification strategy (default `Baseline`) |
| `--output-filepath` | Where the predictions are written |
| `--save-folderpath` | Where the modified images of visual modes are written |
 
To remove detector errors and evaluate object specification alone, run `evaluate_hico_det_gt_od.py` with the same arguments. It uses the ground-truth boxes instead of YOLO11x.
 
**3. Score.**
 
```bash
python map_bbox.py \
  --results-filepath ./results/Qwen2-VL-2B-Instruct_Blur.json \
  --gt-filepath ../../../datasets/hico_det/gt.json
```
 
This prints mAP on the full, rare and non-rare classes.
 
## V-COCO: detection
 
**One-time setup.** The V-COCO toolkit in `datasets/v-coco` (adapted from [s-gupta/v-coco](https://github.com/s-gupta/v-coco)) uses its own copy of `pycocotools`, which has to be compiled first. It builds with Cython 2 and needs matplotlib and scikit-image.
 
```bash
cd datasets/v-coco
pip install "cython<3" matplotlib scikit-image
(cd coco/PythonAPI && make)
 
python script_pick_annotations.py <your-data>/coco/annotations   # writes data/instances_vcoco_all_2014.json
mkdir -p annotations
python test_structure.py                                         # writes annotations/test.pickle (test ground truth)
```
 
`script_pick_annotations.py` reads `instances_train2014.json` and `instances_val2014.json` from that folder, and also writes `instances_trainval2014.json` there.
 
**1. Build the questions.** The HOI categories are the action–object combinations found in V-COCO trainval.
 
```bash
python possible_questions.py          # annotations/questions_per_hoi.json
python possible_questions_bbox.py     # also _blur, _gray and _marker, as for HICO-DET
python possible_questions_blur.py
python possible_questions_gray.py
python possible_questions_marker.py
```
 
**2. Run the MLLM.** Same arguments and modes as HICO-DET:
 
```bash
cd ../../src/evaluations/v-coco
python evaluate_vcoco.py \
  --model-name Qwen/Qwen2-VL-2B-Instruct \
  --img-dir <your-data>/coco/val2014 \
  --gt-filepath ../../../datasets/v-coco/annotations/test.pickle \
  --q-hoi-filepath ../../../datasets/v-coco/annotations/questions_per_hoi_blur.json \
  --mode Blur \
  --output-filepath ./results/Qwen2-VL-2B-Instruct_Blur.json \
  --save-folderpath <your-data>/visual_prompts/vcoco/Blur/
```
 
**3. Score** with the official V-COCO evaluation. Run it from `datasets/v-coco`; it reports AP<sub>role</sub> for scenarios 1 and 2.
 
```bash
cd ../../../datasets/v-coco
python map.py --results-filepath ../../src/evaluations/v-coco/results/Qwen2-VL-2B-Instruct_Blur.json
```

## Supported models
 
`--model-name` takes a Hugging Face model ID (or a local path). The wrapper is chosen from words in the name: `minicpm-v`, `llava-onevision`, `qwen`, `internvl2`, `phi` or `ovis`. A local folder name must therefore contain one of them.
 
| Family | Example IDs | In the paper |
| --- | --- | --- |
| Qwen2-VL | `Qwen/Qwen2-VL-2B-Instruct`, `Qwen/Qwen2-VL-7B-Instruct` | Yes |
| MiniCPM-V | `openbmb/MiniCPM-V`, `openbmb/MiniCPM-V-2` | Yes |
| LLaVA-OneVision | `llava-hf/llava-onevision-qwen2-0.5b-ov-hf`, `llava-hf/llava-onevision-qwen2-0.5b-si-hf` | Yes |
| InternVL2.5 | `OpenGVLab/InternVL2_5-1B`, `OpenGVLab/InternVL2_5-2B` | Yes |
| Phi-3.5-Vision | `microsoft/Phi-3.5-vision-instruct` | Yes |
| Qwen2.5-VL | `Qwen/Qwen2.5-VL-3B-Instruct` | No |
| InternVL2, InternVL2.5-MPO | `OpenGVLab/InternVL2-1B`, `OpenGVLab/InternVL2_5-1B-MPO` | No |
| Ovis2 | `AIDC-AI/Ovis2-1B` | No |
 
The strategy scripts support fewer families; see the table in [HICO: recognition](#hico-recognition).
 
## Object specification modes
 
For HICO-DET and V-COCO, `--mode` sets how the queried human–object pair is pointed out. Each mode expects the question file with matching wording:
 
| `--mode` | Strategy in the paper | Question file |
| --- | --- | --- |
| `Baseline` | Baseline: no hint | `questions_per_hoi.json` |
| `Context` | Objects as Context: crops of the person and object as extra images | `questions_per_hoi.json` |
| `Black` | Black Other Objects: every other detected object is masked | `questions_per_hoi.json` |
| `Blur` | Blur the Background | `questions_per_hoi_blur.json` |
| `Gray` | Gray the Background | `questions_per_hoi_gray.json` |
| `Crop` | Crop to the human–object pair | `questions_per_hoi.json` |
| `Bboxes` | Overlay Bounding Boxes | `questions_per_hoi_bbox.json` |
| `Marker` | Overlay Elliptic Markers | `questions_per_hoi_marker.json` |
| `Text_center` | Textual Center Coordinates | `questions_per_hoi.json` (the script writes the coordinates into the question) |
| `Text_boundary` | Textual Boundary Coordinates | `questions_per_hoi.json` (the script writes the coordinates into the question) |
 
`Crop_black`, `Crop_blur` and `Crop_context` combine the crop with another strategy. They are not reported in the paper; use the question file of the second strategy.
 
## 📊 Configurations behind the paper's main numbers
 
| Result in the paper | Script | Settings |
| --- | --- | --- |
| HICO: 53.50 mAP | `evaluate_hico_objects_context.py` | Qwen2-VL 2B, `OD` questions |
| HICO-DET: 23.69 mAP | `evaluate_hico_det.py` | Qwen2-VL 2B, `--mode Blur`, `_blur` questions |
| V-COCO: 32.27 / 34.93 AP<sub>role</sub> (scenarios 1 / 2) | `evaluate_vcoco.py` | Qwen2-VL 2B, `--mode Blur`, `_blur` questions |
| HICO-DET with ground-truth boxes: 51.41 mAP | `evaluate_hico_det_gt_od.py` | Qwen2-VL 2B, `--mode Context` |
 
To estimate the FLOPs of the MLLMs, see [vlm-complexity-calculation](https://github.com/oriol-rabasseda/vlm-complexity-calculation).
 
## 📜 Citation
 
If you use this code or the question–answer annotations, please cite:
 
```bibtex
@article{rabasseda2026benchmarking,
  title     = {Benchmarking Multimodal Large Language Models for Zero-Shot Human--Object Interaction},
  author    = {Rabasseda, Oriol and Li, Zenjie and Nasrollahi, Kamal and Escalera, Sergio},
  journal   = {Image and Vision Computing},
  volume    = {176},
  pages     = {106235},
  year      = {2026},
  publisher = {Elsevier},
  doi       = {10.1016/j.imavis.2026.106235}
}
```
 
## ⚖️ License
 
The code is released under the [Apache 2.0 license](LICENSE). The V-COCO toolkit in `datasets/v-coco` keeps its original licenses (`datasets/v-coco/LICENSE` and `datasets/v-coco/LICENSE_fast_rcnn`).