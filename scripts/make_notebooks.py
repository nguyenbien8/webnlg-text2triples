"""Generate the two Kaggle notebooks in notebooks/ (run once after editing)."""
import json
import os

REPO = "https://github.com/nguyenbien8/webnlg-text2triples.git"

SETUP = [
    ("md", "## 0. Setup\nKaggle settings: **Accelerator = GPU T4 x2**, **Internet = On**. "
           "Run with *Save Version -> Save & Run All (Commit)* so that it keeps running in the background (<= 12 h)."),
    ("code", f"""import glob, os, shutil, subprocess, tarfile, zipfile
REPO_URL = "{REPO}"
REPO_DIR = "/kaggle/working/webnlg-text2triples"
if not os.path.isdir(REPO_DIR):
    # 1) code attached as a Kaggle dataset (folder or archive), 2) otherwise clone from GitHub
    hits = glob.glob("/kaggle/input/**/src/transformer/train.py", recursive=True)
    archives = [p for p in glob.glob("/kaggle/input/**/*", recursive=True)
                if p.endswith((".zip", ".tar.gz", ".tgz", ".tar"))]
    if hits:
        shutil.copytree(os.path.dirname(os.path.dirname(os.path.dirname(hits[0]))), REPO_DIR)
    elif archives:
        os.makedirs(REPO_DIR)
        a = archives[0]
        (zipfile.ZipFile(a) if a.endswith(".zip") else tarfile.open(a)).extractall(REPO_DIR)
        inner = glob.glob(REPO_DIR + "/**/src/transformer/train.py", recursive=True)[0]
        root = os.path.dirname(os.path.dirname(os.path.dirname(inner)))
        if root != REPO_DIR:
            for f in os.listdir(root):
                shutil.move(os.path.join(root, f), REPO_DIR)
    else:
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, REPO_DIR], check=True)
os.chdir(REPO_DIR)
print(sorted(os.listdir(REPO_DIR)))"""),
    ("code", "!nvidia-smi\n!pip install -q -r requirements.txt\n"
             "# the Kaggle image ships torchao 0.10, which recent PEFT rejects (ImportError); it is not used here\n"
             "!pip uninstall -y -q torchao\n"
             "# download WebNLG once (avoids two processes writing the HF cache at the same time)\n"
             "!python -c \"from src.data import load_examples; d=load_examples(); print({k: len(v) for k, v in d.items()})\""),
    ("code", "import torch; print(torch.__version__, torch.cuda.device_count(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])"),
]

COLLECT = ("code", """%%bash
# keep only small, reproducible artefacts (configs, logs, predictions, metrics, tokenizer, adapters)
mkdir -p results
for d in outputs/*/; do
  n=$(basename $d); mkdir -p results/$n
  find $d -maxdepth 1 -type f \\( -name '*.json' -o -name '*.jsonl' -o -name '*.log' \\) -exec cp {} results/$n/ \\;
done
for f in outputs/*/predictions_test_*.jsonl; do
  n=$(basename $(dirname $f))
  [ -d results/$n/kg ] || python scripts/build_kg.py $f --out results/$n/kg --figure report/figures/kg_$n.png
done
python scripts/data_stats.py --out results/data_stats.json --figure report/figures/data_ntriples.pdf
python scripts/plot_losses.py --results results --out report/figures
python scripts/make_report_tables.py --results results --out report/tables
cd /kaggle/working && zip -qr results_$(date +%H%M).zip webnlg-text2triples/results webnlg-text2triples/report/figures webnlg-text2triples/report/tables
ls -la /kaggle/working""")

TF = SETUP + [
    ("md", "## 1. Unit tests (architecture sanity checks)"),
    ("code", "!python -m pytest -q tests"),
    ("md", "## 2. Train Transformer-base (GPU 0) and the improved Transformer (GPU 1) in parallel\n"
           "Each run: BPE tokenizer trained on train only -> training with teacher forcing -> best checkpoint "
           "by validation micro-F1 -> greedy + beam decoding of validation/test -> metrics. "
           "Re-running the cell resumes from `last.pt`."),
    ("code", """%%bash
mkdir -p outputs/transformer_base outputs/transformer_improved
CUDA_VISIBLE_DEVICES=0 python -u -m src.transformer.train --config configs/transformer_base.yaml \\
    --output_dir outputs/transformer_base > outputs/transformer_base/train.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python -u -m src.transformer.train --config configs/transformer_improved.yaml \\
    --output_dir outputs/transformer_improved > outputs/transformer_improved/train.log 2>&1 &
wait
grep -h -E "^\\[|done|early" outputs/transformer_*/train.log"""),
    ("code", "!tail -n 5 outputs/transformer_base/train.log outputs/transformer_improved/train.log"),
    ("md", "## 3. Collect results, KG, figures, LaTeX tables\nDownload `results_*.zip` from the Output tab. "
           "`outputs/*/best.pt` are the checkpoints (keep them as a Kaggle dataset / HF Hub for reproducibility)."),
    COLLECT,
]

QWEN = SETUP + [
    ("md", "## 1. LoRA supervised fine-tuning of Qwen2.5-1.5B-Instruct (2 GPUs, DDP)\n"
           "If `torchrun` fails on your image, use the single-GPU fallback in the next cell instead."),
    ("code", """%%bash
mkdir -p outputs/qwen_sft
torchrun --nproc_per_node 2 -m src.llm.sft --config configs/qwen_lora.yaml --output_dir outputs/qwen_sft \\
    2>&1 | tee outputs/qwen_sft/train.log | grep -vE "it/s\\]|s/it\\]" """),
    ("code", "# Fallback (single GPU, slower):\n# !python -m src.llm.sft --config configs/qwen_lora.yaml --output_dir outputs/qwen_sft"),
    ("md", "## 2. In parallel\n* **GPU 0**: evaluate the SFT adapter (val+test), then zero-shot and 3-shot baselines (no fine-tuning)\n"
           "* **GPU 1**: improvement -- GRPO reinforcement learning from the SFT adapter (reward = triple F1)"),
    ("code", """%%bash
mkdir -p outputs/qwen_zeroshot outputs/qwen_3shot outputs/qwen_grpo
( CUDA_VISIBLE_DEVICES=0 python -u -m src.llm.predict --adapter outputs/qwen_sft/adapter \\
      --output_dir outputs/qwen_sft --splits validation test > outputs/qwen_sft/predict.log 2>&1 ;
  CUDA_VISIBLE_DEVICES=0 python -u -m src.llm.predict --output_dir outputs/qwen_zeroshot \\
      --splits test > outputs/qwen_zeroshot/predict.log 2>&1 ;
  CUDA_VISIBLE_DEVICES=0 python -u -m src.llm.predict --few_shot 3 --output_dir outputs/qwen_3shot \\
      --splits test > outputs/qwen_3shot/predict.log 2>&1 ) &
CUDA_VISIBLE_DEVICES=1 python -u -m src.llm.grpo --config configs/qwen_grpo.yaml \\
    --output_dir outputs/qwen_grpo > outputs/qwen_grpo/train.log 2>&1 &
wait
grep -h "^\\[" outputs/qwen_*/*.log"""),
    ("md", "## 3. Collect results, KG, figures, LaTeX tables\nDownload `results_*.zip` (includes LoRA adapters' configs/logs; "
           "the adapters themselves are in `outputs/qwen_*/adapter`)."),
    COLLECT,
]


SMOKE = SETUP + [
    ("md", "## Quick GPU smoke test of the LLM code paths (tiny budgets)"),
    ("code", "!python -m pytest -q tests 2>&1 | tail -5"),
    ("code", """%%bash
torchrun --nproc_per_node 2 -m src.llm.sft --config configs/qwen_lora.yaml --output_dir outputs/s_sft \\
  train_limit=512 epochs=1 eval_steps=8 logging_steps=4 val_subset=32 2>&1 | grep -vE "it/s\\]|s/it\\]" | tail -45
ls outputs/s_sft outputs/s_sft/adapter"""),
    ("code", """%%bash
python -u -m src.llm.predict --adapter outputs/s_sft/adapter --output_dir outputs/s_sft --splits test --limit 96 2>&1 | grep -E "^\\[|Error|error"
python -u -m src.llm.predict --output_dir outputs/s_zero --splits test --limit 32 2>&1 | grep -E "^\\[|Error|error"
head -c 1500 outputs/s_sft/predictions_test_greedy.jsonl"""),
    ("code", """%%bash
python -u -m src.llm.grpo --config configs/qwen_grpo.yaml --output_dir outputs/s_grpo sft_adapter=outputs/s_sft/adapter \\
  steps=4 eval_every=2 val_subset=32 predict_after=false 2>&1 | grep -vE "Loading|it/s" | tail -30
nvidia-smi --query-gpu=memory.used,memory.total --format=csv"""),
]

TF_COPY = SETUP + [
    ("md", "## Ablation: surface-form targets (GPU 0) and + pointer-generator copy mechanism (GPU 1)"),
    ("code", r"""%%bash
mkdir -p outputs/transformer_surface outputs/transformer_copy
CUDA_VISIBLE_DEVICES=0 python -u -m src.transformer.train --config configs/transformer_surface.yaml \
    --output_dir outputs/transformer_surface > outputs/transformer_surface/train.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python -u -m src.transformer.train --config configs/transformer_copy.yaml \
    --output_dir outputs/transformer_copy > outputs/transformer_copy/train.log 2>&1 &
wait
grep -h -E "^\[|done|early|Error|Traceback" outputs/transformer_*/train.log"""),
    COLLECT,
]

TF_SUB = SETUP + [
    ("md", "## Ablation: entity-substitution augmentation without (GPU 0) and with (GPU 1) the copy mechanism"),
    ("code", r"""%%bash
mkdir -p outputs/transformer_surface_sub outputs/transformer_copy_sub
CUDA_VISIBLE_DEVICES=0 python -u -m src.transformer.train --config configs/transformer_surface_sub.yaml \
    --output_dir outputs/transformer_surface_sub > outputs/transformer_surface_sub/train.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python -u -m src.transformer.train --config configs/transformer_copy_sub.yaml \
    --output_dir outputs/transformer_copy_sub > outputs/transformer_copy_sub/train.log 2>&1 &
wait
grep -h -E "^\[|done|early|Error|Traceback" outputs/transformer_*/train.log"""),
    COLLECT,
]


def nb(cells):
    out = []
    for kind, src in cells:
        c = {"cell_type": "markdown" if kind == "md" else "code", "metadata": {}, "source": src.splitlines(True)}
        if kind == "code":
            c.update({"execution_count": None, "outputs": []})
        out.append(c)
    return {"cells": out, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"},
                                       "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True}},
            "nbformat": 4, "nbformat_minor": 5}


if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for name, cells in (("kaggle_transformer.ipynb", TF), ("kaggle_qwen.ipynb", QWEN), ("kaggle_smoke.ipynb", SMOKE), ("kaggle_transformer_copy.ipynb", TF_COPY), ("kaggle_transformer_sub.ipynb", TF_SUB)):
        with open(os.path.join(root, "notebooks", name), "w", encoding="utf-8") as f:
            json.dump(nb(cells), f, indent=1, ensure_ascii=False)
    print("notebooks written")
