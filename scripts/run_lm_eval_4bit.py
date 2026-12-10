import argparse
import json
from pathlib import Path
import torch
import lm_eval
from lm_eval.models.huggingface import HFLM
from lm_eval.utils import make_table
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

parser = argparse.ArgumentParser()
parser.add_argument("--adapter", type=Path, help="Path to a trained QLoRA adapter")
args = parser.parse_args()
output_dir = Path("results/lm_eval") / (args.adapter.name if args.adapter else "base_4bit")

# Load the 4-bit model the same way as our GSM8K script (NF4, bfloat16 compute)
quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                           bnb_4bit_compute_dtype=torch.bfloat16)
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", quantization_config=quant, device_map="cuda")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
if args.adapter:
    from peft import PeftModel

    model = PeftModel.from_pretrained(model, args.adapter)

# Hand the already-loaded model to lm-eval and run the same three benchmarks
lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=16)
output = lm_eval.simple_evaluate(model=lm, tasks=["winogrande", "hellaswag", "arc_easy"])

# Print the same table as before, and save the scores
print(make_table(output))
output_dir.mkdir(parents=True, exist_ok=True)
with (output_dir / "results.json").open("w") as f:
    json.dump({"results": output["results"], "n-samples": output["n-samples"]}, f, indent=2)
