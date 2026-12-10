import json
import os
import torch
import lm_eval
from lm_eval.models.huggingface import HFLM
from lm_eval.utils import make_table
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# Load the 4-bit model the same way as our GSM8K script (NF4, bfloat16 compute)
quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                           bnb_4bit_compute_dtype=torch.bfloat16)
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", quantization_config=quant, device_map="cuda")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")

# Hand the already-loaded model to lm-eval and run the same three benchmarks
lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=16)
output = lm_eval.simple_evaluate(model=lm, tasks=["winogrande", "hellaswag", "arc_easy"])

# Print the same table as before, and save the scores
print(make_table(output))
os.makedirs("results/lm_eval/base_4bit", exist_ok=True)
with open("results/lm_eval/base_4bit/results.json", "w") as f:
    json.dump({"results": output["results"], "n-samples": output["n-samples"]}, f, indent=2)
