from datasets import load_dataset


def print_split_sizes(name, dataset):
    # Print splits in the order we use them, even if the dataset lists them differently.
    split_order = {"train": 0, "validation": 1, "test": 2}
    print(f"\n{name}")
    for split in sorted(dataset, key=lambda name: split_order.get(name, 3)):
        print(f"  {split}: {len(dataset[split]):,} examples")


# load_dataset downloads the data on the first run and reuses its local cache after that.
gsm8k = load_dataset("openai/gsm8k", "main")
print_split_sizes("GSM8K", gsm8k)

# Look at a math problem and its worked solution from the training split.
example = gsm8k["train"][0]
print("\nExample question:")
print(example["question"])
print("\nExample answer:")
print(example["answer"])

# HellaSwag asks the model to choose the most likely ending to a short story.
print("\n" + "-" * 50)
hellaswag = load_dataset("Rowan/hellaswag")
print_split_sizes("HellaSwag", hellaswag)

# The public test split has no answer labels. Use a validation example to see the answer.
example = hellaswag["validation"][0]
print("\nValidation context")
print(example["ctx"])
for index, ending in enumerate(example["endings"]):
    print(f"  {index}. {ending}")
# The label is a string containing the index of the correct ending, starting at 0.
answer_index = int(example["label"])
print(f"Correct ending is {answer_index}. {example['endings'][answer_index]}")

# ARC-Easy contains multiple-choice science questions. ARC-Challenge is a separate config.
print("\n" + "-" * 50)
arc_easy = load_dataset("allenai/ai2_arc", "ARC-Easy")
print_split_sizes("ARC-Easy", arc_easy)

# Match answerKey to the labels from the dataset, which can use letters or numbers.
example = arc_easy["test"][0]
print("\nTest question")
print(example["question"])
choices = example["choices"]
for label, choice in zip(choices["label"], choices["text"]):
    print(f"  {label}. {choice}")
answer_index = choices["label"].index(example["answerKey"])
print(f"Correct answer is {example['answerKey']}. {choices['text'][answer_index]}")

# WinoGrande asks which of two options best fills the blank in a sentence.
print("\n" + "-" * 50)
winogrande = load_dataset("allenai/winogrande", "winogrande_xl")
print_split_sizes("WinoGrande (winogrande_xl)", winogrande)

# Use the labeled validation split. The answer is "1" for option1 or "2" for option2.
example = winogrande["validation"][0]
print("\nValidation sentence")
print(example["sentence"])
print(f"  1. {example['option1']}")
print(f"  2. {example['option2']}")
answer = example[f"option{example['answer']}"]
print(f"Correct answer is {example['answer']}. {answer}")
print(example["sentence"].replace("_", answer, 1))
