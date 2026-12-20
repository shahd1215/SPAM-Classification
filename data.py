"""Shared data loading so baseline and fine-tuned model use the EXACT same splits."""
from datasets import load_dataset

SEED = 42
DATASET = "SetFit/enron_spam"  # English emails, label: 0 = ham, 1 = spam


def load_splits():
    ds = load_dataset(DATASET)
    # Hold out 10% of train as validation; keep the official test set untouched.
    split = ds["train"].train_test_split(test_size=0.1, seed=SEED)
    train, val, test = split["train"], split["test"], ds["test"]
    return train, val, test


if __name__ == "__main__":
    train, val, test = load_splits()
    print(f"train={len(train)}  val={len(val)}  test={len(test)}")
    print("columns:", train.column_names)
    print("example:", train[0]["text"][:200].replace("\n", " "), "->", train[0]["label"])
