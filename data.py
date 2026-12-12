from datasets import load_dataset

# Download the English-French subset of OPUS Books
dataset = load_dataset("Helsinki-NLP/opus_books", "en-fr")

# Check the dataset structure
print(dataset)

# Print a sample translation pair
sample = dataset["train"][0]["translation"]
print(f"English: {sample['en']}")
print(f"French:  {sample['fr']}")
# Create an 80/20 train-validation split
split_dataset = dataset["train"].train_test_split(test_size=0.2, seed=42)

# Access your splits
train_data = split_dataset["train"]
val_data = split_dataset["test"]

# Optional: Save to disk in Arrow format for fast loading later
split_dataset.save_to_disk("./opus_en_fr_data")

# Optional: Export to CSV if you prefer working with pandas
train_data.to_csv("train_en_fr.csv")