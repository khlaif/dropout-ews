"""Step 2a: create the held-out TEST set ONCE, before any exploration.

Why before EDA?  If we look at the test rows while exploring, our decisions
(which features to drop, how to group categories...) are secretly tuned to
the test set -> optimistic final score. So we explore the TRAIN part only.

Run from the project root:   python src/split.py
"""
from sklearn.model_selection import train_test_split
from config import SEED, TEST_SIZE, PROCESSED_DIR, TRAIN_CSV, TEST_CSV, BINARY_TARGET
from load_data import download_raw, add_binary_target

if __name__ == "__main__":
    df = add_binary_target(download_raw())

    train, test = train_test_split(
        df,
        test_size=TEST_SIZE,
        stratify=df[BINARY_TARGET],   # same dropout ratio in both parts
        random_state=SEED,            # same split every time
    )
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(TRAIN_CSV, index=False)
    test.to_csv(TEST_CSV, index=False)

    print(f"Train: {len(train)} rows | dropout rate = {train[BINARY_TARGET].mean():.3f}")
    print(f"Test : {len(test)} rows | dropout rate = {test[BINARY_TARGET].mean():.3f}")
    print("Test set saved. Do NOT open it again until final evaluation.")