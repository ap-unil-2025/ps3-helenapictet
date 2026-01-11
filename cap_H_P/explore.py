import csv

path = "cap_H_P/data/processed/listings_final_with_features.csv"

with open(path, newline="", encoding="utf-8") as f:
    reader = csv.reader(f)
    first_row = next(reader, None)  # header or first data row
    if first_row is None:
        print("Empty CSV (0 rows, 0 columns)")
    else:
        num_cols = len(first_row)
        num_rows = sum(1 for _ in reader)  # remaining rows
        print(f"Rows (excluding first row): {num_rows}")
        print(f"Columns: {num_cols}")
        print(f"Total rows (including first row): {num_rows + 1}")
