import pandas as pd
import json
from collections import Counter

df = pd.read_csv("/files/capstone_Helena_Pictet/data/processed/listings_clean.csv")

def parse_amenities(text):
    try:
        return json.loads(text)
    except:
        return []

df["amenities_list"] = df["amenities"].apply(parse_amenities)

# Get all unique amenities and their counts
counts = Counter(
    amenity
    for items in df["amenities_list"]
    for amenity in items
)

total_listings = len(df)

# Create detailed amenities report
with open('/files/capstone_Helena_Pictet/data/processed/amenities_report.txt', 'w') as f:
    f.write("="*70 + "\n")
    f.write("AIRBNB AMENITIES ANALYSIS\n")
    f.write("="*70 + "\n\n")
    f.write(f"Total listings analyzed: {total_listings}\n")
    f.write(f"Total unique amenities: {len(counts)}\n")
    f.write("\n" + "="*70 + "\n")
    f.write("TOP 30 MOST COMMON AMENITIES\n")
    f.write("="*70 + "\n\n")
    
    for i, (amenity, count) in enumerate(counts.most_common(30), 1):
        percentage = (count / total_listings) * 100
        f.write(f"{i:2d}. {amenity:.<50} {count:>4} ({percentage:>5.1f}%)\n")
    
    f.write("\n" + "="*70 + "\n")
    f.write("ALL AMENITIES (ALPHABETICAL)\n")
    f.write("="*70 + "\n\n")
    
    for i, amenity in enumerate(sorted(counts.keys()), 1):
        count = counts[amenity]
        percentage = (count / total_listings) * 100
        f.write(f"{i:3d}. {amenity:.<50} {count:>4} ({percentage:>5.1f}%)\n")

print("✓ Amenities report saved to:")
print("  /files/capstone_Helena_Pictet/data/processed/amenities_report.txt")

# Also create a CSV for easy analysis
amenities_df = pd.DataFrame([
    {
        'amenity': amenity,
        'count': count,
        'percentage': (count / total_listings) * 100
    }
    for amenity, count in counts.items()
]).sort_values('count', ascending=False)

amenities_df.to_csv('/files/capstone_Helena_Pictet/data/processed/amenities_statistics.csv', index=False)
print("✓ Amenities statistics saved to:")
print("  /files/capstone_Helena_Pictet/data/processed/amenities_statistics.csv")

# Print preview
print("\n" + "="*70)
print(f"FOUND {len(counts)} UNIQUE AMENITIES")
print("="*70)
print("\nTop 20:")
for i, (amenity, count) in enumerate(counts.most_common(20), 1):
    percentage = (count / total_listings) * 100
    print(f"{i:2d}. {amenity:.<45} {count:>4} ({percentage:>5.1f}%)")