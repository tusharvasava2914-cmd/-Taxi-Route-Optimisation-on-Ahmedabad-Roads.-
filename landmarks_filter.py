import pandas as pd
import re


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = "landmarks.csv"
OUTPUT_FILE = "landmarks_main.csv"


# ============================================================
# LOAD
# ============================================================

df = pd.read_csv(INPUT_FILE)

print("Original landmarks:", len(df))


# ============================================================
# REMOVE UNNAMED
# ============================================================

df = df[
    df["name"].notna() &
    (df["name"].astype(str).str.strip() != "")
].copy()


df["name"] = (
    df["name"]
    .astype(str)
    .str.strip()
    .str.replace(r"\s+", " ", regex=True)
)

name_lower = df["name"].str.lower()


# ============================================================
# IMPORTANT TYPES
# ============================================================

IMPORTANT_TYPES = {
    "Education",
    "Healthcare",
    "Transport",
    "Tourism",
    "Shopping",
    "Public Service",
    "Government",
    "Culture",
    "Leisure"
}

df = df[
    df["type"].isin(IMPORTANT_TYPES)
].copy()


# ============================================================
# HEALTHCARE — MAJOR PLACES ONLY
# ============================================================

healthcare = df["type"] == "Healthcare"

major_healthcare_words = (
    "hospital|"
    "medical college|"
    "medical institute|"
    "medical university|"
    "cancer|"
    "heart|"
    "civil|"
    "institute|"
    "apollo|"
    "sterling|"
    "zydus|"
    "shardaben|"
    "sanjivani|"
    "kidney"
)

healthcare_df = df[healthcare].copy()

healthcare_df = healthcare_df[
    healthcare_df["name"]
    .str.lower()
    .str.contains(
        major_healthcare_words,
        regex=True,
        na=False
    )
]


# Keep at most 100 healthcare landmarks.
# Prefer landmarks closer to Ahmedabad.

healthcare_df = healthcare_df.sort_values(
    "distance_km"
).head(100)


# Remove all healthcare from main dataframe
df = df[~healthcare]


# Add filtered healthcare back
df = pd.concat(
    [df, healthcare_df],
    ignore_index=True
)

# ============================================================
# EDUCATION — KEEP COLLEGES, UNIVERSITIES AND MAJOR INSTITUTES
# ============================================================

education = df["type"] == "Education"

major_education_words = (
    "university|"
    "college|"
    "institute|"
    "iit|"
    "iim|"
    "nit|"
    "engineering|"
    "technology|"
    "medical|"
    "law|"
    "management|"
    "polytechnic|"
    "campus|"
    "school"
)

education_df = df[education].copy()

education_df = education_df[
    education_df["name"]
    .str.lower()
    .str.contains(
        major_education_words,
        regex=True,
        na=False
    )
]

# Keep up to 150 education landmarks.
education_df = education_df.sort_values(
    "distance_km"
).head(150)

# Remove old education entries
df = df[~education]

# Add filtered education back
df = pd.concat(
    [df, education_df],
    ignore_index=True
)


# ============================================================
# SHOPPING — KEEP MAJOR SHOPPING LOCATIONS
# ============================================================

shopping = df["type"] == "Shopping"

major_shopping_words = (
    "mall|"
    "shopping|"
    "plaza|"
    "market|"
    "centre|"
    "center|"
    "bazaar|"
    "emporium|"
    "hypermarket|"
    "department"
)

shopping_df = df[shopping].copy()

shopping_df = shopping_df[
    shopping_df["name"]
    .str.lower()
    .str.contains(
        major_shopping_words,
        regex=True,
        na=False
    )
]

# Keep up to 100 shopping landmarks.
shopping_df = shopping_df.sort_values(
    "distance_km"
).head(100)

# Remove old shopping entries
df = df[~shopping]

# Add filtered shopping back
df = pd.concat(
    [df, shopping_df],
    ignore_index=True
)


# ============================================================
# TOURISM
# ============================================================

tourism = df["type"] == "Tourism"

# Remove generic tourism information points.
remove_tourism = (
    "information|tourist information|"
    "travel information"
)

df = df[
    (~tourism) |
    ~name_lower.str.contains(
        remove_tourism,
        regex=True,
        na=False
    )
]


# ============================================================
# LEISURE
# ============================================================
#
# Keep major places.
# Remove small/local parks and gardens.


leisure = df["type"] == "Leisure"

major_leisure_words = (
    "stadium|sports|water park|"
    "riverfront|lake|garden|park"
)

df = df[
    (~leisure) |
    name_lower.str.contains(
        major_leisure_words,
        regex=True,
        na=False
    )
]


# ============================================================
# REMOVE GENERIC / SMALL PLACES
# ============================================================

REMOVE_WORDS = [
    "atm",
    "parking",
    "car park",
    "petrol",
    "fuel station",
    "restaurant",
    "cafe",
    "tea stall",
    "bakery",
    "salon",
    "beauty parlour",
    "laundry",
    "tailor",
    "pharmacy",
    "chemist",
    "dentist",
    "doctor",
    "clinic",
    "diagnostic",
    "laboratory",
    "medical store",
    "mobile shop",
    "convenience store",
    "grocery",
    "kirana"
]

for word in REMOVE_WORDS:

    df = df[
        ~df["name"]
        .str.lower()
        .str.contains(
            re.escape(word),
            regex=True,
            na=False
        )
    ]


# ============================================================
# REMOVE DUPLICATES
# ============================================================

if "osm_id" in df.columns:

    df = df.drop_duplicates(
        subset=["osm_id"]
    )


df = df.drop_duplicates(
    subset=[
        "name",
        "latitude",
        "longitude"
    ]
)


# ============================================================
# CREATE NEW LANDMARK IDs
# ============================================================

df = df.reset_index(drop=True)

df["landmark_id"] = [
    f"L{i:04d}"
    for i in range(1, len(df) + 1)
]


# ============================================================
# FINAL COLUMNS
# ============================================================

columns = [
    "landmark_id",
    "osm_id",
    "name",
    "latitude",
    "longitude",
    "type",
    "distance_km"
]

df = df[
    [c for c in columns if c in df.columns]
]


# ============================================================
# SORT
# ============================================================

df = df.sort_values(
    ["type", "name"]
).reset_index(drop=True)


# ============================================================
# SAVE
# ============================================================

df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# SUMMARY
# ============================================================

print("\n==========================================")
print("LANDMARK FILTER COMPLETE")
print("==========================================")

print(
    "Original:",
    len(pd.read_csv(INPUT_FILE))
)

print(
    "Final:",
    len(df)
)

print("\nBy type:")
print(
    df["type"].value_counts()
)

print("\nSaved:")
print(OUTPUT_FILE)

print("\nSample:")
print(
    df.head(20).to_string(index=False)
)