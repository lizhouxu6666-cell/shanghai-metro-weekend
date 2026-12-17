import pandas as pd

x = pd.ExcelFile("data/Mobile phone signaling data-August 2022.xlsx")
print("sheets:", x.sheet_names)
df = x.parse(x.sheet_names[0])
print(df.shape)
print(df.dtypes)
print(df.head(5).to_string())
d = pd.to_datetime(df["date"].astype(str), errors="coerce")
print("bad dates:", d.isna().sum(), d.min(), d.max(), "n dates:", d.nunique())
print("stations:", df["StationNam"].nunique())
df["d"] = d
print("unique station-date:", df[["StationNam", "d"]].drop_duplicates().shape[0],
      "dup rows:", df.duplicated(["StationNam", "d"]).sum())
y = df["SUM_dayall1"]
print("y missing/zero/neg:", y.isna().sum(), (y == 0).sum(), (y < 0).sum())
print(y.describe())
cnt = df.groupby("StationNam")["d"].nunique()
print("stations with <31 days:", (cnt < 31).sum())
for s in ["同济大学", "五角场", "陆家嘴", "人民广场"]:
    m = df["StationNam"].astype(str).str.contains(s)
    print(s, sorted(df.loc[m, "StationNam"].unique()), m.sum())
