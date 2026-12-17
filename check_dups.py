import pandas as pd

df = pd.read_excel("data/Mobile phone signaling data-August 2022.xlsx")
wide = df.pivot(index="date", columns="StationNam", values="SUM_dayall1")
groups = wide.T.groupby(list(wide.index)).apply(lambda g: list(g.index))
for names in groups:
    if len(names) > 1:
        print(names, int(wide[names[0]].mean()))
fv = df.groupby("StationNam")["FREQUENCY"].agg(["min", "max", "nunique"])
print(fv[fv["nunique"] > 1].to_string())
print(df["FREQUENCY"].describe())
