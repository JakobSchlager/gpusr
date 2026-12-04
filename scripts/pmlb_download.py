from pmlb import fetch_data

dataset = "579_fri_c0_250_5"

df = fetch_data(dataset)
target = df.pop("target")
df["target"] = target
df.to_csv(f"../data/{dataset}.txt", sep="\t", header=False, index=False)
