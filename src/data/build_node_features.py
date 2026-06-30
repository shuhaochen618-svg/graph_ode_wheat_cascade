"""构建小麦节点静态特征: 自给率/产量/进出口比"""
import pandas as pd

trade = pd.read_csv("/home/csh/FAO_3_RL/data/raw/faostat_trade.csv", encoding="latin-1",
                    low_memory=False, usecols=["Area", "Item", "Element", "Year", "Value"])
trade = trade[(trade["Item"] == "Wheat") & (trade["Year"] >= 2010)]

prod = pd.read_csv("/home/csh/FAO_3_RL/data/raw/faostat_production.csv", encoding="latin-1",
                   low_memory=False, usecols=["Area", "Item", "Element", "Year", "Value"])
prod = prod[(prod["Item"] == "Wheat") & (prod["Element"] == "Production") & (prod["Year"] >= 2010)]
prod = prod.rename(columns={"Value": "production"})

imp = trade[trade["Element"] == "Import quantity"].rename(columns={"Value": "import_qty"})[["Area", "Year", "import_qty"]]
exp = trade[trade["Element"] == "Export quantity"].rename(columns={"Value": "export_qty"})[["Area", "Year", "export_qty"]]

ssr = prod.merge(imp, on=["Area", "Year"], how="left").merge(exp, on=["Area", "Year"], how="left")
ssr["import_qty"] = ssr["import_qty"].fillna(0)
ssr["export_qty"] = ssr["export_qty"].fillna(0)
ssr["total_supply"] = ssr["production"] + ssr["import_qty"]
ssr["self_sufficiency"] = ssr["production"] / ssr["total_supply"].clip(lower=1)
ssr["net_export_ratio"] = ssr["export_qty"] / ssr["production"].clip(lower=1)
ssr = ssr[(ssr["self_sufficiency"] >= 0) & (ssr["self_sufficiency"] <= 2)]

print("自给率统计:")
print(ssr["self_sufficiency"].describe())

print("\n2022关键国自给率:")
key = ssr[ssr["Year"] == 2022].set_index("Area")
key_countries = ["Ukraine", "Russian Federation", "Egypt", "United States of America",
                 "France", "Germany", "China, mainland"]
for c in key_countries:
    if c in key.index:
        r = key.loc[c]
        print(f"  {c}: 产量={r['production']:.0f}, 进口={r['import_qty']:.0f}, "
              f"出口={r['export_qty']:.0f}, 自给率={r['self_sufficiency']:.2f}, 出口比={r['net_export_ratio']:.2f}")

node_feat = ssr[["Area", "Year", "production", "import_qty", "export_qty",
                  "self_sufficiency", "net_export_ratio"]].copy()
node_feat.to_parquet("/home/csh/FAO_3_RL/data/processed/wheat_node_features.parquet")
n_countries = node_feat["Area"].nunique()
print(f"\n保存节点特征: {len(node_feat)}行, {n_countries}国")
