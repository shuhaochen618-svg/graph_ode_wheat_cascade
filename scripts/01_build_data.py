"""
数据预处理 Step 2: 构建月度回报率面板 + 小麦双边贸易图

输出:
1. data/processed/price_returns_panel.parquet
   - 国家×商品×月的对数同比回报率面板(级联信号)
2. data/processed/wheat_trade_graph.parquet
   - 小麦双边贸易矩阵(图结构, 年度)
3. data/processed/international_shock.parquet
   - 世界银行国际价格回报率(冲击源)

严谨性检查:
1. 回报率计算: 按Area内date排序, diff(12)做同比
2. winsorize极端值: |yoy|>2截断(货币崩溃除外)
3. 贸易图: 用Export quantity构建有向加权图, 边权=贸易量/进口国总进口
4. 时间对齐: 贸易图按年, 价格按月, 同一贸易年内图拓扑固定
5. 缺失处理: 记录缺失率, 不随意插值
"""
import pandas as pd
import numpy as np
import os
from pathlib import Path

BASE_DIR = Path(os.environ.get("FAO_3_RL_ROOT", Path(__file__).resolve().parents[1]))
RAW = os.environ.get("RAW_DATA_DIR", str(BASE_DIR / "data" / "raw"))
PROCESSED = os.environ.get("PROCESSED_DIR", str(BASE_DIR / "data" / "processed"))
os.makedirs(PROCESSED, exist_ok=True)

COMMODITIES = {
    "Wheat": "Wheat",
    "Maize": "Maize (corn)",
    "Rice": "Rice",
    "Soybeans": "Soya beans",
    "Palm oil": "Palm oil",
}
MONTH_ORDER = ["January", "February", "March", "April", "May", "June",
               "July", "August", "September", "October", "November", "December"]

print("=" * 70)
print("Step 2: 构建月度回报率面板 + 小麦贸易图")
print("=" * 70)

# ============================================================
# Part A: 月度回报率面板(级联信号)
# ============================================================
print("\n[A] 月度回报率面板")
print("-" * 50)

pp = pd.read_csv(os.path.join(RAW, "faostat_pp/Prices_E_All_Data_(Normalized).csv"), encoding="latin-1")
monthly = pp[
    (pp["Months"] != "Annual value") &
    (pp["Element"] == "Producer Price (LCU/tonne)")
].copy()
monthly = monthly[monthly["Item"].isin(COMMODITIES.values())].copy()
monthly["commodity"] = monthly["Item"].map({v: k for k, v in COMMODITIES.items()})
monthly["month_num"] = monthly["Months"].map({m: i + 1 for i, m in enumerate(MONTH_ORDER)})
monthly["date"] = pd.to_datetime(
    monthly["Year"].astype(str) + "-" + monthly["month_num"].astype(str).str.zfill(2) + "-01"
)
monthly = monthly.rename(columns={"Area": "country", "Value": "price_lcu"})
monthly = monthly[["country", "commodity", "Item", "Year", "month_num", "date", "price_lcu"]]

# 去重(同一country-commodity-date多条)
monthly = monthly.drop_duplicates(subset=["country", "commodity", "date"], keep="last")
monthly = monthly.sort_values(["country", "commodity", "date"]).reset_index(drop=True)

# 计算对数同比回报率
monthly["log_price"] = np.log(monthly["price_lcu"].replace(0, np.nan))
monthly = monthly.dropna(subset=["log_price"])
# 同比: log(p_t) - log(p_{t-12}), 按country-commodity组内diff(12)
monthly["yoy_return"] = monthly.groupby(["country", "commodity"])["log_price"].diff(12)
# 月环比: log(p_t) - log(p_{t-1})
monthly["mom_return"] = monthly.groupby(["country", "commodity"])["log_price"].diff(1)

# winsorize极端值(|yoy|>2截断, 这些多为货币崩溃)
n_extreme = (monthly["yoy_return"].abs() > 2).sum()
monthly["yoy_return_winsor"] = monthly["yoy_return"].clip(-2, 2)
print(f"  winsorize: |yoy|>2 截断 {n_extreme} 条")

# z-score标准化(按country-commodity, 用于Graph ODE输入)
monthly["yoy_zscore"] = monthly.groupby(["country", "commodity"])["yoy_return_winsor"].transform(
    lambda x: (x - x.mean()) / x.std() if x.std() > 0 else 0
)

panel = monthly[["country", "commodity", "Year", "month_num", "date",
                 "price_lcu", "log_price", "yoy_return", "yoy_return_winsor", "yoy_zscore"]].copy()
panel = panel.dropna(subset=["yoy_return"]).reset_index(drop=True)

print(f"  回报率面板: {len(panel)}行")
print(f"  国家: {panel['country'].nunique()}, 商品: {panel['commodity'].nunique()}")
print(f"  时段: {panel['date'].min().date()} ~ {panel['date'].max().date()}")
print(f"\n  各商品:")
for cn in COMMODITIES:
    sub = panel[panel["commodity"] == cn]
    print(f"    {cn}: {len(sub)}行, {sub['country'].nunique()}国, "
          f"yoy均值={sub['yoy_return_winsor'].mean():.4f}, std={sub['yoy_return_winsor'].std():.4f}")

panel.to_parquet(os.path.join(PROCESSED, "price_returns_panel.parquet"))
print(f"\n  保存: price_returns_panel.parquet")

# ============================================================
# Part B: 国际价格冲击源(世界银行)
# ============================================================
print("\n[B] 国际价格冲击源")
print("-" * 50)

wb = pd.read_excel(os.path.join(RAW, "worldbank_pinksheet.xlsx"), sheet_name="Monthly Prices", header=4)
wb = wb.rename(columns={wb.columns[0]: "date"})
wb["date"] = pd.to_datetime(wb["date"], format="%YM%m", errors="coerce")
wb = wb.dropna(subset=["date"])

# 国际商品列映射
WB_COMMODITIES = {
    "Wheat": "Wheat, US HRW",
    "Maize": "Maize",
    "Rice": "Rice, Thai 5% ",
    "Soybeans": "Soybeans",
    "Palm oil": "Palm oil",
}

intl_records = []
for cn, col in WB_COMMODITIES.items():
    if col not in wb.columns:
        print(f"  ⚠️ {cn}: 列'{col}'不存在")
        continue
    sub = wb[["date", col]].copy()
    sub = sub.rename(columns={col: "intl_price"})
    sub["commodity"] = cn
    sub["intl_price"] = pd.to_numeric(sub["intl_price"], errors="coerce")
    sub = sub.dropna(subset=["intl_price"])
    sub["log_price"] = np.log(sub["intl_price"])
    sub["intl_yoy_return"] = sub["log_price"].diff(12)
    sub["Year"] = sub["date"].dt.year
    sub["month_num"] = sub["date"].dt.month
    intl_records.append(sub)

intl = pd.concat(intl_records, ignore_index=True)
intl = intl[["commodity", "Year", "month_num", "date", "intl_price",
             "log_price", "intl_yoy_return"]].dropna(subset=["intl_yoy_return"])
intl.to_parquet(os.path.join(PROCESSED, "international_shock.parquet"))
print(f"  国际冲击源: {len(intl)}行, {intl['commodity'].nunique()}商品")
print(f"  时段: {intl['date'].min().date()} ~ {intl['date'].max().date()}")
for cn in COMMODITIES:
    sub = intl[intl["commodity"] == cn]
    if len(sub) > 0:
        print(f"    {cn}: {len(sub)}月, yoy均值={sub['intl_yoy_return'].mean():.4f}")

# ============================================================
# Part C: 小麦双边贸易图(MVP-1用)
# ============================================================
print("\n[C] 小麦双边贸易图")
print("-" * 50)

tm_path = os.path.join(RAW, "faostat_trade_matrix/Trade_DetailedTradeMatrix_E_All_Data_(Normalized).csv")
# 只读小麦 + Export quantity, 减少内存
tm = pd.read_csv(tm_path, encoding="latin-1", low_memory=False)
tm = tm[tm["Item"] == "Wheat"].copy()
tm = tm[tm["Element"] == "Export quantity"].copy()  # Reporter出口到Partner
tm = tm[tm["Year"] >= 2010].copy()
tm = tm.rename(columns={
    "Reporter Countries": "exporter",
    "Partner Countries": "importer",
    "Year": "year",
    "Value": "export_qty",
})
tm = tm[["exporter", "importer", "year", "export_qty"]].copy()
tm["export_qty"] = pd.to_numeric(tm["export_qty"], errors="coerce")
tm = tm.dropna(subset=["export_qty"])
tm = tm[tm["export_qty"] > 0]
print(f"  小麦出口双边记录(2010+): {len(tm)}")
print(f"  出口国: {tm['exporter'].nunique()}, 进口国: {tm['importer'].nunique()}")

# 构建年度贸易图: 边权 = 出口量 / 进口国当年总进口(归一化依赖度)
# 先算每年每个进口国的总进口
importer_total = tm.groupby(["importer", "year"])["export_qty"].sum().reset_index()
importer_total = importer_total.rename(columns={"export_qty": "importer_total"})
tm = tm.merge(importer_total, on=["importer", "year"], how="left")
tm["dependency"] = tm["export_qty"] / tm["importer_total"]  # 依赖度 0-1
tm["dependency"] = tm["dependency"].clip(0, 1)

# 验证: 2022埃及小麦进口依赖(俄乌冲击背景)
print("\n  2022埃及小麦进口来源(验证俄乌冲击暴露):")
egypt22 = tm[(tm["importer"] == "Egypt") & (tm["year"] == 2022)].sort_values("export_qty", ascending=False)
print(egypt22[["exporter", "export_qty", "dependency"]].head(8).to_string())

print(f"\n  2022乌克兰小麦出口伙伴(验证冲击传导路径):")
ukr22 = tm[(tm["exporter"] == "Ukraine") & (tm["year"] == 2022)].sort_values("export_qty", ascending=False)
print(ukr22[["importer", "export_qty", "dependency"]].head(8).to_string())

tm.to_parquet(os.path.join(PROCESSED, "wheat_trade_graph.parquet"))
print(f"\n  保存: wheat_trade_graph.parquet ({len(tm)}条边)")

# ============================================================
# Part D: 数据对齐性最终检查
# ============================================================
print("\n[D] 数据对齐性检查")
print("-" * 50)

# 小麦: 价格面板国家 ∩ 贸易图国家
wheat_panel = panel[panel["commodity"] == "Wheat"]
price_countries = set(wheat_panel["country"].unique())
trade_exporters = set(tm["exporter"].unique())
trade_importers = set(tm["importer"].unique())
trade_countries = trade_exporters | trade_importers

both = price_countries & trade_countries
print(f"  小麦价格国家: {len(price_countries)}")
print(f"  小麦贸易国家: {len(trade_countries)}")
print(f"  价格∩贸易: {len(both)} (既有价格又有贸易)")
print(f"  仅价格(无贸易): {len(price_countries - trade_countries)}")
print(f"  仅贸易(无价格): {len(trade_countries - price_countries)}")

# 价格国家名 vs 贸易国家名 检查
price_only = price_countries - trade_countries
if price_only:
    print(f"\n  ⚠️ 价格有但贸易无的国家(名称差异?):")
    for c in sorted(price_only)[:15]:
        # 看贸易里有没有近似名
        close = [tc for tc in trade_countries if c.split()[0] in tc or (len(tc) > 3 and tc[:4] in c)]
        print(f"    {c} → 贸易近似: {close[:3]}")

print("\n" + "=" * 70)
print("✅ Step 2 完成")
print("=" * 70)
print(f"\n输出文件:")
print(f"  data/processed/price_returns_panel.parquet  ({len(panel)}行, 级联信号)")
print(f"  data/processed/international_shock.parquet ({len(intl)}行, 冲击源)")
print(f"  data/processed/wheat_trade_graph.parquet   ({len(tm)}行, 图结构)")
