"""
build_panel.py
--------------
Build the return panel the note uses, data/crsp_logret.parquet, from a licensed
CRSP extract. The extract is not distributed (CRSP licence via WRDS).

Input: a CSV from WRDS, CRSP Version 2 (CIZ), "Daily Index and Portfolios on
S&P 500" constituent join, one row per (member stock, trading day) while the
stock was an index member, 2 January 1985 to 31 December 2025, with at least
the columns PERMNO, DlyCalDt (date) and DlyRet (daily total return, delisting
returns included by CRSP).

Output: a date x PERMNO table of daily log returns, NaN outside a stock's
membership spells, so the non-missing pattern is the point-in-time universe.
This matches the panel used for every result in results/.

Usage: python build_panel.py /path/to/crsp_extract.csv
"""
import os, sys
import numpy as np, pandas as pd

HERE=os.path.dirname(os.path.abspath(__file__)); OUT=os.path.join(HERE,"..","data","crsp_logret.parquet")

def main(path):
    df=pd.read_csv(path,usecols=["PERMNO","DlyCalDt","DlyRet"],low_memory=False)
    df["DlyCalDt"]=pd.to_datetime(df["DlyCalDt"]); df=df.sort_values(["DlyCalDt","PERMNO"])
    df["logret"]=np.log1p(df["DlyRet"].clip(lower=-0.9999))   # total-loss days have no log return
    df=df.drop_duplicates(["DlyCalDt","PERMNO"],keep="last")
    wide=df.pivot(index="DlyCalDt",columns="PERMNO",values="logret"); wide.columns=wide.columns.astype(int)
    os.makedirs(os.path.dirname(OUT),exist_ok=True); wide.to_parquet(OUT)
    print(f"{wide.shape[0]} days x {wide.shape[1]} stocks -> {OUT}")

if __name__=="__main__":
    if len(sys.argv)!=2: sys.exit(__doc__)
    main(sys.argv[1])
