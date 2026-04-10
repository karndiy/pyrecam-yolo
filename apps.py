import yfinance as yf
import pandas as pd
import numpy as np
import requests

def get_set50_list():
    """ดึงรายชื่อหุ้น SET50 จาก Wikipedia อัตโนมัติ"""
    try:
        url = 'https://en.wikipedia.org/wiki/SET50_Index'
        table = pd.read_html(url)
        # ปกติจะเป็นตารางแรกที่มีรายชื่อหุ้น
        df_list = table[1] 
        symbols = df_list['Symbol'].tolist()
        return [s + ".BK" for s in symbols]
    except Exception as e:
        print(f"Error fetching SET50 list: {e}")
        # fallback list กรณีดึง auto ไม่ได้
        return ["ADVANC.BK", "AOT.BK", "BBL.BK", "CPALL.BK", "KBANK.BK", "PTT.BK"]

def calculate_rsi_wilder(series, window=14):
    """คำนวณ RSI แบบ Wilder's Smoothing (แม่นยำกว่าแบบ Simple)"""
    delta = series.diff()
    gain = (delta.where(delta > 0, 0))
    loss = (-delta.where(delta < 0, 0))
    
    # ใช้แบบ Exponential Moving Average ตามสูตรดั้งเดิมของ J. Welles Wilder
    avg_gain = gain.ewm(alpha=1/window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/window, min_periods=window, adjust=False).mean()
    
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))

# --- เริ่มการทำงาน ---
symbols = get_set50_list()
results = []

print(f"Analyzing {len(symbols)} stocks from SET50...")

# ดึงข้อมูลรวดเดียว (Batch Download) จะเร็วกว่าวนลูปทีละตัว
data = yf.download(symbols, period="1y", interval="1d", progress=False)

for symbol in symbols:
    try:
        # แก้ปัญหา Multi-index ด้วยการดึงเฉพาะ Column ที่ต้องการ
        # และใช้ .dropna() เพื่อป้องกันค่า Null ในการคำนวณ
        df_close = data['Close'][symbol].dropna()
        
        if len(df_close) < 30: continue

        # คำนวณ RSI และ Volatility
        rsi_series = calculate_rsi_wilder(df_close)
        returns = df_close.pct_change()
        volatility = returns.std() * np.sqrt(252) * 100
        
        # ดึงค่าล่าสุด (Scalar value)
        current_price = float(df_close.iloc[-1])
        current_rsi = float(rsi_series.iloc[-1])
        
        results.append({
            "Symbol": symbol.replace(".BK", ""),
            "Price": round(current_price, 2),
            "RSI (14)": round(current_rsi, 2),
            "Risk (Vol %)": round(volatility, 2),
            "Status": "Overbought" if current_rsi > 70 else "Oversold" if current_rsi < 30 else "Neutral"
        })
    except Exception:
        continue

# จัดรูปแบบตารางรายงาน
report = pd.DataFrame(results).sort_values(by="RSI (14)", ascending=False)

print("\n" + "="*50)
print("--- SET50 STOCK ANALYSIS REPORT ---")
print("="*50)
print(report.to_string(index=False, justify='center'))