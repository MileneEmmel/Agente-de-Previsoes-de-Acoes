"""
PREVISÃO DE AÇÕES 
=============================================================================
Modelo     : Deep Learning - LSTM (Long Short-Term Memory)
Validação  : Walk-forward com janela expansiva (Com Embargo D-5)
Target     : Classificação Binária (1 = Alta, 0 = Baixa)
Filtros    : VIX >= 20  |  Probabilidade de Alta >= 65%
=============================================================================
"""
import sqlite3
import warnings
import numpy as np
import pandas as pd
import yfinance as yf

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score

# Deep Learning via TensorFlow/Keras
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

warnings.filterwarnings("ignore")
tf.get_logger().setLevel('ERROR')

# CONFIGURAÇÕES E PARÂMETROS
# =============================================================================
TICKERS = sorted([
    "AAPL", "ABBV",  "ABT",   "ACN",  "ADBE", "AMAT", "AMD",  "AMGN", "AMT",   "AMZN", 
    "AVGO", "AXP",   "BA",    "BAC",  "BK",   "BKNG", "BLK",  "BMY",  "BRK-B", "C", 
    "CAT",  "CL",    "CMCSA", "COF",  "COP",  "COST", "CRM",  "CSCO", "CVS",   "CVX", 
    "DE",   "DHR",   "DIS",   "DUK",  "EMR",  "FDX",  "GD",   "GE",   "GILD",  "GM", 
    "GOOG", "GOOGL", "GS",    "HD",   "HON",  "IBM",  "INTC", "INTU", "ISRG",  "JNJ", 
    "JPM",  "KO",    "LIN",   "LLY",  "LMT",  "LOW",  "LRCX", "MA",   "MCD",   "MDLZ", 
    "MDT",  "META",  "MMM",   "MO",   "MRK",  "MS",   "MSFT", "NEE",  "NFLX",  "NKE", 
    "NVDA", "ORCL",  "OXY",   "PANW", "PEP",  "PFE",  "PG",   "PM",   "QCOM",  "RTX", 
    "SBUX", "SCHW",  "SO",    "SPG",  "SYK",  "T",    "TGT",  "TMO",  "TMUS",  "TSLA", 
    "TXN",  "UNH",   "UNP",   "UPS",  "USB",  "V",    "VZ",   "WFC",  "WMT",   "XOM"
])

MARKET_TICKERS        = ["SPY", "^VIX"]
START_DATE            = "2022-01-01"
END_DATE              = "2026-04-30"
VOLATILITY_PERCENTILE = 0.90
HORIZON               = 5

# REGRAS DE OURO (LSTM - CLASSIFICAÇÃO)
VIX_FILTRO = 20
PROB_THRESHOLD = 0.65 # Confiança exigida da LSTM
LOOKBACK_DAYS = 10    # Quantidade de dias no passado que a LSTM analisará para cada previsão

STEP_DIAS       = 21
MIN_TREINO_DIAS = 252

# COLETA DE DADOS
# =============================================================================
print("Baixando dados do Yahoo Finance...")
raw_data = yf.download(TICKERS, start=START_DATE, end=END_DATE, group_by="ticker", auto_adjust=False, actions=False, progress=False, threads=True)
raw_ctx  = yf.download(MARKET_TICKERS, start=START_DATE, end=END_DATE, group_by="ticker", auto_adjust=False, actions=False, progress=False, threads=True)

frames = [raw_data[t].assign(Ticker=t).reset_index() for t in TICKERS if t in raw_data.columns.get_level_values(0)]
df_tratado = pd.concat(frames, ignore_index=True)
if "Adj Close" not in df_tratado.columns: df_tratado["Adj Close"] = df_tratado["Close"]

df_spy = raw_ctx["SPY"].copy().reset_index() if "SPY" in raw_ctx.columns.get_level_values(0) else pd.DataFrame()
df_vix = raw_ctx["^VIX"].copy().reset_index() if "^VIX" in raw_ctx.columns.get_level_values(0) else pd.DataFrame()
if "Adj Close" not in df_spy.columns: df_spy["Adj Close"] = df_spy["Close"]
if "Adj Close" not in df_vix.columns: df_vix["Adj Close"] = df_vix["Close"]
df_spy.set_index("Date", inplace=True)
df_vix.set_index("Date", inplace=True)

# FILTRO DE VOLATILIDADE
# =============================================================================
print("Filtrando ações muito voláteis (Outliers)...")
df_tratado["Retorno_1d"]     = df_tratado.groupby("Ticker")["Adj Close"].pct_change()
corte_vol  = np.sort(df_tratado["Date"].unique())[MIN_TREINO_DIAS]
vol_treino = df_tratado[df_tratado["Date"] <= corte_vol].groupby("Ticker")["Retorno_1d"].std().dropna()
tick_rem   = vol_treino[vol_treino > vol_treino.quantile(VOLATILITY_PERCENTILE)].index.tolist()
if tick_rem: 
    print(f" -> {len(tick_rem)} Tickers outliers removidos: {', '.join(tick_rem)}")
df_tratado = df_tratado[~df_tratado["Ticker"].isin(tick_rem)].copy()

# FEATURES E INTERAÇÕES
# =============================================================================
print("Montando indicadores e features...")
df_tratado = df_tratado.sort_values(["Ticker", "Date"]).reset_index(drop=True)

g    = df_tratado.groupby("Ticker")["Adj Close"]
ma5  = g.transform(lambda x: x.shift(1).rolling(5).mean())
ma20 = g.transform(lambda x: x.shift(1).rolling(20).mean())
ma50 = g.transform(lambda x: x.shift(1).rolling(50).mean())
df_tratado["MA_5_vs_20"]  = ma5  / ma20.replace(0, np.nan) - 1
df_tratado["MA_20_vs_50"] = ma20 / ma50.replace(0, np.nan) - 1

for n in [5, 20]:
    df_tratado[f"Retorno_{n}d"] = g.transform(lambda x, n=n: x.pct_change(n).shift(1))
for n in [20, 60]:
    df_tratado[f"Vol_{n}d"] = g.transform(lambda x, n=n: x.pct_change().shift(1).rolling(n).std())

def calcular_rsi(series, period=14):
    delta = series.diff()
    gain  = delta.clip(lower=0).rolling(period).mean()
    loss  = (-delta.clip(upper=0)).rolling(period).mean()
    rs    = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

df_tratado["RSI_14"] = g.transform(lambda x: calcular_rsi(x.shift(1)))

rm  = g.transform(lambda x: x.shift(1).rolling(20).mean())
rst = g.transform(lambda x: x.shift(1).rolling(20).std())
df_tratado["BB_pos"] = (df_tratado["Adj Close"].shift(1) - rm) / (2 * rst + 1e-9)

vm = df_tratado.groupby("Ticker")["Volume"].transform(lambda x: x.shift(1).rolling(20).mean())
df_tratado["Vol_relativo"] = df_tratado["Volume"].shift(1) / (vm + 1e-9)
df_tratado["Dist_Max_52w"] = g.transform(lambda x: x / x.shift(1).rolling(252).max() - 1)

ac = df_spy["Adj Close"].shift(1)
vx = df_vix["Adj Close"].shift(1)
ctx = pd.concat([
    ac.pct_change(5).rename("SPY_Ret_5d"),
    ac.pct_change(20).rename("SPY_Ret_20d"),
    (ac / ac.rolling(20).mean() - 1).rename("SPY_MA20_pos"),
    ac.pct_change().rolling(20).std().rename("SPY_Vol20d"),
    vx.rename("VIX"),
    vx.pct_change(5).rename("VIX_Chg_5d"),
    (vx / vx.rolling(20).mean() - 1).rename("VIX_vs_MA20"),
], axis=1).reset_index()
ctx.columns = ["Date"] + list(ctx.columns[1:])
df_tratado = df_tratado.merge(ctx, on="Date", how="left")

df_tratado["VIX_x_Ret20d"]    = df_tratado["VIX"] * df_tratado["Retorno_20d"]
df_tratado["SPYVol_x_Vol20d"] = df_tratado["SPY_Vol20d"] * df_tratado["Vol_20d"]

FEATURES = [
    "MA_5_vs_20",  "MA_20_vs_50",  "Retorno_5d",      "Retorno_20d",  "Vol_20d",
    "Vol_60d",     "RSI_14",       "BB_pos",          "Vol_relativo", "Dist_Max_52w",
    "SPY_Ret_5d",  "SPY_Ret_20d",  "SPY_MA20_pos",    "VIX",          "VIX_Chg_5d",
    "VIX_vs_MA20", "VIX_x_Ret20d", "SPYVol_x_Vol20d"
]

# ALVO BINÁRIO DE CLASSIFICAÇÃO (1 = Subiu, 0 = Caiu/Estável)
col_retorno_real = f"Retorno_Real_D{HORIZON}"
df_tratado[col_retorno_real] = df_tratado.groupby("Ticker")["Adj Close"].transform(
    lambda x: (x.shift(-HORIZON) / x) - 1
)
col_target = "Target_Alta"
# Um pequeno buffer (0.005) pode ser usado para evitar classificar estabilidade (ruído) como alta
df_tratado[col_target] = np.where(df_tratado[col_retorno_real] > 0.0, 1, 0) 

dm_gs = df_tratado.dropna(subset=FEATURES + [col_target, col_retorno_real, "VIX"]).copy()

# =============================================================================
# PRÉ-PROCESSAMENTO 3D PARA LSTM (CRIANDO SEQUÊNCIAS)
# =============================================================================
print(f"Gerando sequências 3D temporais ({LOOKBACK_DAYS} dias de memória) para LSTM...")
dm_gs = dm_gs.sort_values(["Ticker", "Date"])

X_seq, y_seq, ret_seq, date_seq, vix_seq = [], [], [], [], []

for ticker, group in dm_gs.groupby("Ticker"):
    X_v = group[FEATURES].values
    y_v = group[col_target].values
    r_v = group[col_retorno_real].values
    d_v = group["Date"].values
    v_v = group["VIX"].values
    
    # Desliza a janela de tempo criando blocos de dados
    for i in range(len(group) - LOOKBACK_DAYS):
        X_seq.append(X_v[i : i + LOOKBACK_DAYS])
        y_seq.append(y_v[i + LOOKBACK_DAYS])
        ret_seq.append(r_v[i + LOOKBACK_DAYS])
        date_seq.append(d_v[i + LOOKBACK_DAYS])
        vix_seq.append(v_v[i + LOOKBACK_DAYS])
        
X_seq = np.array(X_seq)
y_seq = np.array(y_seq)
ret_seq = np.array(ret_seq)
date_seq = np.array(date_seq)
vix_seq = np.array(vix_seq)

# =============================================================================
# CONSTRUTOR DO MODELO LSTM
# =============================================================================
def build_lstm_model(input_shape):
    tf.keras.backend.clear_session()
    model = Sequential([
        LSTM(32, return_sequences=False, input_shape=input_shape),
        Dropout(0.2), # Regularização previne overfitting
        Dense(16, activation='relu'),
        Dense(1, activation='sigmoid') # Função Sigmoid entrega probabilidade entre 0 e 1
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), 
                  loss='binary_crossentropy', 
                  metrics=['AUC', 'accuracy'])
    return model

# =============================================================================
# WALK-FORWARD EXPANSIVO + EMBARGO
# =============================================================================
resultados = {"y_true": [], "y_pred_class": [], "y_pred_prob": [], "vix_oos": [], "ret_real": []}

datas_unicas = np.sort(np.unique(date_seq))
n_datas      = len(datas_unicas)
cursor = MIN_TREINO_DIAS

print("Rodando Walk-Forward Expansivo com Embargo (TensorFlow LSTM)...")
while cursor < n_datas:
    limite_treino = cursor - HORIZON
    if limite_treino <= 0:
        cursor += STEP_DIAS
        continue

    datas_tr = datas_unicas[0:limite_treino]
    datas_te = datas_unicas[cursor:cursor + STEP_DIAS]
    
    if len(datas_tr) < MIN_TREINO_DIAS or len(datas_te) == 0:
        cursor += STEP_DIAS
        continue

    # Máscaras de tempo baseadas no array de datas da sequência
    mask_tr = np.isin(date_seq, datas_tr)
    mask_te = np.isin(date_seq, datas_te)
    
    X_tr_wf, y_tr_wf = X_seq[mask_tr], y_seq[mask_tr]
    X_te_wf, y_te_wf = X_seq[mask_te], y_seq[mask_te]
    ret_te_wf        = ret_seq[mask_te]
    vix_te_wf        = vix_seq[mask_te]
    
    if len(X_tr_wf) < 100 or len(X_te_wf) == 0:
        cursor += STEP_DIAS
        continue

    print(f" -> Treino até {str(datas_tr[-1])[:10]} | Teste {str(datas_te[0])[:10]} até {str(datas_te[-1])[:10]} ({len(X_te_wf)} amostras)")

    # 1. Escalonamento de dados 3D
    # Precisamos achatar de (Amostras, Tempo, Features) para (Amostras*Tempo, Features)
    scaler = StandardScaler()
    X_tr_flat = X_tr_wf.reshape(-1, X_tr_wf.shape[-1])
    scaler.fit(X_tr_flat)
    
    # Aplica escala e volta para 3D
    X_tr_scaled = scaler.transform(X_tr_flat).reshape(X_tr_wf.shape)
    X_te_scaled = scaler.transform(X_te_wf.reshape(-1, X_te_wf.shape[-1])).reshape(X_te_wf.shape)

    # 2. Divisão de Validação para Early Stopping (últimos 10% do treino temporal)
    val_size = int(len(X_tr_scaled) * 0.1)
    X_t, y_t = X_tr_scaled[:-val_size], y_tr_wf[:-val_size]
    X_v, y_v = X_tr_scaled[-val_size:], y_tr_wf[-val_size:]

    # 3. Treinar Modelo LSTM
    input_shape = (X_tr_scaled.shape[1], X_tr_scaled.shape[2])
    model = build_lstm_model(input_shape)
    early_stop = EarlyStopping(monitor='val_loss', patience=4, restore_best_weights=True)
    
    model.fit(X_t, y_t, 
              validation_data=(X_v, y_v), 
              epochs=30, 
              batch_size=64, 
              callbacks=[early_stop], 
              verbose=0) # Altere para 1 se quiser ver o progresso das épocas
    
    # 4. Predições
    y_pred_prob = model.predict(X_te_scaled, verbose=0).flatten()
    y_pred_class = (y_pred_prob >= 0.5).astype(int)
    
    resultados["y_true"].extend(y_te_wf.tolist())
    resultados["y_pred_class"].extend(y_pred_class.tolist())
    resultados["y_pred_prob"].extend(y_pred_prob.tolist())
    resultados["vix_oos"].extend(vix_te_wf.tolist())
    resultados["ret_real"].extend(ret_te_wf.tolist())
        
    cursor += STEP_DIAS

# MÉTRICAS + ESTRATÉGIA OURO (LSTM)
# =============================================================================
y_true       = np.array(resultados["y_true"], dtype=int)
y_pred_class = np.array(resultados["y_pred_class"], dtype=int)
y_pred_prob  = np.array(resultados["y_pred_prob"], dtype=float)
ret_real     = np.array(resultados["ret_real"], dtype=float)
vix          = np.array(resultados["vix_oos"], dtype=float)

acc = accuracy_score(y_true, y_pred_class)
auc = roc_auc_score(y_true, y_pred_prob)

print("\n=======================================================")
print("openModelo: Redes Neurais Recorrentes (LSTM)")
print(f" ➜ Acurácia Geral (Limiar de 50%): {acc*100:.2f}% | AUC ROC: {auc:.4f}")

# Estratégia Ouro baseada na Alta Confiança da LSTM
mask_operacoes = (y_pred_prob >= PROB_THRESHOLD) & (vix >= VIX_FILTRO) & ~np.isnan(vix)

if mask_operacoes.sum() > 0:
    ret_op             = ret_real[mask_operacoes]
    n_ops              = int(mask_operacoes.sum())
    
    acertos_estrategia = (ret_op > 0).sum()
    acerto_filtrado    = (acertos_estrategia / n_ops) * 100
    ret_medio_filtrado = float(np.mean(ret_op) * 100)
    pct_ops            = round(100 * n_ops / len(y_pred_class), 1)

    print(f"\n ➜ RESULTADO DA ESTRATÉGIA (OURO LSTM) [Filtro VIX ≥ {VIX_FILTRO} | Confiança ≥ {PROB_THRESHOLD*100:.1f}%]:")
    print(f"    > Acerto Direcional Filtrado : {acerto_filtrado:.2f}%")
    print(f"    > Retorno Médio por Operação : {ret_medio_filtrado:+.3f}%")
    print(f"    > Total de Operações         : {n_ops:,} ({pct_ops}% das janelas avaliadas)")
else:
    print(f"\n ➜ RESULTADO DA ESTRATÉGIA: A LSTM não encontrou nenhuma oportunidade com confiança >= {PROB_THRESHOLD*100:.1f}% nestas condições de VIX.")

print("=======================================================")