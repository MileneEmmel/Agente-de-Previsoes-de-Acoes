import sqlite3
import warnings
import numpy as np
import pandas as pd
import yfinance as yf

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Lasso, Ridge
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, precision_score

warnings.filterwarnings("ignore")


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

START_DATE = "2022-01-01"
END_DATE   = "2026-04-30"
HORIZON    = 5
VOLATILITY_PERCENTILE = 0.90
MIN_TREINO_DIAS = 252
STEP_DIAS       = 21
EMBARGO_DIAS    = HORIZON


# COLETA DE DADOS
# =============================================================================
print("Baixando dados do Yahoo Finance...")
raw_data = yf.download(TICKERS, start=START_DATE, end=END_DATE, group_by="ticker", auto_adjust=False, actions=False, progress=False, threads=True)
raw_ctx  = yf.download(["SPY", "^VIX"], start=START_DATE, end=END_DATE, group_by="ticker", auto_adjust=False, actions=False, progress=False, threads=True)

frames = [raw_data[t].assign(Ticker=t).reset_index() for t in TICKERS if t in raw_data.columns.get_level_values(0)]

df_bruto = pd.concat(frames, ignore_index=True)
df_bruto.rename(columns={"Adj Close": "Adj_Close"}, inplace=True)

df_spy = raw_ctx["SPY"].copy().reset_index().rename(columns={"Adj Close": "SPY_Adj_Close"})
df_vix = raw_ctx["^VIX"].copy().reset_index().rename(columns={"Adj Close": "VIX_Adj_Close"})

conexao = sqlite3.connect("historico_acoes_t2.db")

print("Salvando dados brutos originais na tabela 'historico_coletado'...")
df_bruto_salvar         = df_bruto.copy()
df_bruto_salvar["Date"] = df_bruto_salvar["Date"].dt.strftime("%Y-%m-%d")
df_bruto_salvar.to_sql("historico_coletado", conexao, if_exists="replace", index=False)


# MAPEAMENTO DE IDS E TRATAMENTO DE DADOS
# =============================================================================
print("Criando tabelas dimensão relacionais...")
df_bruto = df_bruto.sort_values(["Ticker", "Date"]).reset_index(drop=True)

df_dim_ticker = pd.DataFrame({"Ticker": sorted(df_bruto["Ticker"].unique())})
df_dim_ticker["Ticker_ID"] = range(1, len(df_dim_ticker) + 1)
df_dim_ticker.to_sql("mapa_tickers", conexao, if_exists="replace", index=False)

df_dim_data                = pd.DataFrame({"Date": sorted(df_bruto["Date"].unique())})
df_dim_data["Date_ID"]     = range(1, len(df_dim_data) + 1)
df_dim_data_salvar         = df_dim_data.copy()
df_dim_data_salvar["Date"] = df_dim_data_salvar["Date"].dt.strftime("%Y-%m-%d")
df_dim_data_salvar.to_sql("mapa_datas", conexao, if_exists="replace", index=False)

df_tratado = df_bruto.merge(df_dim_ticker, on="Ticker", how="left")
df_tratado = df_tratado.merge(df_dim_data, on="Date", how="left")


# FEATURES AVANÇADAS
# =============================================================================
print("Montando features técnicas...")

df_tratado["Retorno_1d"] = df_tratado.groupby("Ticker")["Adj_Close"].pct_change()

# Macro
df_spy["SPY_Ret_5d"]   = df_spy["SPY_Adj_Close"].shift(1).pct_change(5)
df_spy["SPY_Ret_20d"]  = df_spy["SPY_Adj_Close"].shift(1).pct_change(20)
df_spy["SPY_MA20_pos"] = (df_spy["SPY_Adj_Close"].shift(1) - df_spy["SPY_Adj_Close"].shift(1).rolling(20).mean()) / df_spy["SPY_Adj_Close"].shift(1).rolling(20).mean().replace(0, np.nan)
df_spy["SPY_Vol20d"]   = df_spy["SPY_Adj_Close"].pct_change().shift(1).rolling(20).std()

df_vix["VIX"]         = df_vix["VIX_Adj_Close"].shift(1)
df_vix["VIX_Chg_5d"]  = df_vix["VIX"].pct_change(5)
df_vix["VIX_vs_MA20"] = df_vix["VIX"] / df_vix["VIX"].rolling(20).mean().replace(0, np.nan)

df_macro = df_spy[["Date", "SPY_Ret_5d", "SPY_Ret_20d", "SPY_MA20_pos", "SPY_Vol20d"]].merge(
    df_vix[["Date", "VIX", "VIX_Chg_5d", "VIX_vs_MA20"]], on="Date", how="left"
)

# Features por ticker
g = df_tratado.groupby("Ticker")["Adj_Close"]

df_tratado["MA_5"]  = g.transform(lambda x: x.shift(1).rolling(5).mean())
df_tratado["MA_20"] = g.transform(lambda x: x.shift(1).rolling(20).mean())
df_tratado["MA_50"] = g.transform(lambda x: x.shift(1).rolling(50).mean())

df_tratado["MA_5_vs_20"]  = (df_tratado["MA_5"] - df_tratado["MA_20"]) / df_tratado["MA_20"].replace(0, np.nan)
df_tratado["MA_20_vs_50"] = (df_tratado["MA_20"] - df_tratado["MA_50"]) / df_tratado["MA_50"].replace(0, np.nan)

df_tratado["Retorno_5d"]  = g.transform(lambda x: x.shift(1).pct_change(5))
df_tratado["Retorno_20d"] = g.transform(lambda x: x.shift(1).pct_change(20))

df_tratado["Vol_20d"] = g.transform(lambda x: x.pct_change().shift(1).rolling(20).std())
df_tratado["Vol_60d"] = g.transform(lambda x: x.pct_change().shift(1).rolling(60).std())

def calc_rsi(series, p=14):
    s = series.shift(1)
    d = s.diff()
    g = d.where(d > 0, 0.0).rolling(p).mean()
    l = -d.where(d < 0, 0.0).rolling(p).mean()
    return 100 - (100 / (1 + g / l.replace(0, np.nan)))

df_tratado["RSI_14"] = df_tratado.groupby("Ticker")["Adj_Close"].transform(calc_rsi)

df_tratado = df_tratado.merge(df_macro, on="Date", how="left")

df_tratado["VIX_x_Ret20d"]    = df_tratado["VIX"] * df_tratado.get("Retorno_20d", 0)
df_tratado["SPYVol_x_Vol20d"] = df_tratado["SPY_Vol20d"] * df_tratado["Vol_20d"]


rm  = g.transform(lambda x: x.shift(1).rolling(20).mean())
rst = g.transform(lambda x: x.shift(1).rolling(20).std())
df_tratado["BB_pos"] = (df_tratado["Adj_Close"].shift(1) - rm) / (2 * rst + 1e-9)

vm = df_tratado.groupby("Ticker")["Volume"].transform(lambda x: x.shift(1).rolling(20).mean())
df_tratado["Vol_relativo"] = df_tratado["Volume"].shift(1) / (vm + 1e-9)
df_tratado["Dist_Max_52w"] = g.transform(lambda x: x / x.shift(1).rolling(252).max() - 1)

FEATURES = [
    "MA_5_vs_20", "MA_20_vs_50", "Retorno_5d", "Retorno_20d", "Vol_20d", "Vol_60d",
    "RSI_14", "BB_pos", "Vol_relativo", "Dist_Max_52w",
    "SPY_Ret_5d", "SPY_Ret_20d", "SPY_MA20_pos", "VIX", "VIX_Chg_5d",
    "VIX_vs_MA20", "VIX_x_Ret20d", "SPYVol_x_Vol20d"
]

# Target
col_target = f"Retorno_D{HORIZON}"
df_tratado[col_target] = df_tratado.groupby("Ticker")["Adj_Close"].transform(
    lambda x: (x.shift(-HORIZON) / x) - 1
)


# FILTRO DE VOLATILIDADE
# =============================================================================
print("Filtrando ações muito voláteis (Outliers)...")
corte_vol  = np.sort(df_tratado["Date"].unique())[MIN_TREINO_DIAS]
vol_treino = df_tratado[df_tratado["Date"] <= corte_vol].groupby("Ticker")["Retorno_1d"].std().dropna()

tick_rem = vol_treino[vol_treino > vol_treino.quantile(VOLATILITY_PERCENTILE)].index.tolist()

if tick_rem:
    print(f" -> {len(tick_rem)} Tickers outliers removidos: {', '.join(tick_rem)}")
    df_removidos = df_tratado[df_tratado["Ticker"].isin(tick_rem)].copy()
    df_removidos["Date"] = df_removidos["Date"].dt.strftime("%Y-%m-%d")
    df_removidos.to_sql("tickers_removidos", conexao, if_exists="replace", index=False)
    df_tratado = df_tratado[~df_tratado["Ticker"].isin(tick_rem)].copy()
else:
    pd.DataFrame(columns=df_tratado.columns).to_sql("tickers_removidos", conexao, if_exists="replace", index=False)


print("Salvando dados tratados e saídas...")
df_dados_tratados = df_tratado[["Date", "Ticker"] + FEATURES].copy()
df_dados_tratados["Date"] = df_dados_tratados["Date"].dt.strftime("%Y-%m-%d")
df_dados_tratados.to_sql("dados_tratados", conexao, if_exists="replace", index=False)

df_saida = df_tratado[["Date", "Ticker"] + FEATURES + [col_target]].copy()
df_saida["Date"] = df_saida["Date"].dt.strftime("%Y-%m-%d")
df_saida.to_sql("saida", conexao, if_exists="replace", index=False)


# WALK-FORWARD EXPANSIVO + EMBARGO
# =============================================================================
print("Rodando Walk-Forward Expansivo com Embargo...")

df_model = df_tratado.dropna(subset=FEATURES + [col_target]).copy()
X_all = df_model[FEATURES].values
y_all = df_model[col_target].values
d_all = df_model["Date"].values

datas_unicas = np.sort(np.unique(d_all))
n_datas = len(datas_unicas)

modelos = {
    "Regressão Linear" : LinearRegression(),
    "Regressão Lasso"  : Lasso(alpha=0.001, max_iter=5000),
    "Regressão Ridge"  : Ridge(alpha=1.0),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42, n_estimators=100, max_depth=3),
}

resultados_globais = {nome: {"y_true": [], "y_pred": []} for nome in modelos}

# Estrutura auxiliar para mapear as previsões de teste do Walk-Forward de volta às linhas do dataframe original
df_comparacao_dados = []

cursor = MIN_TREINO_DIAS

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

    mask_tr = np.isin(d_all, datas_tr)
    mask_te = np.isin(d_all, datas_te)

    X_tr, y_tr = X_all[mask_tr], y_all[mask_tr]
    X_te, y_te = X_all[mask_te], y_all[mask_te]

    if len(X_tr) < 100 or len(X_te) == 0:
        cursor += STEP_DIAS
        continue

    print(f" -> Treino até {datas_tr[-1]} | Teste {datas_te[0]} até {datas_te[-1]} ({len(X_te)} amostras)")

    df_segmento_teste = df_model[mask_te][["Date", "Ticker", "Adj_Close", col_target]].copy()

    for nome, algoritmo in modelos.items():
        pipeline = Pipeline([("scaler", StandardScaler()), ("model", algoritmo)])
        pipeline.fit(X_tr, y_tr)
        y_pred = pipeline.predict(X_te)
        
        resultados_globais[nome]["y_true"].extend(y_te)
        resultados_globais[nome]["y_pred"].extend(y_pred)
        
        df_segmento_mod = df_segmento_teste.copy()
        df_segmento_mod["Modelo"] = nome
        df_segmento_mod["Retorno_Predito"] = y_pred
        df_comparacao_dados.append(df_segmento_mod)
        
    cursor += STEP_DIAS


# MÉTRICAS
# =============================================================================
def media_segura(mask, arr):
    return float(np.mean(arr[mask])) if np.any(mask) else 0.0

print("\n" + "="*80)
print("MÉTRICAS DETALHADAS POR MODELO")
print("="*80)

lista_resumo = []

for nome in modelos:
    y_real = np.array(resultados_globais[nome]["y_true"], dtype=float)
    y_pred = np.array(resultados_globais[nome]["y_pred"], dtype=float)

    y_real_pp = y_real * 100
    y_pred_pp = y_pred * 100
    
    rmse = float(np.sqrt(mean_squared_error(y_real_pp, y_pred_pp)))
    mae  = float(mean_absolute_error(y_real_pp, y_pred_pp))
    r2   = float(r2_score(y_real, y_pred))

    dr = np.sign(y_real)
    dp = np.sign(y_pred)

    mask_acertou       = (dr == dp)
    mask_errou         = ~mask_acertou
    mask_acertou_cima  = mask_acertou & (dr ==  1)
    mask_acertou_baixo = mask_acertou & (dr == -1)
    mask_errou_cima    = mask_errou   & (dp ==  1)
    mask_errou_baixo   = mask_errou   & (dp == -1)

    taxa_acerto_geral = float(mask_acertou.mean() * 100)
    precisao_alta     = float(precision_score(dr == 1, dp == 1, zero_division=0) * 100)

    print(f"\nModelo: {nome}")
    print(f" ➜ RMSE: {rmse:.2f} pp | MAE: {mae:.2f} pp | R²: {r2:.4f}")
    print(f" ➜ Acerto na Direção (Total {len(y_real):,} Ops): {taxa_acerto_geral:.2f}%")
    print(f" ➜ Precisão de Alta (Sinal de Compra): {precisao_alta:.2f}%")
    print(f" ➜ Erro médio (Em Acertos): {media_segura(mask_acertou, np.abs(y_real_pp - y_pred_pp)):.2f} pp | Erro médio (Em Erros): {media_segura(mask_errou, np.abs(y_real_pp - y_pred_pp)):.2f} pp")
    print(f"    > Erro médio ao acertar direção para CIMA:  {media_segura(mask_acertou_cima,  np.abs(y_real_pp - y_pred_pp)):.2f} pp")
    print(f"    > Erro médio ao acertar direção para BAIXO: {media_segura(mask_acertou_baixo, np.abs(y_real_pp - y_pred_pp)):.2f} pp")
    print(f"    > Erro médio no Falso Positivo (Previu Cima, foi Baixo): {media_segura(mask_errou_cima,  np.abs(y_real_pp - y_pred_pp)):.2f} pp")
    print(f"    > Erro médio no Falso Negativo (Previu Baixo, foi Cima): {media_segura(mask_errou_baixo, np.abs(y_real_pp - y_pred_pp)):.2f} pp")

    lista_resumo.append({
        "Modelo": nome,
        "RMSE": round(rmse, 2),
        "MAE": round(mae, 2),
        "R2": round(r2, 4),
        "Acerto_Direcao_Pct": round(taxa_acerto_geral, 2),
        "Precisao_Alta_Pct": round(precisao_alta, 2)
    })

df_resumo = pd.DataFrame(lista_resumo)
df_resumo.to_sql("resumo_resultados", conexao, if_exists="replace", index=False)

if df_comparacao_dados:
    print("Salvando tabela de comparação de preços 'saida_comparacao'...")
    df_saida_comparacao = pd.concat(df_comparacao_dados, ignore_index=True)
    df_saida_comparacao["Preco_Projetado"] = df_saida_comparacao["Adj_Close"] * (1 + df_saida_comparacao["Retorno_Predito"])
    df_saida_comparacao["Preco_Real_D5"] = df_saida_comparacao["Adj_Close"] * (1 + df_saida_comparacao[col_target])
    df_saida_comparacao["Date"] = df_saida_comparacao["Date"].dt.strftime("%Y-%m-%d")
    colunas_ordenadas = ["Date", "Ticker", "Modelo", "Adj_Close", "Retorno_Predito", "Preco_Projetado", col_target, "Preco_Real_D5"]
    df_saida_comparacao[colunas_ordenadas].to_sql("saida_comparacao", conexao, if_exists="replace", index=False)

conexao.close()
print("\nProcesso concluído com sucesso! Banco 'historico_acoes_t2.db' gerado.")