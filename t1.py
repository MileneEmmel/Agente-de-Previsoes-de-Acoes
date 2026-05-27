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

START_DATE = "2023-01-01"
END_DATE   = "2026-04-30"
HORIZON    = 5
VOLATILITY_PERCENTILE = 0.90
MIN_TREINO_DIAS = 252

# COLETA DE DADOS
# =============================================================================
print("Baixando dados do Yahoo Finance...")
raw_data = yf.download(TICKERS, start=START_DATE, end=END_DATE, group_by="ticker", auto_adjust=False, actions=False, progress=False, threads=True)

frames = [raw_data[t].assign(Ticker=t).reset_index() for t in TICKERS if t in raw_data.columns.get_level_values(0)]
df_bruto = pd.concat(frames, ignore_index=True)
df_bruto.rename(columns={"Adj Close": "Adj_Close"}, inplace=True)

conexao = sqlite3.connect("historico_acoes_t1.db")

print("Salvando dados brutos originais na tabela 'historico_coletado'...")
df_bruto_salvar = df_bruto.copy()
df_bruto_salvar["Date"] = df_bruto_salvar["Date"].dt.strftime("%Y-%m-%d")
df_bruto_salvar.to_sql("historico_coletado", conexao, if_exists="replace", index=False)

#  MAPEAMENTO E FEATURES
# =============================================================================
print("Criando features...")
df_tratado = df_bruto.sort_values(["Ticker", "Date"]).reset_index(drop=True)

# Mapas de IDs
df_mapa_datas = pd.DataFrame({"Date": sorted(df_tratado["Date"].unique())})
df_mapa_datas["Date_ID"] = range(1, len(df_mapa_datas) + 1)
df_mapa_datas_salvar = df_mapa_datas.copy()
df_mapa_datas_salvar["Date"] = df_mapa_datas_salvar["Date"].dt.strftime("%Y-%m-%d")
df_mapa_datas_salvar.to_sql("mapa_datas", conexao, if_exists="replace", index=False)

df_mapa_tickers = pd.DataFrame({"Ticker": sorted(df_tratado["Ticker"].unique())})
df_mapa_tickers["Ticker_ID"] = range(1, len(df_mapa_tickers) + 1)
df_mapa_tickers.to_sql("mapa_tickers", conexao, if_exists="replace", index=False)

# Retorno_1d (padrão)
df_tratado["Retorno_1d"] = df_tratado.groupby("Ticker")["Adj_Close"].pct_change()

FEATURES = ["Vol_High_Low", "Vol_Open_Close"]

df_tratado["Vol_High_Low"]   = (df_tratado["High"] - df_tratado["Low"]) / df_tratado["Low"].replace(0, np.nan)
df_tratado["Vol_Open_Close"] = (df_tratado["Close"] - df_tratado["Open"]) / df_tratado["Open"].replace(0, np.nan)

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
tick_rem   = vol_treino[vol_treino > vol_treino.quantile(VOLATILITY_PERCENTILE)].index.tolist()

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


df_model = df_tratado.dropna(subset=FEATURES + [col_target]).copy()
X_all = df_model[FEATURES].values
y_all = df_model[col_target].values
d_all = df_model["Date"].values

# Hold-out 80/20
datas_unicas = np.sort(np.unique(d_all))
limite_split_idx = int(len(datas_unicas) * 0.80)
data_corte_temporal = datas_unicas[limite_split_idx]

mask_train = d_all <= data_corte_temporal
mask_test  = d_all > data_corte_temporal

X_tr, y_tr = X_all[mask_train], y_all[mask_train]
X_te, y_te = X_all[mask_test],   y_all[mask_test]

print(f"\nIniciando treinamento (Divisão 80/20).")
print(f"Data de corte: {data_corte_temporal}")
print(f"Amostras Treino: {len(X_tr)} | Amostras Teste: {len(X_te)}\n")

# MODELOS
# =============================================================================
modelos = {
    "Regressão Linear": LinearRegression(),
    "Regressão Lasso":  Lasso(alpha=0.001, max_iter=5000),
    "Regressão Ridge":  Ridge(alpha=1.0),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42, n_estimators=100, max_depth=3),
}

resultados_globais = {nome: {"y_true": [], "y_pred": []} for nome in modelos}

# Guarda informações de contexto para a tabela de comparação de preços
df_contexto_teste = df_model[mask_test][["Date", "Ticker", "Adj_Close", col_target]].copy()

for nome, algoritmo in modelos.items():
    pipeline = Pipeline([("scaler", StandardScaler()), ("model", algoritmo)])
    pipeline.fit(X_tr, y_tr)
    y_pred = pipeline.predict(X_te)
    resultados_globais[nome]["y_true"].extend(y_te)
    resultados_globais[nome]["y_pred"].extend(y_pred)

# MÉTRICAS
# =============================================================================
def media_segura(mask, arr):
    return float(np.mean(arr[mask])) if np.any(mask) else 0.0

print("\n" + "="*80)
print("MÉTRICAS DETALHADAS POR MODELO")
print("="*80)

lista_resumo = []
lista_comparacao = []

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

    # Constrói o DataFrame de comparação de preços convertidos
    df_comp_mod = df_contexto_teste.copy()
    df_comp_mod["Modelo"] = nome
    df_comp_mod["Retorno_Predito"] = y_pred
    df_comp_mod["Preco_Projetado"] = df_comp_mod["Adj_Close"] * (1 + df_comp_mod["Retorno_Predito"])
    df_comp_mod["Preco_Real_D5"] = df_comp_mod["Adj_Close"] * (1 + df_comp_mod[col_target])
    lista_comparacao.append(df_comp_mod)

# BANCO DE DADOS
# =============================================================================
df_resumo = pd.DataFrame(lista_resumo)
df_resumo.to_sql("resumo_resultados", conexao, if_exists="replace", index=False)

print("Salvando tabela de comparação de preços 'saida_comparacao'...")
df_saida_comparacao = pd.concat(lista_comparacao, ignore_index=True)
df_saida_comparacao["Date"] = df_saida_comparacao["Date"].dt.strftime("%Y-%m-%d")
colunas_ordenadas = ["Date", "Ticker", "Modelo", "Adj_Close", "Retorno_Predito", "Preco_Projetado", col_target, "Preco_Real_D5"]
df_saida_comparacao[colunas_ordenadas].to_sql("saida_comparacao", conexao, if_exists="replace", index=False)

conexao.close()
print("\nProcesso concluído com sucesso! Banco 'historico_acoes_t1.db' gerado.")