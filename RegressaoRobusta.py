"""
PREVISÃO DE AÇÕES 
=============================================================================
Modelo     : MLP Regressor | LSTM
Validação  : Walk-forward com janela expansiva (Com Embargo D-5)
Target     : Retorno percentual
Filtros    : VIX >= 20  |  Threshold de Entrada >= 0.8%
Técnicas   : Quantile Normalization, Huber Loss, Batch Normalization
=============================================================================
"""
import os
import logging
import warnings
warnings.filterwarnings("ignore")
os.environ['TF_CPP_MIN_LOG_LEVEL']  = '3' 
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
logging.getLogger('tensorflow').setLevel(logging.FATAL)

import sqlite3
import numpy as np
import pandas as pd
import yfinance as yf

# Substituição do StandardScaler pelo QuantileTransformer
from sklearn.preprocessing import StandardScaler, QuantileTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from sklearn.neural_network import MLPRegressor
import tensorflow as tf
tf.get_logger().setLevel('ERROR')
from tensorflow.keras.models import Sequential
# TÉCNICA 3: Inserção de BatchNormalization e Regularizadores na arquitetura
from tensorflow.keras.layers import LSTM, Dense, Input, Reshape, Dropout, BatchNormalization
from tensorflow.keras.regularizers import l2
from scikeras.wrappers import KerasRegressor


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

# REGRAS DE OURO
VIX_FILTRO = 20
THRESHOLD  = 0.008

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

conexao = sqlite3.connect("historico_acoes_t4.db")

print("Salvando dados brutos originais na tabela 'historico_coletado'...")
df_bruto_salvar         = df_tratado.copy()
df_bruto_salvar["Date"] = df_bruto_salvar["Date"].dt.strftime("%Y-%m-%d")
df_bruto_salvar.to_sql("historico_coletado", conexao, if_exists="replace", index=False)


# FILTRO DE VOLATILIDADE
# =============================================================================
print("Filtrando ações muito voláteis (Outliers)...")
df_tratado["Retorno_1d"]     = df_tratado.groupby("Ticker")["Adj Close"].pct_change()
df_tratado["data_registro"]  = df_tratado["Date"].dt.strftime("%Y-%m-%d")

corte_vol  = np.sort(df_tratado["Date"].unique())[MIN_TREINO_DIAS]
vol_treino = df_tratado[df_tratado["Date"] <= corte_vol].groupby("Ticker")["Retorno_1d"].std().dropna()
tick_rem   = vol_treino[vol_treino > vol_treino.quantile(VOLATILITY_PERCENTILE)].index.tolist()

if tick_rem: 
    print(f" -> {len(tick_rem)} Tickers outliers removidos: {', '.join(tick_rem)}")
    df_removidos = df_tratado[df_tratado["Ticker"].isin(tick_rem)].copy()
    df_removidos["Date"] = df_removidos["Date"].dt.strftime("%Y-%m-%d")
    df_removidos.to_sql("tickers_removidos", conexao, if_exists="replace", index=False)
else:
    pd.DataFrame(columns=df_tratado.columns).to_sql("tickers_removidos", conexao, if_exists="replace", index=False)

df_tratado = df_tratado[~df_tratado["Ticker"].isin(tick_rem)].copy()
df_tratado.drop(columns=["Retorno_1d"], inplace=True, errors='ignore')

print("Criando tabelas dimensão relacionais...")
df_dim_ticker = pd.DataFrame({"Ticker": sorted(df_tratado["Ticker"].unique())})
df_dim_ticker["Ticker_ID"] = range(1, len(df_dim_ticker) + 1)
df_dim_ticker.to_sql("mapa_tickers", conexao, if_exists="replace", index=False)

df_dim_data            = pd.DataFrame({"Date": sorted(df_tratado["Date"].unique())})
df_dim_data["Date_ID"] = range(1, len(df_dim_data) + 1)
df_dim_data_salvar         = df_dim_data.copy()
df_dim_data_salvar["Date"] = df_dim_data_salvar["Date"].dt.strftime("%Y-%m-%d")
df_dim_data_salvar.to_sql("mapa_datas", conexao, if_exists="replace", index=False)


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

col_target = f"Retorno_D{HORIZON}"
df_tratado[col_target] = df_tratado.groupby("Ticker")["Adj Close"].transform(
    lambda x: (x.shift(-HORIZON) / x) - 1
)

print("Salvando dados tratados e saídas...")
df_dados_tratados = df_tratado[["Date", "Ticker"] + FEATURES].copy()
df_dados_tratados["Date"] = df_dados_tratados["Date"].dt.strftime("%Y-%m-%d")
df_dados_tratados.to_sql("dados_tratados", conexao, if_exists="replace", index=False)

df_saida = df_tratado[["Date", "Ticker"] + FEATURES + [col_target]].copy()
df_saida["Date"] = df_saida["Date"].dt.strftime("%Y-%m-%d")
df_saida.to_sql("saida", conexao, if_exists="replace", index=False)


# CONSTRUÇÃO DA MATRIZ + CALIBRAÇÃO (GRIDSEARCH POR MODELO)
# =============================================================================
print("Alinhando amostras e calibrando modelos...")

dm_gs = df_tratado.dropna(subset=FEATURES + [col_target]).copy()
X_gs  = dm_gs[FEATURES]
y_gs  = dm_gs[col_target]

d_gs     = dm_gs["Date"]
corte_gs = np.sort(d_gs.unique())[MIN_TREINO_DIAS]
Xtr_gs   = X_gs[d_gs <= corte_gs]
ytr_gs   = y_gs[d_gs <= corte_gs]

tscv = TimeSeriesSplit(n_splits=3)

# FUNÇÃO PARA CONSTRUIR O LSTM (Batch Norm + Regularização)
def build_lstm(meta, hidden_units=32, learning_rate=0.001, dropout_rate=0.2):
    n_features = meta["n_features_in_"]
    model = Sequential([
        Input(shape=(n_features,)),
        Reshape((1, n_features)), 
        
        BatchNormalization(), # Marca-passo para estabilizar os gradientes numéricos da Bolsa
        LSTM(hidden_units, activation='tanh', return_sequences=False),
        Dropout(dropout_rate),
        
        Dense(16, activation='relu', kernel_regularizer=l2(0.01)), # Previne super-ajuste final
        BatchNormalization(),
        Dense(1)
    ])
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    # HUBER LOSS (Ignora cisnes negros do mercado)
    model.compile(optimizer=optimizer, loss='huber') 
    return model


modelos_params = {
    "MLP Regressor": {
        "model": MLPRegressor(
            activation='relu',       # A relu ajuda os neurônios a expressarem valores maiores
            solver='adam',
            shuffle=False,
            random_state=42,
            early_stopping=False,    # Desativado para forçar o aprendizado da série até o fim
            max_iter=500             # Mais tempo para a rede convergir sem parar abruptamente
        ),
        "params": {
            "m__hidden_layer_sizes": [(32, 16), (64, 32)], # Maior capacidade cognitiva
            "m__alpha": [0.001, 0.01, 0.1]                 # Regularização em níveis normais
        }
    },
    "LSTM": {
        "model": KerasRegressor(
            model=build_lstm,
            verbose=0,
            shuffle=False,
            random_state=42
        ),
        "params": {
            "m__model__hidden_units": [16, 32],
            "m__epochs": [20, 30],
            "m__batch_size": [64, 128]
        }
    }
}

best_estimators = {}
for nome, config in modelos_params.items():
    print(f"  -> Calibrando {nome}...")
    gs = GridSearchCV(
        # QUANTILE TRANSFORMER
        Pipeline([("sc", QuantileTransformer(output_distribution='normal', random_state=42)), ("m", config["model"])]),
        param_grid=config["params"],
        cv=tscv,
        scoring="neg_mean_absolute_error",
        n_jobs=-1,
        verbose=0,
    )
    gs.fit(Xtr_gs, ytr_gs)
    best_estimators[nome] = gs.best_params_
    print(f"     Melhor params: {gs.best_params_}")


# WALK-FORWARD EXPANSIVO + EMBARGO
# =============================================================================
X_all = dm_gs[FEATURES]
y_all = dm_gs[col_target]
d_all = dm_gs["Date"]
vix_f = dm_gs["VIX"] if "VIX" in dm_gs.columns else pd.Series(np.nan, index=dm_gs.index)

modelos = {
    "MLP Regressor": Pipeline([
        ("scaler", QuantileTransformer(output_distribution='normal', random_state=42)),
        ("model", MLPRegressor(
            activation='relu',
            solver='adam',
            shuffle=False,
            random_state=42,
            early_stopping=False,
            max_iter=500,
            hidden_layer_sizes=best_estimators["MLP Regressor"]["m__hidden_layer_sizes"],
            alpha=best_estimators["MLP Regressor"]["m__alpha"]
        ))
    ]),
    "LSTM": Pipeline([
        ("scaler", QuantileTransformer(output_distribution='normal', random_state=42)),
        ("model", KerasRegressor(
            model=build_lstm,
            verbose=0,
            shuffle=False,
            random_state=42,
            model__hidden_units=best_estimators["LSTM"]["m__model__hidden_units"],
            epochs=best_estimators["LSTM"]["m__epochs"],
            batch_size=best_estimators["LSTM"]["m__batch_size"]
        ))
    ])
}

resultados_globais = {nome: {"y_true": [], "y_pred": [], "vix_oos": []} for nome in modelos}

df_comparacao_dados = []

datas_unicas = np.sort(np.unique(d_all))
n_datas      = len(datas_unicas)

cursor = MIN_TREINO_DIAS

print("Rodando Walk-Forward Expansivo com Embargo...")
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

    mask_tr = d_all.isin(datas_tr)
    mask_te = d_all.isin(datas_te)
    
    X_tr_wf, y_tr_wf = X_all[mask_tr], y_all[mask_tr]
    X_te_wf, y_te_wf = X_all[mask_te], y_all[mask_te]
    
    if len(X_tr_wf) < 100 or len(X_te_wf) == 0:
        cursor += STEP_DIAS
        continue

    print(f" -> Treino até {datas_tr[-1]} | Teste {datas_te[0]} até {datas_te[-1]} ({len(X_te_wf)} amostras)")

    df_segmento_teste = dm_gs[mask_te][["Date", "Ticker", "Adj Close", col_target]].copy()

    for nome, pipeline in modelos.items():
        pipeline.fit(X_tr_wf, y_tr_wf)
        
        y_pred = pipeline.predict(X_te_wf)
        
        resultados_globais[nome]["y_true"].extend(y_te_wf.values.tolist())
        resultados_globais[nome]["y_pred"].extend(y_pred.tolist())
        resultados_globais[nome]["vix_oos"].extend(vix_f[mask_te].values.tolist())
        
        df_segmento_mod = df_segmento_teste.copy()
        df_segmento_mod["Modelo"] = nome
        df_segmento_mod["Retorno_Predito"] = y_pred
        df_comparacao_dados.append(df_segmento_mod)
        
    cursor += STEP_DIAS


# MÉTRICAS + ESTRATÉGIA OURO
# =============================================================================
def media_segura(mask, arr):
    return float(np.mean(arr[mask])) if mask.sum() > 0 else 0.0

lista_resumo = []

for nome in modelos:
    y_real = np.array(resultados_globais[nome]["y_true"], dtype=float)
    y_pred = np.array(resultados_globais[nome]["y_pred"], dtype=float)
    vix    = np.array(resultados_globais[nome]["vix_oos"], dtype=float)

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
    mask_prev_cima     = (dp == 1)

    taxa_acerto_geral = float(mask_acertou.mean() * 100)
    precisao_alta     = float((dr[mask_prev_cima] == 1).mean() * 100) if mask_prev_cima.sum() > 0 else 0.0

    print(f"\nModelo: {nome}")
    print(f" ➜ RMSE: {rmse:.2f}pp | MAE: {mae:.2f}pp | R²: {r2:.4f}")
    print(f" ➜ Acerto na Direção (Total {len(y_pred):,} operações): {taxa_acerto_geral:.2f}%")
    print(f" ➜ Precisão de Alta (Sinal de Compra): {precisao_alta:.2f}%")
    print(f" ➜ Erro médio (Em Acertos): {media_segura(mask_acertou, np.abs(y_real_pp - y_pred_pp)):.2f} pp | Erro médio (Em Erros): {media_segura(mask_errou, np.abs(y_real_pp - y_pred_pp)):.2f} pp")
    print(f"    > Erro médio ao acertar direção para CIMA:  {media_segura(mask_acertou_cima,  np.abs(y_real_pp - y_pred_pp)):.2f} pp")
    print(f"    > Erro médio ao acertar direção para BAIXO: {media_segura(mask_acertou_baixo, np.abs(y_real_pp - y_pred_pp)):.2f} pp")
    print(f"    > Erro médio no Falso Positivo (Previu Cima, foi Baixo): {media_segura(mask_errou_cima,  np.abs(y_real_pp - y_pred_pp)):.2f} pp")
    print(f"    > Erro médio no Falso Negativo (Previu Baixo, foi Cima): {media_segura(mask_errou_baixo, np.abs(y_real_pp - y_pred_pp)):.2f} pp")

    # Estratégia Ouro
    mask_operacoes = (np.abs(y_pred) >= THRESHOLD) & (vix >= VIX_FILTRO) & ~np.isnan(vix)
    
    if mask_operacoes.sum() > 0:
        pv  = y_pred[mask_operacoes]
        yt  = y_real[mask_operacoes]
        dvp = np.sign(pv)
        dvr = np.sign(yt)

        ret_op             = np.where(dvp == 1, yt, -yt)
        acerto_filtrado    = float((dvr == dvp).mean() * 100)
        ret_medio_filtrado = float(np.mean(ret_op) * 100)
        n_ops              = int(mask_operacoes.sum())
        pct_ops            = round(100 * n_ops / len(y_pred), 1)

        print(f"\n ➜ RESULTADO DA ESTRATÉGIA (OURO) [Filtro VIX ≥ {VIX_FILTRO} | Target ≥ {THRESHOLD*100:.1f}%]:")
        print(f"    > Acerto Direcional Filtrado : {acerto_filtrado:.2f}%")
        print(f"    > Retorno Médio por Operação : {ret_medio_filtrado:+.3f}%")
        print(f"    > Total de Operações         : {n_ops:,} ({pct_ops}% do tempo)")
    else:
        print("\n ➜ RESULTADO DA ESTRATÉGIA (OURO): Nenhuma operação atendeu aos filtros.")
        acerto_filtrado, ret_medio_filtrado, n_ops = 0.0, 0.0, 0

    lista_resumo.append({
        "Modelo": nome,
        "VIX_Filtro": VIX_FILTRO,
        "Threshold": THRESHOLD,
        "RMSE": round(rmse, 2),
        "MAE": round(mae, 2),
        "R2": round(r2, 4),
        "Acerto_Direcao_Pct": round(taxa_acerto_geral, 2),
        "Acerto_Filtrado_Ouro": round(acerto_filtrado, 2),
        "Ret_Medio_Ouro": round(ret_medio_filtrado, 3),
        "Ops_Ouro": n_ops
    })


# BANCO DE DADOS
# =============================================================================
print("\nSalvando tabelas consolidadas...")
df_resumo = pd.DataFrame(lista_resumo)
df_resumo.to_sql("resumo_resultados", conexao, if_exists="replace", index=False)

if df_comparacao_dados:
    print("Salvando tabela de comparação de preços 'saida_comparacao'...")
    df_saida_comparacao = pd.concat(df_comparacao_dados, ignore_index=True)
    
    df_saida_comparacao["Preco_Projetado"] = df_saida_comparacao["Adj Close"] * (1 + df_saida_comparacao["Retorno_Predito"])
    df_saida_comparacao["Preco_Real_D5"] = df_saida_comparacao["Adj Close"] * (1 + df_saida_comparacao[col_target])
    df_saida_comparacao["Date"] = df_saida_comparacao["Date"].dt.strftime("%Y-%m-%d")
    df_saida_comparacao.rename(columns={"Adj Close": "Adj_Close"}, inplace=True)
    colunas_ordenadas = ["Date", "Ticker", "Modelo", "Adj_Close", "Retorno_Predito", "Preco_Projetado", col_target, "Preco_Real_D5"]
    df_saida_comparacao[colunas_ordenadas].to_sql("saida_comparacao", conexao, if_exists="replace", index=False)

conexao.close()
print("Processo concluído com sucesso! Banco 'historico_acoes_t4.db' gerado.")