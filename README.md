# Agente de Previsoes de Acoes

Este repositorio contem scripts de testes/experimentos para previsao de retorno de acoes usando dados do Yahoo Finance e modelos de regressao.

## Arquivos

- [t1.py](t1.py): teste inicial, baseline com features simples de volatilidade. Usa divisao temporal hold-out 80/20 e avalia Regressao Linear, Lasso, Ridge e Gradient Boosting.
- [t2.py](t2.py): features tecnicas e macro (SPY e VIX) com validacao walk-forward expansiva, embargo D-5 e passo de 21 dias.
- [t3.py](t3.py): mesmo conjunto de features do t2, com calibracao via GridSearch/TimeSeriesSplit e avaliacao da estrategia "ouro" (filtro VIX >= 20 e threshold de entrada >= 2%).
- [t3_puro.py](t3_puro.py): mesma logica do t3, mas sem calibracao (parametros padrao dos modelos).

## Testes realizados

- Teste 1 (baseline): hold-out 80/20, features simples e comparacao entre modelos. Avaliacao por RMSE, MAE, R2 e acerto direcional.
- Teste 2 (walk-forward): janela expansiva com embargo D-5 para evitar vazamento temporal. Avaliacao igual ao Teste 1, com previsoes por janela.
- Teste 3 (walk-forward + calibracao): ajuste de hiperparametros com TimeSeriesSplit e GridSearch, seguido de walk-forward. Inclui a estrategia "ouro" baseada em VIX e threshold.
- Teste 3 puro: mesmo fluxo do Teste 3, mas sem ajuste de hiperparametros para comparar o ganho da calibracao.

## Saidas

Cada script grava um banco SQLite com tabelas como: historico_coletado, mapa_tickers, mapa_datas, tickers_removidos, dados_tratados, saida, resumo_resultados e saida_comparacao (quando aplicavel).
