"""
Carregador de Dados B3 para BolsaBrasileira

Responsável por baixar dados históricos da B3 via Yahoo Finance.
Integrado com banco de dados SQLite para cache persistente.

Autor: Luiz Tiago Wilcke
"""

import yfinance as yf
import pandas as pd
import numpy as np
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

# Adiciona path para importar gerenciador_db
sys.path.append(str(Path(__file__).parent.parent))
from database.gerenciador_db import GerenciadorBancoDados

class CarregadorB3:
    def __init__(self, ticker="^BVSP", usar_db=True):
        # Adiciona .SA se não for índice e não tiver sufixo
        if not ticker.startswith("^") and not ticker.endswith(".SA"):
            self.ticker = f"{ticker}.SA"
        else:
            self.ticker = ticker
            
        self.usar_db = usar_db
        if usar_db:
            self.db = GerenciadorBancoDados()
            
    def obter_dados(self, data_inicio="2015-01-01", data_fim=None, forcar_download=False):
        """
        Baixa dados históricos ou carrega do banco/cache.
        """
        if data_fim is None:
            data_fim = datetime.now().strftime("%Y-%m-%d")
        
        # Tenta carregar do banco primeiro
        if self.usar_db and not forcar_download:
            if self.db.verificar_dados_atualizados(self.ticker, dias_tolerancia=2):
                print(f"Carregando dados do banco: {self.ticker}")
                df = self.db.carregar_precos(self.ticker, data_inicio, data_fim)
                if not df.empty:
                    return df
        
        # Se não está no banco ou forçou download, baixa do Yahoo
        print(f"Baixando dados B3: {self.ticker}...")
        df = yf.download(self.ticker, start=data_inicio, end=data_fim, progress=False)
        
        if df.empty:
            # Tenta sem .SA se falhar (ex: índices globais)
            if self.ticker.endswith(".SA"):
                ticker_alt = self.ticker.replace(".SA", "")
                print(f"Tentando {ticker_alt}...")
                df = yf.download(ticker_alt, start=data_inicio, end=data_fim, progress=False)
        
        if df.empty:
            raise ValueError(f"Dados não encontrados para {self.ticker}")
        
        # Processa os dados
        df = self._processar(df)
        
        # Salva no banco
        if self.usar_db:
            try:
                count = self.db.salvar_precos(self.ticker, df)
                print(f"Salvos {count} registros no banco")
            except Exception as e:
                print(f"Aviso: Erro ao salvar no banco: {e}")
        
        return df
    
    def _processar(self, df):
        """Processamento e cálculo de retornos."""
        if isinstance(df.columns, pd.MultiIndex):
            # Tenta encontrar a coluna do ticker, senão pega o primeiro nível
            try:
                df = df.xs(self.ticker, axis=1, level=1, drop_level=True)
            except KeyError:
                # Se falhar (ex: ticker alternativo), pega o primeiro nível 1 disponível
                nivel1 = df.columns.get_level_values(1).unique()
                if len(nivel1) > 0:
                    df = df.xs(nivel1[0], axis=1, level=1, drop_level=True)

        # Identifica coluna de preço
        cols = df.columns
        col_preco = 'Close'
        if 'Adj Close' in cols: col_preco = 'Adj Close'
        elif 'Close' in cols: col_preco = 'Close'
        else: col_preco = cols[0]
        
        df = df.copy()
        # Conversão numérica forçada (correção de bug yfinance)
        df['Preco'] = pd.to_numeric(df[col_preco], errors='coerce')
        df.dropna(subset=['Preco'], inplace=True)
        
        # Retornos
        df['RetornoLog'] = np.log(df['Preco'] / df['Preco'].shift(1))
        
        # Volatilidade Móvel (21 dias)
        df['Volatilidade'] = df['RetornoLog'].rolling(21).std() * np.sqrt(252)
        
        df.dropna(inplace=True)
        return df
