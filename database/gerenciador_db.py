"""
Gerenciador de Banco de Dados BolsaBrasileira

Responsável por toda persistência de dados em SQLite, incluindo
operações CRUD, backup e queries otimizadas.

Autor: Luiz Tiago Wilcke
"""

import sqlite3
import json
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
import gzip
import pickle
from typing import Dict, List, Tuple, Optional

class GerenciadorBancoDados:
    def __init__(self, caminho_db: str = "database/bolsa_brasileira.db"):
        self.caminho_db = caminho_db
        self._criar_diretorio()
        self._inicializar()
        
    def _criar_diretorio(self):
        """Cria diretório do banco se não existir."""
        Path(self.caminho_db).parent.mkdir(parents=True, exist_ok=True)
        
    def _inicializar(self):
        """Inicializa o banco com o schema."""
        schema_path = Path(__file__).parent / "schema.sql"
        
        with sqlite3.connect(self.caminho_db) as conn:
            if schema_path.exists():
                with open(schema_path, 'r') as f:
                    conn.executescript(f.read())
            conn.commit()
            
    def _conectar(self) -> sqlite3.Connection:
        """Cria conexão com configurações otimizadas."""
        conn = sqlite3.connect(self.caminho_db)
        conn.row_factory = sqlite3.Row
        # Otimizações
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA cache_size=10000")
        return conn
    
    # ============ ATIVOS ============
    
    def adicionar_ativo(self, ticker: str, nome: str = None, setor: str = None, tipo: str = 'acao') -> int:
        """Adiciona ou atualiza um ativo no banco."""
        with self._conectar() as conn:
            cursor = conn.execute("""
                INSERT INTO ativos (ticker, nome, setor, tipo)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(ticker) DO UPDATE SET
                    nome = COALESCE(excluded.nome, nome),
                    setor = COALESCE(excluded.setor, setor),
                    tipo = COALESCE(excluded.tipo, tipo),
                    data_atualizacao = CURRENT_TIMESTAMP
                RETURNING id
            """, (ticker, nome, setor, tipo))
            return cursor.fetchone()[0]
    
    def obter_ativo_id(self, ticker: str) -> Optional[int]:
        """Retorna o ID de um ativo pelo ticker."""
        with self._conectar() as conn:
            cursor = conn.execute("SELECT id FROM ativos WHERE ticker = ?", (ticker,))
            row = cursor.fetchone()
            return row[0] if row else None
    
    # ============ PREÇOS HISTÓRICOS ============
    
    def salvar_precos(self, ticker: str, df: pd.DataFrame) -> int:
        """Salva dados históricos de preços no banco."""
        ativo_id = self.obter_ativo_id(ticker)
        if ativo_id is None:
            ativo_id = self.adicionar_ativo(ticker)
        
        # Prepara dados
        df_db = df.reset_index()[['Date', 'Open', 'High', 'Low', 'Close']].copy()
        
        # Adiciona colunas opcionais se existirem
        if 'Adj Close' in df.columns:
            df_db['Adj Close'] = df['Adj Close'].values
        else:
            df_db['Adj Close'] = df['Close'].values
            
        if 'Volume' in df.columns:
            df_db['Volume'] = df['Volume'].values
        else:
            df_db['Volume'] = 0
            
        if 'RetornoLog' in df.columns:
            df_db['RetornoLog'] = df['RetornoLog'].values
        else:
            df_db['RetornoLog'] = None
            
        if 'Volatilidade' in df.columns:
            df_db['Volatilidade'] = df['Volatilidade'].values
        else:
            df_db['Volatilidade'] = None
        
        # Insere no banco
        count = 0
        with self._conectar() as conn:
            for _, row in df_db.iterrows():
                try:
                    conn.execute("""
                        INSERT INTO precos_historicos 
                        (ativo_id, data, abertura, maxima, minima, fechamento, 
                         fechamento_ajustado, volume, retorno_log, volatilidade_movel)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(ativo_id, data) DO UPDATE SET
                            abertura = excluded.abertura,
                            maxima = excluded.maxima,
                            minima = excluded.minima,
                            fechamento = excluded.fechamento,
                            fechamento_ajustado = excluded.fechamento_ajustado,
                            volume = excluded.volume,
                            retorno_log = excluded.retorno_log,
                            volatilidade_movel = excluded.volatilidade_movel
                    """, (
                        ativo_id, 
                        row['Date'].strftime('%Y-%m-%d'),
                        row['Open'], row['High'], row['Low'], row['Close'],
                        row['Adj Close'], row['Volume'], 
                        row['RetornoLog'], row['Volatilidade']
                    ))
                    count += 1
                except Exception as e:
                    print(f"Erro ao inserir linha {row['Date']}: {e}")
                    
            conn.commit()
        return count
    
    def carregar_precos(self, ticker: str, data_inicio: str = None, data_fim: str = None) -> pd.DataFrame:
        """Carrega preços históricos do banco."""
        ativo_id = self.obter_ativo_id(ticker)
        if ativo_id is None:
            return pd.DataFrame()
        
        query = """
            SELECT data, abertura, maxima, minima, fechamento, 
                   fechamento_ajustado, volume, retorno_log, volatilidade_movel
            FROM precos_historicos
            WHERE ativo_id = ?
        """
        params = [ativo_id]
        
        if data_inicio:
            query += " AND data >= ?"
            params.append(data_inicio)
        if data_fim:
            query += " AND data <= ?"
            params.append(data_fim)
            
        query += " ORDER BY data ASC"
        
        with self._conectar() as conn:
            df = pd.read_sql_query(query, conn, params=params, parse_dates=['data'], index_col='data')
            
        # Renomeia colunas para match com formato Yahoo Finance
        df.rename(columns={
            'abertura': 'Open',
            'maxima': 'High',
            'minima': 'Low',
            'fechamento': 'Close',
            'fechamento_ajustado': 'Preco',
            'volume': 'Volume',
            'retorno_log': 'RetornoLog',
            'volatilidade_movel': 'Volatilidade'
        }, inplace=True)
        
        return df
    
    def verificar_dados_atualizados(self, ticker: str, dias_tolerancia: int = 1) -> bool:
        """Verifica se os dados do ticker estão atualizados."""
        ativo_id = self.obter_ativo_id(ticker)
        if ativo_id is None:
            return False
            
        with self._conectar() as conn:
            cursor = conn.execute("""
                SELECT MAX(data) FROM precos_historicos WHERE ativo_id = ?
            """, (ativo_id,))
            row = cursor.fetchone()
            
            if row[0] is None:
                return False
                
            ultima_data = datetime.strptime(row[0], '%Y-%m-%d')
            hoje = datetime.now()
            
            # Considera fins de semana
            dias_diff = (hoje - ultima_data).days
            return dias_diff <= dias_tolerancia
    
    # ============ CALIBRAÇÕES ============
    
    def salvar_calibracao(self, ticker: str, modelo: str, parametros: Dict, 
                          janela_dias: int, metricas: Dict = None) -> int:
        """Salva calibração de modelo."""
        ativo_id = self.obter_ativo_id(ticker)
        if ativo_id is None:
            ativo_id = self.adicionar_ativo(ticker)
            
        with self._conectar() as conn:
            cursor = conn.execute("""
                INSERT INTO calibracoes (ativo_id, modelo, janela_dias, parametros, metricas)
                VALUES (?, ?, ?, ?, ?)
                RETURNING id
            """, (
                ativo_id, modelo, janela_dias,
                json.dumps(parametros), 
                json.dumps(metricas) if metricas else None
            ))
            conn.commit()
            return cursor.fetchone()[0]
    
    def carregar_ultima_calibracao(self, ticker: str, modelo: str) -> Optional[Dict]:
        """Carrega a calibração mais recente de um modelo."""
        ativo_id = self.obter_ativo_id(ticker)
        if ativo_id is None:
            return None
            
        with self._conectar() as conn:
            cursor = conn.execute("""
                SELECT id, parametros, metricas, data_calibracao
                FROM calibracoes
                WHERE ativo_id = ? AND modelo = ?
                ORDER BY data_calibracao DESC
                LIMIT 1
            """, (ativo_id, modelo))
            row = cursor.fetchone()
            
            if row is None:
                return None
                
            return {
                'id': row[0],
                'parametros': json.loads(row[1]),
                'metricas': json.loads(row[2]) if row[2] else {},
                'data_calibracao': row[3]
            }
    
    # ============ PREVISÕES ============
    
    def salvar_previsao(self, calibracao_id: int, horizonte_dias: int, 
                       num_cenarios: int, percentis: Dict, var_cvar: Dict,
                       trajetorias: np.ndarray = None) -> int:
        """Salva resultados de uma simulação Monte Carlo."""
        # Comprime trajetórias se fornecidas
        trajetorias_blob = None
        if trajetorias is not None:
            trajetorias_blob = gzip.compress(pickle.dumps(trajetorias))
            
        with self._conectar() as conn:
            cursor = conn.execute("""
                INSERT INTO previsoes 
                (calibracao_id, horizonte_dias, num_cenarios, 
                 percentil_1, percentil_5, percentil_50, percentil_95, percentil_99,
                 var_95, cvar_95, trajetorias)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                RETURNING id
            """, (
                calibracao_id, horizonte_dias, num_cenarios,
                percentis[1], percentis[5], percentis[50], percentis[95], percentis[99],
                var_cvar['var'], var_cvar['cvar'], trajetorias_blob
            ))
            conn.commit()
            return cursor.fetchone()[0]
    
    # ============ PORTFÓLIOS ============
    
    def criar_portfolio(self, nome: str, composicao: Dict[str, float], 
                       metricas: Dict = None) -> int:
        """Cria um novo portfólio com sua composição."""
        with self._conectar() as conn:
            # Cria portfólio
            cursor = conn.execute("""
                INSERT INTO portfolios (nome, risco_target, retorno_esperado, sharpe_ratio)
                VALUES (?, ?, ?, ?)
                RETURNING id
            """, (
                nome,
                metricas.get('risco') if metricas else None,
                metricas.get('retorno') if metricas else None,
                metricas.get('sharpe') if metricas else None
            ))
            portfolio_id = cursor.fetchone()[0]
            
            # Adiciona composição
            for ticker, peso in composicao.items():
                ativo_id = self.obter_ativo_id(ticker)
                if ativo_id is None:
                    ativo_id = self.adicionar_ativo(ticker)
                    
                conn.execute("""
                    INSERT INTO portfolio_composicao (portfolio_id, ativo_id, peso)
                    VALUES (?, ?, ?)
                """, (portfolio_id, ativo_id, peso))
                
            conn.commit()
            return portfolio_id
    
    # ============ UTILIDADES ============
    
    def backup(self, caminho_backup: str = None) -> str:
        """Cria backup do banco de dados."""
        if caminho_backup is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            caminho_backup = f"database/backup_{timestamp}.db"
            
        Path(caminho_backup).parent.mkdir(parents=True, exist_ok=True)
        
        with self._conectar() as conn_origem:
            conn_backup = sqlite3.connect(caminho_backup)
            conn_origem.backup(conn_backup)
            conn_backup.close()
            
        return caminho_backup
    
    def estatisticas_banco(self) -> Dict:
        """Retorna estatísticas do banco."""
        with self._conectar() as conn:
            stats = {}
            
            cursor = conn.execute("SELECT COUNT(*) FROM ativos WHERE ativo = 1")
            stats['num_ativos'] = cursor.fetchone()[0]
            
            cursor = conn.execute("SELECT COUNT(*) FROM precos_historicos")
            stats['num_precos'] = cursor.fetchone()[0]
            
            cursor = conn.execute("SELECT COUNT(*) FROM calibracoes")
            stats['num_calibracoes'] = cursor.fetchone()[0]
            
            cursor = conn.execute("SELECT COUNT(*) FROM previsoes")
            stats['num_previsoes'] = cursor.fetchone()[0]
            
            return stats
