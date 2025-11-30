-- Schema do Banco de Dados BolsaBrasileira
-- Sistema de persistência para dados históricos, calibrações e análises

-- Tabela de Ativos
CREATE TABLE IF NOT EXISTS ativos (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker TEXT UNIQUE NOT NULL,
    nome TEXT,
    setor TEXT,
    tipo TEXT CHECK(tipo IN ('acao', 'fii', 'indice', 'etf')),
    ativo BOOLEAN DEFAULT 1,
    data_criacao TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    data_atualizacao TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Tabela de Preços Históricos
CREATE TABLE IF NOT EXISTS precos_historicos (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ativo_id INTEGER NOT NULL,
    data DATE NOT NULL,
    abertura REAL,
    maxima REAL,
    minima REAL,
    fechamento REAL,
    fechamento_ajustado REAL,
    volume INTEGER,
    retorno_log REAL,
    volatilidade_movel REAL,
    FOREIGN KEY (ativo_id) REFERENCES ativos(id),
    UNIQUE(ativo_id, data)
);

-- Tabela de Calibrações de Modelos
CREATE TABLE IF NOT EXISTS calibracoes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ativo_id INTEGER NOT NULL,
    modelo TEXT CHECK(modelo IN ('merton', 'garch', 'heston')),
    data_calibracao TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    janela_dias INTEGER,
    parametros TEXT, -- JSON com os parâmetros calibrados
    metricas TEXT, -- JSON com métricas de qualidade do ajuste
    FOREIGN KEY (ativo_id) REFERENCES ativos(id)
);

-- Tabela de Previsões
CREATE TABLE IF NOT EXISTS previsoes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    calibracao_id INTEGER NOT NULL,
    horizonte_dias INTEGER,
    num_cenarios INTEGER,
    data_geracao TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    percentil_1 REAL,
    percentil_5 REAL,
    percentil_50 REAL,
    percentil_95 REAL,
    percentil_99 REAL,
    var_95 REAL,
    cvar_95 REAL,
    trajetorias BLOB, -- Dados comprimidos das trajetórias
    FOREIGN KEY (calibracao_id) REFERENCES calibracoes(id)
);

-- Tabela de Portfólios
CREATE TABLE IF NOT EXISTS portfolios (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    nome TEXT NOT NULL,
    descricao TEXT,
    data_criacao TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    data_rebalanceamento TIMESTAMP,
    risco_target REAL,
    retorno_esperado REAL,
    sharpe_ratio REAL
);

-- Tabela de Composição de Portfólios
CREATE TABLE IF NOT EXISTS portfolio_composicao (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    portfolio_id INTEGER NOT NULL,
    ativo_id INTEGER NOT NULL,
    peso REAL CHECK(peso >= 0 AND peso <= 1),
    data_snapshot TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (portfolio_id) REFERENCES portfolios(id),
    FOREIGN KEY (ativo_id) REFERENCES ativos(id)
);

-- Índices para Performance
CREATE INDEX IF NOT EXISTS idx_precos_ativo_data ON precos_historicos(ativo_id, data);
CREATE INDEX IF NOT EXISTS idx_calibracoes_ativo ON calibracoes(ativo_id, modelo);
CREATE INDEX IF NOT EXISTS idx_portfolio_comp ON portfolio_composicao(portfolio_id);

-- View para últimos preços
CREATE VIEW IF NOT EXISTS view_ultimos_precos AS
SELECT 
    a.ticker,
    a.nome,
    ph.data,
    ph.fechamento_ajustado as preco,
    ph.retorno_log,
    ph.volatilidade_movel
FROM ativos a
INNER JOIN precos_historicos ph ON a.id = ph.ativo_id
WHERE ph.data = (
    SELECT MAX(data) FROM precos_historicos WHERE ativo_id = a.id
);
