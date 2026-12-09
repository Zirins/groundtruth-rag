CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    url TEXT NOT NULL,
    title TEXT NOT NULL,
    source_group TEXT NOT NULL,
    academic_year TEXT NOT NULL,
    sha256_normalized TEXT NOT NULL,
    normalizer_version TEXT NOT NULL,
    word_count INTEGER NOT NULL,
    char_count INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS index_configs (
    id TEXT PRIMARY KEY,
    chunker TEXT NOT NULL,
    chunk_size INTEGER NOT NULL,
    chunk_overlap INTEGER NOT NULL,
    embedding_model TEXT NOT NULL,
    embedding_dim INTEGER NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS chunks (
    id BIGSERIAL PRIMARY KEY,
    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    index_config_id TEXT NOT NULL REFERENCES index_configs(id) ON DELETE CASCADE,
    chunker_config_id TEXT NOT NULL,
    embedding_model_id TEXT NOT NULL,
    ordinal INTEGER NOT NULL,
    char_start INTEGER NOT NULL,
    char_end INTEGER NOT NULL,
    text TEXT NOT NULL,
    tsv TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,
    embedding VECTOR(384) NOT NULL,
    UNIQUE (doc_id, index_config_id, ordinal),
    CHECK (char_start >= 0 AND char_end > char_start)
);

CREATE INDEX IF NOT EXISTS chunks_config_doc_idx
    ON chunks (index_config_id, doc_id, ordinal);

CREATE INDEX IF NOT EXISTS chunks_tsv_idx
    ON chunks USING GIN (tsv);

CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw_idx
    ON chunks USING hnsw (embedding vector_cosine_ops);
