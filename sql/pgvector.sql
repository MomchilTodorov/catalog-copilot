CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS catalog_vector_indexes (
    name text PRIMARY KEY,
    dimension integer NOT NULL CHECK (dimension > 0),
    record_count integer NOT NULL CHECK (record_count > 0)
);

CREATE TABLE IF NOT EXISTS catalog_vector_records (
    index_name text REFERENCES catalog_vector_indexes(name) ON DELETE CASCADE,
    id text NOT NULL,
    position integer NOT NULL,
    body text NOT NULL,
    metadata jsonb NOT NULL,
    embedding vector NOT NULL,
    PRIMARY KEY (index_name, id)
);
