\connect barrageai

CREATE TABLE barrages (
    id            SERIAL PRIMARY KEY,
    nom           TEXT NOT NULL UNIQUE,
    bassin        TEXT,
    capacite_mm3  NUMERIC,
    latitude      DOUBLE PRECISION,
    longitude     DOUBLE PRECISION
);

CREATE TABLE mesures (
    barrage_id        INT REFERENCES barrages(id),
    date              DATE NOT NULL,
    reserve_mm3       NUMERIC,
    taux_remplissage  NUMERIC CHECK (taux_remplissage BETWEEN 0 AND 100),
    PRIMARY KEY (barrage_id, date)
);

CREATE TABLE meteo (
    date         DATE NOT NULL,
    region       TEXT NOT NULL,
    pluie_mm     NUMERIC,
    temperature  NUMERIC,
    PRIMARY KEY (date, region)
);

CREATE TABLE predictions (
    id               SERIAL PRIMARY KEY,
    barrage_id       INT REFERENCES barrages(id),
    date_prediction  DATE NOT NULL,
    horizon_jours    INT NOT NULL,
    valeur_predite   NUMERIC,
    version_modele   TEXT
);
