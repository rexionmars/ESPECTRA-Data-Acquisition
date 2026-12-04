package store

import (
	"database/sql"
	"fmt"
)

// MarblingSample é uma amostra de CORTE analisada pelo módulo autônomo de
// marmoreio. Não depende de batch/carcass; CarcassID é opcional (correlação).
type MarblingSample struct {
	ID                int64    `json:"id"`
	Label             string   `json:"label"`
	RGBPath           string   `json:"rgbPath"`
	SHA256            string   `json:"sha256"`
	CarcassID         *int64   `json:"carcassId"`
	MapPath           string   `json:"mapPath"`
	IMFAreaPercent    *float64 `json:"imfAreaPercent"`
	ParticleN         *int     `json:"particleN"`
	MeanParticleArea  *float64 `json:"meanParticleArea"`
	ParticleSizeStd   *float64 `json:"particleSizeStd"`
	SpatialUniformity *float64 `json:"spatialUniformity"`
	Experimental      bool     `json:"experimental"`
	Analyzed          bool     `json:"analyzed"`
	CreatedAt         string   `json:"createdAt"`
	AnalyzedAt        string   `json:"analyzedAt"`
}

// CreateMarblingSample registra um corte importado (ainda não analisado).
func (s *Store) CreateMarblingSample(m MarblingSample) (MarblingSample, error) {
	if m.RGBPath == "" {
		return MarblingSample{}, fmt.Errorf("rgb_path is required")
	}
	m.CreatedAt = nowISO()
	res, err := s.db.Exec(
		`INSERT INTO marbling_samples (label, rgb_path, sha256, carcass_id, created_at)
		 VALUES (?, ?, ?, ?, ?)`,
		m.Label, m.RGBPath, m.SHA256, m.CarcassID, m.CreatedAt)
	if err != nil {
		return MarblingSample{}, fmt.Errorf("create marbling sample: %w", err)
	}
	m.ID, _ = res.LastInsertId()
	return m, nil
}

// UpdateMarblingMetrics grava as métricas após a análise do sidecar.
func (s *Store) UpdateMarblingMetrics(m MarblingSample) error {
	if m.ID == 0 {
		return fmt.Errorf("id is required")
	}
	m.AnalyzedAt = nowISO()
	_, err := s.db.Exec(
		`UPDATE marbling_samples SET
		   map_path=?, imf_area_percent=?, particle_n=?, mean_particle_area=?,
		   particle_size_std=?, spatial_uniformity=?, experimental=?, analyzed=1,
		   analyzed_at=?
		 WHERE id=?`,
		m.MapPath, m.IMFAreaPercent, m.ParticleN, m.MeanParticleArea,
		m.ParticleSizeStd, m.SpatialUniformity, b2i(m.Experimental), m.AnalyzedAt, m.ID)
	if err != nil {
		return fmt.Errorf("update marbling metrics: %w", err)
	}
	return nil
}

// GetMarblingSample devolve uma amostra por id.
func (s *Store) GetMarblingSample(id int64) (MarblingSample, error) {
	row := s.db.QueryRow(
		`SELECT id, label, rgb_path, sha256, carcass_id, map_path,
		        imf_area_percent, particle_n, mean_particle_area, particle_size_std,
		        spatial_uniformity, experimental, analyzed, created_at, analyzed_at
		 FROM marbling_samples WHERE id=?`, id)
	return scanMarblingSample(row)
}

// ListMarblingSamples devolve todas as amostras (mais recentes primeiro).
func (s *Store) ListMarblingSamples() ([]MarblingSample, error) {
	rows, err := s.db.Query(
		`SELECT id, label, rgb_path, sha256, carcass_id, map_path,
		        imf_area_percent, particle_n, mean_particle_area, particle_size_std,
		        spatial_uniformity, experimental, analyzed, created_at, analyzed_at
		 FROM marbling_samples ORDER BY id DESC`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	out := []MarblingSample{}
	for rows.Next() {
		m, err := scanMarblingSample(rows)
		if err != nil {
			return nil, err
		}
		out = append(out, m)
	}
	return out, rows.Err()
}

// DeleteMarblingSample remove a amostra; devolve o rgb/map path para limpeza em disco.
func (s *Store) DeleteMarblingSample(id int64) (MarblingSample, error) {
	m, err := s.GetMarblingSample(id)
	if err != nil {
		return MarblingSample{}, err
	}
	if _, err := s.db.Exec(`DELETE FROM marbling_samples WHERE id=?`, id); err != nil {
		return MarblingSample{}, fmt.Errorf("delete marbling sample: %w", err)
	}
	return m, nil
}

type scanner interface {
	Scan(dest ...interface{}) error
}

func scanMarblingSample(sc scanner) (MarblingSample, error) {
	var m MarblingSample
	var cid sql.NullInt64
	var pn sql.NullInt64
	var exp, ana int
	if err := sc.Scan(&m.ID, &m.Label, &m.RGBPath, &m.SHA256, &cid, &m.MapPath,
		&m.IMFAreaPercent, &pn, &m.MeanParticleArea, &m.ParticleSizeStd,
		&m.SpatialUniformity, &exp, &ana, &m.CreatedAt, &m.AnalyzedAt); err != nil {
		return MarblingSample{}, err
	}
	if cid.Valid {
		m.CarcassID = &cid.Int64
	}
	if pn.Valid {
		n := int(pn.Int64)
		m.ParticleN = &n
	}
	m.Experimental = exp == 1
	m.Analyzed = ana == 1
	return m, nil
}
