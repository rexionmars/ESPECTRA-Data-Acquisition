package capture

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"sync"
	"time"
)

// MarblingProbe é o retorno do "probe" do sidecar de marmoreio.
type MarblingProbe struct {
	OK        bool   `json:"ok"`
	Available bool   `json:"available"`
	Detail    string `json:"detail"`
	Error     string `json:"error,omitempty"`
}

// MarblingResult é o retorno do "marbling": métricas objetivas de IMF.
type MarblingResult struct {
	OK                 bool    `json:"ok"`
	IMFAreaPercent     float64 `json:"imfAreaPercent"`
	ParticleCount      int     `json:"particleCount"`
	MeanParticleArea   float64 `json:"meanParticleArea"`
	ParticleSizeStd    float64 `json:"particleSizeStd"`
	SpatialUniformity  float64 `json:"spatialUniformity"`
	MapPath            string  `json:"mapPath"`
	Experimental       bool    `json:"experimental"`
	Error              string  `json:"error,omitempty"`
}

// Marbling gerencia o sidecar de análise de IMF. Usa o U-Net treinado de
// marmoreio (marbling_unet.pth em modelDir) quando disponível; senão heurística.
type Marbling struct {
	mu         sync.Mutex
	pythonBin  string
	scriptPath string
	modelDir   string
	cmd        *exec.Cmd
	stdin      *bufio.Writer
	stdout     *bufio.Reader
	started    bool
}

func NewMarbling(pythonBin, scriptPath, modelDir string) *Marbling {
	if pythonBin == "" {
		pythonBin = "python3"
	}
	return &Marbling{pythonBin: pythonBin, scriptPath: scriptPath, modelDir: modelDir}
}

func (m *Marbling) ScriptExists() bool {
	_, err := os.Stat(m.scriptPath)
	return err == nil
}

func (m *Marbling) ensureStarted() error {
	if m.started {
		return nil
	}
	if !m.ScriptExists() {
		return fmt.Errorf("marbling sidecar not found at %s", m.scriptPath)
	}
	cmd := exec.Command(m.pythonBin, m.scriptPath)
	if m.modelDir != "" {
		cmd.Env = append(os.Environ(), "CARCASS_MODEL_DIR="+m.modelDir)
	}
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return err
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return err
	}
	cmd.Stderr = os.Stderr
	if err := cmd.Start(); err != nil {
		return fmt.Errorf("start marbling sidecar (%s with opencv?): %w", m.pythonBin, err)
	}
	m.cmd = cmd
	m.stdin = bufio.NewWriter(stdin)
	m.stdout = bufio.NewReaderSize(stdout, 1<<20)
	m.started = true
	return nil
}

func (m *Marbling) roundtrip(cmd map[string]interface{}, out interface{}, timeout time.Duration) error {
	if err := m.ensureStarted(); err != nil {
		return err
	}
	payload, err := json.Marshal(cmd)
	if err != nil {
		return err
	}
	if _, err := m.stdin.Write(append(payload, '\n')); err != nil {
		return err
	}
	if err := m.stdin.Flush(); err != nil {
		return err
	}
	type res struct {
		line []byte
		err  error
	}
	ch := make(chan res, 1)
	go func() {
		line, err := m.stdout.ReadBytes('\n')
		ch <- res{line, err}
	}()
	select {
	case r := <-ch:
		if r.err != nil {
			return fmt.Errorf("read marbling response: %w", r.err)
		}
		return json.Unmarshal(r.line, out)
	case <-time.After(timeout):
		return fmt.Errorf("marbling timeout")
	}
}

func (m *Marbling) Probe() MarblingProbe {
	m.mu.Lock()
	defer m.mu.Unlock()
	var pr MarblingProbe
	if err := m.roundtrip(map[string]interface{}{"cmd": "probe"}, &pr, 30*time.Second); err != nil {
		return MarblingProbe{OK: false, Detail: err.Error(), Error: err.Error()}
	}
	return pr
}

// Analyze roda métricas de marmoreio IMF sobre RGB de CORTE (ribeye/loin).
// Usa segmentação própria (CIE Lab) — não usa fat_binary de carcaça.
func (m *Marbling) Analyze(image, outDir, prefix, view string) MarblingResult {
	m.mu.Lock()
	defer m.mu.Unlock()
	var mr MarblingResult
	if !IsCutView(view) {
		return MarblingResult{OK: false, Error: "marbling requires a cut image view (ribeye/loin/cut), not carcass surface"}
	}
	cmd := map[string]interface{}{
		"cmd":    "marbling",
		"image":  filepath.Clean(image),
		"outDir": filepath.Clean(outDir),
		"prefix": prefix,
		"view":   view,
	}
	if err := m.roundtrip(cmd, &mr, 180*time.Second); err != nil {
		return MarblingResult{OK: false, Error: err.Error()}
	}
	return mr
}

func (m *Marbling) Shutdown() {
	m.mu.Lock()
	defer m.mu.Unlock()
	if !m.started {
		return
	}
	var out map[string]interface{}
	_ = m.roundtrip(map[string]interface{}{"cmd": "shutdown"}, &out, 3*time.Second)
	if m.cmd != nil && m.cmd.Process != nil {
		_ = m.cmd.Process.Kill()
	}
	m.started = false
}
