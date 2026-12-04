package capture

import "strings"

// CutViews são imagens de corte muscular (ex.: olho de lombo / ribeye),
// distintas das fotos de superfície da carcaça (posterior/lateral/dorsal).
// Marbling (IMF) só faz sentido nestas views.
var CutViews = map[string]bool{
	"ribeye": true,
	"loin":   true,
	"lombo":  true,
	"olho":   true,
	"cut":    true,
	"beef":   true,
}

// IsCutView indica se a view é imagem de corte (entrada do módulo Marbling).
func IsCutView(view string) bool {
	return CutViews[strings.ToLower(strings.TrimSpace(view))]
}
