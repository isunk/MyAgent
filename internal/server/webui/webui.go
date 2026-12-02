// Package webui embeds the agent's frontend and serves it as a static file
// system. The frontend is dependency-free (plain HTML/CSS/JS) so it can be
// reused and served from the single binary without any build step.
package webui

import (
	"embed"
	"io/fs"
	"net/http"
)

//go:embed web
var files embed.FS

// FS returns the embedded frontend file system rooted at the web directory.
func FS() fs.FS {
	sub, err := fs.Sub(files, "web")
	if err != nil {
		return files
	}
	return sub
}

// Handler serves the embedded frontend.
func Handler() http.Handler {
	return http.FileServer(http.FS(FS()))
}
