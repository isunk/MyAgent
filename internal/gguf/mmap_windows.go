//go:build windows

package gguf

import (
	"io"
	"os"
)

// mmapFile falls back to reading the whole file on Windows, where the standard
// library has no mmap. This keeps builds cross-platform; memory use is higher
// but functional.
func mmapFile(path string) ([]byte, func(), error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, err
	}
	defer f.Close()
	data, err := io.ReadAll(f)
	if err != nil {
		return nil, nil, err
	}
	return data, func() {}, nil
}
