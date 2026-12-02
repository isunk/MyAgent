//go:build unix

package gguf

import (
	"os"
	"syscall"
)

// mmapFile maps the file into memory for zero-copy access. The returned closer
// unmaps the region. File-backed pages are reclaimable under memory pressure,
// so large models need not be fully resident in RAM.
func mmapFile(path string) ([]byte, func(), error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, err
	}
	st, err := f.Stat()
	if err != nil {
		f.Close()
		return nil, nil, err
	}
	if st.Size() == 0 {
		f.Close()
		return []byte{}, func() {}, nil
	}
	data, err := syscall.Mmap(int(f.Fd()), 0, int(st.Size()), syscall.PROT_READ, syscall.MAP_SHARED)
	if err != nil {
		f.Close()
		return nil, nil, err
	}
	closer := func() {
		syscall.Munmap(data)
		f.Close()
	}
	return data, closer, nil
}
