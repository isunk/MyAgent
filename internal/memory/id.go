package memory

import (
	"crypto/rand"
	"encoding/hex"
)

func newID() string {
	var b [8]byte
	if _, err := rand.Read(b[:]); err != nil {
		return hex.EncodeToString([]byte("0000000000000000"))
	}
	return hex.EncodeToString(b[:])
}
