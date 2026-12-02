// Package gguf implements a minimal reader for the GGUF model file format
// (used by llama.cpp and the Qwen family of GGUF releases) plus scalar
// dequantization kernels for the common quantization types.
//
// The implementation is pure Go with no external dependencies so that the
// final binary can be a single static, cross-platform executable.
package gguf

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
)

// Magic is the GGUF magic number ("GGUF" as little-endian uint32).
const Magic = 0x46554747

// GGML tensor data types used inside GGUF files.
const (
	TypeF32  = 0
	TypeF16  = 1
	TypeQ4_0 = 2
	TypeQ4_1 = 3
	TypeQ5_0 = 6
	TypeQ5_1 = 7
	TypeQ8_0 = 8
	TypeQ2_K = 10
	TypeQ3_K = 11
	TypeQ4_K = 12
	TypeQ5_K = 13
	TypeQ6_K = 14
	TypeQ8_K = 15
)

// GGUF metadata value types.
const (
	ValUint8   = 0
	ValInt8    = 1
	ValUint16  = 2
	ValInt16   = 3
	ValUint32  = 4
	ValInt32   = 5
	ValFloat32 = 6
	ValBool    = 7
	ValString  = 8
	ValArray   = 9
	ValUint64  = 10
	ValInt64   = 11
	ValFloat64 = 12
)

type blockInfo struct {
	blockSize  int
	blockBits  int
	blockBytes int
}

var quantInfo = map[uint32]blockInfo{
	TypeQ4_0: {32, 4, 18},
	TypeQ4_1: {32, 4, 20},
	TypeQ5_0: {32, 5, 22},
	TypeQ5_1: {32, 5, 24},
	TypeQ8_0: {32, 8, 34},
	TypeQ2_K: {256, 2, 84},
	TypeQ3_K: {256, 3, 110},
	TypeQ4_K: {256, 4, 144},
	TypeQ5_K: {256, 5, 176},
	TypeQ6_K: {256, 6, 210},
	TypeQ8_K: {256, 8, 292},
}

// Tensor is a named tensor with its raw (still quantized) data.
type Tensor struct {
	Name   string
	Shape  []uint64 // GGML order: shape[0] is the innermost (columns)
	Type   uint32
	Data   []byte
	Offset uint64
}

// NumRows returns the number of rows (shape[1] or 1).
func (t *Tensor) NumRows() uint64 {
	if len(t.Shape) > 1 {
		return t.Shape[1]
	}
	return 1
}

// NumCols returns the number of columns (shape[0] or 1).
func (t *Tensor) NumCols() uint64 {
	if len(t.Shape) > 0 {
		return t.Shape[0]
	}
	return 1
}

// Elements returns the total number of elements.
func (t *Tensor) Elements() uint64 {
	n := uint64(1)
	for _, s := range t.Shape {
		n *= s
	}
	return n
}

// IsFloat reports whether the tensor is stored as F32 or F16.
func (t *Tensor) IsFloat() bool { return t.Type == TypeF32 || t.Type == TypeF16 }

// Model is a parsed GGUF file.
type Model struct {
	Version  uint32
	Metadata map[string]Value
	Tensors  map[string]*Tensor
	Order    []string // tensor names in file order
	close    func()   // releases the underlying memory mapping (may be nil)
	DataOffset int64
}

// Close releases any resources held by the model (e.g. a memory mapping).
func (m *Model) Close() {
	if m != nil && m.close != nil {
		m.close()
		m.close = nil
	}
}

// Value is a decoded metadata value.
type Value struct {
	Type uint32
	Num  uint64
	Str  string
	Arr  []Value
}

// AsString returns the string value if the value is a string.
func (v Value) AsString() string {
	if v.Type == ValString {
		return v.Str
	}
	return ""
}

// AsFloat returns the value as a float64 (best effort).
func (v Value) AsFloat() float64 {
	switch v.Type {
	case ValFloat32:
		return float64(math.Float32frombits(uint32(v.Num)))
	case ValFloat64:
		return math.Float64frombits(v.Num)
	case ValUint8, ValInt8, ValUint16, ValInt16, ValUint32, ValInt32, ValUint64, ValInt64, ValBool:
		return float64(v.Num)
	}
	return 0
}

// AsInt returns the value as an int64 (best effort).
func (v Value) AsInt() int64 {
	switch v.Type {
	case ValFloat32:
		return int64(math.Float32frombits(uint32(v.Num)))
	case ValFloat64:
		return int64(math.Float64frombits(v.Num))
	case ValInt8, ValInt16, ValInt32, ValInt64:
		return int64(int64(v.Num) << (64 - 8*4) >> (64 - 8*4)) // sign-extend from 64 bits stored
	default:
		return int64(v.Num)
	}
}

// AsStringArray returns the array elements as strings (best effort).
func (v Value) AsStringArray() []string {
	if v.Type != ValArray {
		return nil
	}
	out := make([]string, 0, len(v.Arr))
	for _, e := range v.Arr {
		if e.Type == ValString {
			out = append(out, e.Str)
		}
	}
	return out
}

// AsFloatArray returns the array elements as float64s (best effort).
func (v Value) AsFloatArray() []float64 {
	if v.Type != ValArray {
		return nil
	}
	out := make([]float64, 0, len(v.Arr))
	for _, e := range v.Arr {
		out = append(out, e.AsFloat())
	}
	return out
}

// AsIntArray returns the array elements as int64s (best effort).
func (v Value) AsIntArray() []int64 {
	if v.Type != ValArray {
		return nil
	}
	out := make([]int64, 0, len(v.Arr))
	for _, e := range v.Arr {
		out = append(out, e.AsInt())
	}
	return out
}

// ParseFile parses a GGUF file from disk, memory-mapping it where possible so
// large models do not need to be fully resident in RAM at once.
func ParseFile(path string) (*Model, error) {
	data, closer, err := mmapFile(path)
	if err != nil {
		return nil, err
	}
	m, err := parse(data, int64(len(data)), closer)
	if err != nil && closer != nil {
		closer()
	}
	return m, err
}

// Parse parses a GGUF model from an in-memory byte slice.
func Parse(data []byte, totalSize int64) (*Model, error) {
	return parse(data, totalSize, nil)
}

func parse(data []byte, totalSize int64, closer func()) (*Model, error) {
	if len(data) < 24 {
		return nil, errors.New("gguf: file too small")
	}
	le := binary.LittleEndian
	if le.Uint32(data[0:4]) != Magic {
		return nil, errors.New("gguf: bad magic (not a GGUF file)")
	}
	m := &Model{
		Metadata: make(map[string]Value),
		Tensors:  make(map[string]*Tensor),
		close:    closer,
	}
	m.Version = le.Uint32(data[4:8])
	if m.Version < 2 || m.Version > 3 {
		return nil, fmt.Errorf("gguf: unsupported version %d", m.Version)
	}
	tensorCount := le.Uint64(data[8:16])
	kvCount := le.Uint64(data[16:24])

	pos := 24

	// Metadata.
	for i := uint64(0); i < kvCount; i++ {
		key, n, err := readString(data, pos)
		if err != nil {
			return nil, err
		}
		pos = n
		val, n, err := readValue(data, pos)
		if err != nil {
			return nil, err
		}
		pos = n
		m.Metadata[key] = val
	}

	// Tensor infos.
	for i := uint64(0); i < tensorCount; i++ {
		name, n, err := readString(data, pos)
		if err != nil {
			return nil, err
		}
		pos = n
		if pos+12 > len(data) {
			return nil, errors.New("gguf: truncated tensor header")
		}
		nDims := le.Uint32(data[pos : pos+4])
		pos += 4
		if int(nDims) > 4 {
			return nil, fmt.Errorf("gguf: tensor %q has %d dims", name, nDims)
		}
		dims := make([]uint64, nDims)
		for d := 0; d < int(nDims); d++ {
			dims[d] = le.Uint64(data[pos : pos+8])
			pos += 8
		}
		typ := le.Uint32(data[pos : pos+4])
		pos += 4
		off := le.Uint64(data[pos : pos+8])
		pos += 8
		m.Order = append(m.Order, name)
		m.Tensors[name] = &Tensor{Name: name, Shape: dims, Type: typ, Offset: off}
	}

	// Tensor data begins after all headers. Some writers align the data
	// section (commonly 32 bytes) so the exact start is best derived from
	// the file size minus the total tensor data size; fall back to the
	// header position when the sizes do not line up (no padding).
	totalData := int64(0)
	for _, name := range m.Order {
		t := m.Tensors[name]
		bytesPerElem, err := TypeSize(t.Type)
		if err != nil {
			return nil, fmt.Errorf("gguf: tensor %q: %w", name, err)
		}
		totalData += int64(math.Round(float64(t.Elements()) * bytesPerElem))
	}
	dataOffset := int64(len(data)) - totalData
	if dataOffset < int64(pos) {
		dataOffset = int64(pos)
	}
	m.DataOffset = dataOffset
	for _, name := range m.Order {
		t := m.Tensors[name]
		bytesPerElem, err := TypeSize(t.Type)
		if err != nil {
			return nil, fmt.Errorf("gguf: tensor %q: %w", name, err)
		}
		sz := int64(float64(t.Elements()) * bytesPerElem)
		start := dataOffset + int64(t.Offset)
		if start < 0 || start+sz > int64(len(data)) {
			return nil, fmt.Errorf("gguf: tensor %q data out of range", name)
		}
		t.Data = data[start : start+sz]
	}

	return m, nil
}

// TypeSize returns the bytes per element for a GGML tensor type.
func TypeSize(typ uint32) (float64, error) {
	switch typ {
	case TypeF32:
		return 4, nil
	case TypeF16:
		return 2, nil
	case TypeQ8_0:
		return 34.0 / 32.0, nil
	case TypeQ4_0:
		return 18.0 / 32.0, nil
	case TypeQ4_1:
		return 20.0 / 32.0, nil
	case TypeQ5_0:
		return 22.0 / 32.0, nil
	case TypeQ5_1:
		return 24.0 / 32.0, nil
	case TypeQ2_K:
		return 84.0 / 256.0, nil
	case TypeQ3_K:
		return 110.0 / 256.0, nil
	case TypeQ4_K:
		return 144.0 / 256.0, nil
	case TypeQ5_K:
		return 176.0 / 256.0, nil
	case TypeQ6_K:
		return 210.0 / 256.0, nil
	case TypeQ8_K:
		return 292.0 / 256.0, nil
	}
	return 0, fmt.Errorf("unsupported tensor type %d", typ)
}

// BlockSize returns the block size for a quantization type.
func BlockSize(typ uint32) int {
	if bi, ok := quantInfo[typ]; ok {
		return bi.blockSize
	}
	if typ == TypeF32 || typ == TypeF16 {
		return 1
	}
	return 0
}

func readString(data []byte, pos int) (string, int, error) {
	if pos+8 > len(data) {
		return "", 0, errors.New("gguf: truncated string length")
	}
	n := binary.LittleEndian.Uint64(data[pos : pos+8])
	pos += 8
	if pos+int(n) > len(data) {
		return "", 0, errors.New("gguf: truncated string")
	}
	return string(data[pos : pos+int(n)]), pos + int(n), nil
}

func readValue(data []byte, pos int) (Value, int, error) {
	if pos+4 > len(data) {
		return Value{}, 0, errors.New("gguf: truncated value type")
	}
	typ := binary.LittleEndian.Uint32(data[pos : pos+4])
	pos += 4
	le := binary.LittleEndian
	switch typ {
	case ValUint8, ValInt8:
		if pos+1 > len(data) {
			return Value{}, 0, errors.New("gguf: truncated int8")
		}
		return Value{Type: typ, Num: uint64(data[pos])}, pos + 1, nil
	case ValUint16, ValInt16:
		if pos+2 > len(data) {
			return Value{}, 0, errors.New("gguf: truncated int16")
		}
		return Value{Type: typ, Num: uint64(le.Uint16(data[pos : pos+2]))}, pos + 2, nil
	case ValUint32, ValInt32, ValFloat32:
		if pos+4 > len(data) {
			return Value{}, 0, errors.New("gguf: truncated int32")
		}
		return Value{Type: typ, Num: uint64(le.Uint32(data[pos : pos+4]))}, pos + 4, nil
	case ValUint64, ValInt64, ValFloat64:
		if pos+8 > len(data) {
			return Value{}, 0, errors.New("gguf: truncated int64")
		}
		return Value{Type: typ, Num: le.Uint64(data[pos : pos+8])}, pos + 8, nil
	case ValBool:
		if pos+1 > len(data) {
			return Value{}, 0, errors.New("gguf: truncated bool")
		}
		return Value{Type: typ, Num: uint64(data[pos])}, pos + 1, nil
	case ValString:
		s, np, err := readString(data, pos)
		if err != nil {
			return Value{}, 0, err
		}
		return Value{Type: typ, Str: s}, np, nil
	case ValArray:
		if pos+4 > len(data) {
			return Value{}, 0, errors.New("gguf: truncated array type")
		}
		elemType := le.Uint32(data[pos : pos+4])
		pos += 4
		if pos+8 > len(data) {
			return Value{}, 0, errors.New("gguf: truncated array length")
		}
		n := le.Uint64(data[pos : pos+8])
		pos += 8
		arr := make([]Value, 0, n)
		for i := uint64(0); i < n; i++ {
			// Array elements are stored without their own type tag.
			v, np, err := readValueTyped(data, pos, elemType)
			if err != nil {
				return Value{}, 0, err
			}
			pos = np
			arr = append(arr, v)
		}
		return Value{Type: typ, Arr: arr}, pos, nil
	}
	return Value{}, 0, fmt.Errorf("gguf: unknown value type %d", typ)
}

func readValueTyped(data []byte, pos int, typ uint32) (Value, int, error) {
	le := binary.LittleEndian
	switch typ {
	case ValUint8, ValInt8:
		return Value{Type: typ, Num: uint64(data[pos])}, pos + 1, nil
	case ValUint16, ValInt16:
		return Value{Type: typ, Num: uint64(le.Uint16(data[pos : pos+2]))}, pos + 2, nil
	case ValUint32, ValInt32, ValFloat32:
		return Value{Type: typ, Num: uint64(le.Uint32(data[pos : pos+4]))}, pos + 4, nil
	case ValUint64, ValInt64, ValFloat64:
		return Value{Type: typ, Num: le.Uint64(data[pos : pos+8])}, pos + 8, nil
	case ValBool:
		return Value{Type: typ, Num: uint64(data[pos])}, pos + 1, nil
	case ValString:
		s, np, err := readString(data, pos)
		if err != nil {
			return Value{}, 0, err
		}
		return Value{Type: typ, Str: s}, np, nil
	}
	return Value{}, 0, fmt.Errorf("gguf: unknown array element type %d", typ)
}
