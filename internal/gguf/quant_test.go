package gguf

import (
	"encoding/binary"
	"math"
	"testing"
)

func TestDequantRowF32(t *testing.T) {
	data := make([]byte, 16)
	for i := 0; i < 4; i++ {
		binary.LittleEndian.PutUint32(data[i*4:], math.Float32bits(float32(i+1)))
	}
	tens := &Tensor{Name: "x", Shape: []uint64{4, 1}, Type: TypeF32, Data: data}
	out := make([]float32, 4)
	if err := DequantRow(tens, 0, out); err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 4; i++ {
		if out[i] != float32(i+1) {
			t.Errorf("out[%d]=%v", i, out[i])
		}
	}
}

func TestDequantRowF16(t *testing.T) {
	data := make([]byte, 4)
	binary.LittleEndian.PutUint16(data[0:2], fp16bits(1.0))
	binary.LittleEndian.PutUint16(data[2:4], fp16bits(-2.0))
	tens := &Tensor{Name: "x", Shape: []uint64{2, 1}, Type: TypeF16, Data: data}
	out := make([]float32, 2)
	if err := DequantRow(tens, 0, out); err != nil {
		t.Fatal(err)
	}
	if out[0] != 1.0 || out[1] != -2.0 {
		t.Errorf("got %v", out)
	}
}

func TestDequantRowQ8_0(t *testing.T) {
	// one block: d=0.5, qs = [1..32] (int8)
	data := make([]byte, 34)
	binary.LittleEndian.PutUint16(data[0:2], fp16bits(0.5))
	for i := 0; i < 32; i++ {
		data[2+i] = byte(i + 1)
	}
	tens := &Tensor{Name: "x", Shape: []uint64{32, 1}, Type: TypeQ8_0, Data: data}
	out := make([]float32, 32)
	if err := DequantRow(tens, 0, out); err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 32; i++ {
		if out[i] != 0.5*float32(i+1) {
			t.Errorf("out[%d]=%v", i, out[i])
		}
	}
}

func TestDequantRowQ4_0(t *testing.T) {
	// block with d=1, all values = 1: nibble = 9 (9-8=1)
	data := make([]byte, 18)
	binary.LittleEndian.PutUint16(data[0:2], fp16bits(1.0))
	for i := 0; i < 16; i++ {
		data[2+i] = 0x99 // low=9, high=9
	}
	tens := &Tensor{Name: "x", Shape: []uint64{32, 1}, Type: TypeQ4_0, Data: data}
	out := make([]float32, 32)
	if err := DequantRow(tens, 0, out); err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 32; i++ {
		if out[i] != 1.0 {
			t.Errorf("out[%d]=%v", i, out[i])
		}
	}
}

func TestDequantRowQ6_K(t *testing.T) {
	// block_q6_K: ql[128] | qh[64] | scales[16] int8 | d(fp16 @208)
	// q=48 (6-bit) => value = (48-32)*d*sc = 16*0.5*1 = 8 for all 256 elems.
	data := make([]byte, 210)
	binary.LittleEndian.PutUint16(data[208:210], fp16bits(0.5))
	for i := 0; i < 128; i++ {
		data[i] = 0x00 // low4 of both packed quants = 0
	}
	for i := 128; i < 192; i++ {
		data[i] = 0xFF // high2 of each packed quant = 3 -> 3<<4 = 48
	}
	for i := 192; i < 208; i++ {
		data[i] = 1 // int8 scale = 1
	}
	tens := &Tensor{Name: "x", Shape: []uint64{256, 1}, Type: TypeQ6_K, Data: data}
	out := make([]float32, 256)
	if err := DequantRow(tens, 0, out); err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 256; i++ {
		if out[i] != 8.0 {
			t.Errorf("out[%d]=%v want 8", i, out[i])
		}
	}
}

func TestBlockSizes(t *testing.T) {
	cases := map[uint32]int{
		TypeQ4_0: 18, TypeQ4_1: 20, TypeQ5_0: 22, TypeQ5_1: 24,
		TypeQ8_0: 34, TypeQ2_K: 84, TypeQ3_K: 110, TypeQ4_K: 144,
		TypeQ5_K: 176, TypeQ6_K: 210, TypeQ8_K: 292,
	}
	for typ, want := range cases {
		if got := quantInfo[typ].blockBytes; got != want {
			t.Errorf("type %d blockBytes=%d want %d", typ, got, want)
		}
	}
}

func fp16bits(v float32) uint16 {
	// simple fp32->fp16 via conversion (only used for small integers in tests)
	bits := math.Float32bits(v)
	sign := uint16(bits>>31) & 1
	exp := int((bits>>23)&0xFF) - 127 + 15
	frac := (bits >> 13) & 0x3FF
	if exp <= 0 {
		return sign << 15
	}
	if exp >= 0x1F {
		return (sign << 15) | 0x7C00
	}
	return (sign << 15) | (uint16(exp) << 10) | uint16(frac)
}
