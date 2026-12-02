package gguf

import (
	"encoding/binary"
	"errors"
	"math"
)

// DequantRow dequantizes a single row of tensor t into out.
// out must have length >= t.NumCols().
func DequantRow(t *Tensor, row int, out []float32) error {
	cols := int(t.NumCols())
	if len(out) < cols {
		return errors.New("gguf: dequant buffer too small")
	}
	switch t.Type {
	case TypeF32:
		copy(out[:cols], float32s(t.Data[row*cols*4:row*cols*4+cols*4]))
		return nil
	case TypeF16:
		b := t.Data[row*cols*2 : row*cols*2+cols*2]
		for i := 0; i < cols; i++ {
			out[i] = fp16ToF32(binary.LittleEndian.Uint16(b[i*2 : i*2+2]))
		}
		return nil
	case TypeQ8_0, TypeQ4_0, TypeQ4_1, TypeQ5_0, TypeQ5_1:
		bi := quantInfo[t.Type]
		nb := cols / bi.blockSize
		if cols%bi.blockSize != 0 {
			nb++
		}
		rowStride := nb * bi.blockBytes
		block := t.Data[row*rowStride : row*rowStride+rowStride]
		for i := 0; i < nb; i++ {
			dequantBlock(block[i*bi.blockBytes:(i+1)*bi.blockBytes], t.Type, out[i*bi.blockSize:])
		}
		return nil
	case TypeQ2_K, TypeQ3_K, TypeQ4_K, TypeQ5_K, TypeQ6_K, TypeQ8_K:
		bi := quantInfo[t.Type]
		nb := cols / bi.blockSize
		if cols%bi.blockSize != 0 {
			nb++
		}
		rowStride := nb * bi.blockBytes
		block := t.Data[row*rowStride : row*rowStride+rowStride]
		for i := 0; i < nb; i++ {
			dequantBlock(block[i*bi.blockBytes:(i+1)*bi.blockBytes], t.Type, out[i*bi.blockSize:])
		}
		return nil
	}
	return errors.New("gguf: unsupported tensor type for dequant")
}

func float32s(b []byte) []float32 {
	out := make([]float32, len(b)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[i*4 : i*4+4]))
	}
	return out
}

func fp16ToF32(h uint16) float32 {
	sign := uint32(h>>15) & 1
	exp := uint32(h>>10) & 0x1F
	frac := uint32(h) & 0x3FF
	var bits uint32
	if exp == 0 {
		if frac == 0 {
			bits = sign << 31
		} else {
			// subnormal
			e := uint32(127 - 15 + 1)
			for frac&0x400 == 0 {
				frac <<= 1
				e--
			}
			frac &= 0x3FF
			bits = (sign << 31) | (e << 23) | (frac << 13)
		}
	} else if exp == 0x1F {
		bits = (sign << 31) | (0xFF << 23) | (frac << 13)
	} else {
		bits = (sign << 31) | ((exp - 15 + 127) << 23) | (frac << 13)
	}
	return math.Float32frombits(bits)
}

// dequantBlock dequantizes a single block into out (>= blockSize floats).
func dequantBlock(b []byte, typ uint32, out []float32) {
	le := binary.LittleEndian
	switch typ {
	case TypeQ4_0:
		d := fp16ToF32(le.Uint16(b[0:2]))
		q := b[2:18]
		for j := 0; j < 16; j++ {
			out[j] = float32(int32(q[j]&0x0F)-8) * d
			out[j+16] = float32(int32(q[j]>>4)-8) * d
		}
	case TypeQ4_1:
		d := fp16ToF32(le.Uint16(b[0:2]))
		m := fp16ToF32(le.Uint16(b[2:4]))
		q := b[4:20]
		for j := 0; j < 16; j++ {
			out[j] = float32(q[j]&0x0F)*d + m
			out[j+16] = float32(q[j]>>4)*d + m
		}
	case TypeQ5_0:
		d := fp16ToF32(le.Uint16(b[0:2]))
		qh := le.Uint32(b[2:6])
		q := b[6:22]
		for j := 0; j < 16; j++ {
			xh0 := ((qh >> uint(j)) << 4) & 0x10
			xh1 := (qh >> uint(j+12)) & 0x10
			out[j] = float32(int32((q[j]&0x0F)|uint8(xh0))-16) * d
			out[j+16] = float32(int32((q[j]>>4)|uint8(xh1))-16) * d
		}
	case TypeQ5_1:
		d := fp16ToF32(le.Uint16(b[0:2]))
		m := fp16ToF32(le.Uint16(b[2:4]))
		qh := le.Uint32(b[4:8])
		q := b[8:24]
		for j := 0; j < 16; j++ {
			xh0 := ((qh >> uint(j)) << 4) & 0x10
			xh1 := (qh >> uint(j+12)) & 0x10
			out[j] = float32((q[j]&0x0F)|uint8(xh0))*d + m
			out[j+16] = float32((q[j]>>4)|uint8(xh1))*d + m
		}
	case TypeQ8_0:
		d := fp16ToF32(le.Uint16(b[0:2]))
		q := b[2:34]
		for j := 0; j < 32; j++ {
			out[j] = float32(int8(q[j])) * d
		}
	case TypeQ2_K:
		d := fp16ToF32(le.Uint16(b[0:2]))
		min := fp16ToF32(le.Uint16(b[2:4]))
		sc := b[4:20]
		qs := b[20:84]
		is := 0
		for n := 0; n < 256; n += 128 {
			shift := 0
			for j := 0; j < 4; j++ {
				s := sc[is]
				is++
				dl := d * float32(s&0x0F)
				ml := min * float32(s>>4)
				for l := 0; l < 16; l++ {
					out[n+j*32+l] = dl*float32(int8((qs[l]>>uint(shift))&3)) - ml
				}
				s = sc[is]
				is++
				dl = d * float32(s&0x0F)
				ml = min * float32(s>>4)
				for l := 0; l < 16; l++ {
					out[n+j*32+16+l] = dl*float32(int8((qs[l+16]>>uint(shift))&3)) - ml
				}
				shift += 2
			}
			qs = qs[32:]
		}
	case TypeQ3_K:
		dAll := fp16ToF32(le.Uint16(b[0:2]))
		qs := b[2:66]
		hm := b[66:98]
		scb := b[98:110]
		var aux [4]uint32
		for i := 0; i < 3; i++ {
			aux[i] = le.Uint32(scb[i*4 : i*4+4])
		}
		var s [4]int8
		kmask1 := uint32(0x03030303)
		kmask2 := uint32(0x0f0f0f0f)
		tmp := aux[2]
		s[0] = int8((aux[0] & kmask2) | ((tmp & kmask1) << 4))
		s[1] = int8((aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4))
		s[2] = int8(((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4))
		s[3] = int8(((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4))
		is := 0
		m := byte(1)
		for n := 0; n < 256; n += 128 {
			shift := 0
			for j := 0; j < 4; j++ {
				dl := dAll * float32(s[is]-32)
				is++
				for l := 0; l < 16; l++ {
					sub := int8(0)
					if hm[l]&m == 0 {
						sub = 4
					}
					out[n+j*32+l] = dl * (float32(int8((qs[l]>>uint(shift))&3)) - float32(sub))
				}
				dl = dAll * float32(s[is]-32)
				is++
				for l := 0; l < 16; l++ {
					sub := int8(0)
					if hm[l+16]&m == 0 {
						sub = 4
					}
					out[n+j*32+16+l] = dl * (float32(int8((qs[l+16]>>uint(shift))&3)) - float32(sub))
				}
				shift += 2
				m <<= 1
			}
			qs = qs[32:]
		}
	case TypeQ4_K:
		d := fp16ToF32(le.Uint16(b[0:2]))
		min := fp16ToF32(le.Uint16(b[2:4]))
		sc := b[4:16]
		q := b[16:144]
		is := 0
		for j := 0; j < 256; j += 64 {
			var sc0, m0 uint8
			getScaleMinK4(is, sc, &sc0, &m0)
			d1 := d * float32(sc0)
			m1 := min * float32(m0)
			var sc1, m1b uint8
			getScaleMinK4(is+1, sc, &sc1, &m1b)
			d2 := d * float32(sc1)
			m2 := min * float32(m1b)
			for l := 0; l < 32; l++ {
				out[j+l] = d1*float32(q[l]&0x0F) - m1
			}
			for l := 0; l < 32; l++ {
				out[j+32+l] = d2*float32(q[l]>>4) - m2
			}
			q = q[32:]
			is += 2
		}
	case TypeQ5_K:
		d := fp16ToF32(le.Uint16(b[0:2]))
		min := fp16ToF32(le.Uint16(b[2:4]))
		sc := b[4:16]
		qh := b[16:48]
		ql := b[48:176]
		is := 0
		u1 := byte(1)
		u2 := byte(2)
		for j := 0; j < 256; j += 64 {
			var sc0, m0 uint8
			getScaleMinK4(is, sc, &sc0, &m0)
			d1 := d * float32(sc0)
			m1 := min * float32(m0)
			var sc1, m1b uint8
			getScaleMinK4(is+1, sc, &sc1, &m1b)
			d2 := d * float32(sc1)
			m2 := min * float32(m1b)
			for l := 0; l < 32; l++ {
				hi := byte(0)
				if qh[l]&u1 != 0 {
					hi = 16
				}
				out[j+l] = d1*float32((ql[l]&0x0F)+hi) - m1
			}
			for l := 0; l < 32; l++ {
				hi := byte(0)
				if qh[l]&u2 != 0 {
					hi = 16
				}
				out[j+32+l] = d2*float32((ql[l]>>4)+hi) - m2
			}
			ql = ql[32:]
			is += 2
			u1 <<= 2
			u2 <<= 2
		}
	case TypeQ6_K:
		// block_q6_K: ql[128] | qh[64] | scales[16] int8 | d(ggml_half)
		d := fp16ToF32(le.Uint16(b[208:210]))
		ql := b[0:128]
		qh := b[128:192]
		sc := b[192:208]
		for n := 0; n < 256; n += 128 {
			for l := 0; l < 32; l++ {
				is := l / 16
				q1 := int8((ql[l]&0x0F)|((qh[l]>>0)&3)<<4) - 32
				q2 := int8((ql[l+32]&0x0F)|((qh[l]>>2)&3)<<4) - 32
				q3 := int8((ql[l]>>4)|((qh[l]>>4)&3)<<4) - 32
				q4 := int8((ql[l+32]>>4)|((qh[l]>>6)&3)<<4) - 32
				out[n+l] = d * float32(sc[is+0]) * float32(q1)
				out[n+l+32] = d * float32(sc[is+2]) * float32(q2)
				out[n+l+64] = d * float32(sc[is+4]) * float32(q3)
				out[n+l+96] = d * float32(sc[is+6]) * float32(q4)
			}
			ql = ql[64:]
			qh = qh[32:]
			sc = sc[8:]
		}
	case TypeQ8_K:
		d := math.Float32frombits(le.Uint32(b[0:4]))
		qs := b[4 : 4+256]
		for j := 0; j < 256; j++ {
			out[j] = float32(int8(qs[j])) * d
		}
	}
}

func getScaleMinK4(j int, q []byte, d, m *byte) {
	if j < 4 {
		*d = q[j] & 63
		*m = q[j+4] & 63
	} else {
		*d = (q[j+4] & 0x0F) | ((q[j-4] >> 6) << 4)
		*m = (q[j+4] >> 4) | ((q[j] >> 6) << 4)
	}
}

// DequantizeAll dequantizes an entire tensor into a []float32 (mainly for tests).
func DequantizeAll(t *Tensor) ([]float32, error) {
	out := make([]float32, t.Elements())
	rows := int(t.NumRows())
	for r := 0; r < rows; r++ {
		if err := DequantRow(t, r, out[r*int(t.NumCols()):]); err != nil {
			return nil, err
		}
	}
	return out, nil
}
