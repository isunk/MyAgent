package llm

import (
	"math"
	"testing"
)

// TestGDNStep verifies the delta-rule recurrence against a hand computation.
func TestGDNStep(t *testing.T) {
	st := &qwen35State{}
	sv := 4
	st.params.SV = sv
	// state transposed: row j = column j of S, 4x4 for head 0
	state := make([]float32, 4*sv*sv)
	// S initial: S[i][j] = i*10+j
	for i := 0; i < sv; i++ {
		for j := 0; j < sv; j++ {
			state[j*sv+i] = float32(i*10 + j) // row j = column j
		}
	}
	k := []float32{1, 2, 3, 4}
	v := []float32{5, 6, 7, 8}
	q := []float32{1, 0, 0, 0}
	gate := float32(0.5) // decay = exp(0.5)
	beta := float32(0.8)
	attnOut := make([]float32, sv)

	// Reference computation (non-transposed S)
	S := make([][]float32, sv)
	for i := 0; i < sv; i++ {
		S[i] = make([]float32, sv)
		for j := 0; j < sv; j++ {
			S[i][j] = float32(i*10 + j)
		}
	}
	// decay
	for i := 0; i < sv; i++ {
		for j := 0; j < sv; j++ {
			S[i][j] *= float32(math.Exp(float64(gate)))
		}
	}
	// delta[j] = (v[j] - sum_i S[i][j]*k[i])*beta
	delta := make([]float32, sv)
	for j := 0; j < sv; j++ {
		sum := float32(0)
		for i := 0; i < sv; i++ {
			sum += S[i][j] * k[i]
		}
		delta[j] = (v[j] - sum) * beta
	}
	// S[i][j] += k[i]*delta[j]
	for i := 0; i < sv; i++ {
		for j := 0; j < sv; j++ {
			S[i][j] += k[i] * delta[j]
		}
	}
	// attn_out[j] = sum_i S[i][j]*q[i]*scale
	scale := float32(1.0 / math.Sqrt(float64(sv)))
	want := make([]float32, sv)
	for j := 0; j < sv; j++ {
		sum := float32(0)
		for i := 0; i < sv; i++ {
			sum += S[i][j] * q[i]
		}
		want[j] = sum * scale
	}

	st.gdnStep(state, 0, q, k, v, gate, beta, attnOut)
	for j := 0; j < sv; j++ {
		if math.Abs(float64(attnOut[j]-want[j])) > 1e-5 {
			t.Fatalf("attnOut[%d]=%v want %v", j, attnOut[j], want[j])
		}
	}
	// verify state
	for i := 0; i < sv; i++ {
		for j := 0; j < sv; j++ {
			if math.Abs(float64(state[j*sv+i]-S[i][j])) > 1e-5 {
				t.Fatalf("state[%d][%d]=%v want %v", i, j, state[j*sv+i], S[i][j])
			}
		}
	}
}

// TestIMROPE checks the interleaved MRoPE produces expected rotation for pure text.
func TestIMROPE(t *testing.T) {
	st := &qwen35State{}
	st.params.RopeSections = [4]int{11, 11, 10, 0}
	st.params.RopeDim = 64
	freqBase := float32(10000)
	x := make([]float32, 128)
	for i := range x {
		x[i] = float32(i + 1)
	}
	st.imrope(x, 5, freqBase)

	// For a text-only IMROPE: sector=(i0/2)%32, is_imrope so:
	// sector%3==0 -> theta_t (position), else 0.
	thetaScale := float32(math.Pow(float64(freqBase), -2.0/64.0))
	thetaT := float32(5)
	for i0 := 0; i0 < 64; i0 += 2 {
		sector := (i0 / 2) % 32
		var theta float32
		if sector%3 == 0 && sector < 33 {
			theta = thetaT
		}
		c := float32(math.Cos(float64(theta)))
		s := float32(math.Sin(float64(theta)))
		a := float32(i0 + 1)
		b := float32(i0 + 2)
		wantA := a*c - b*s
		wantB := a*s + b*c
		if math.Abs(float64(x[i0]-wantA)) > 1e-3 || math.Abs(float64(x[i0+1]-wantB)) > 1e-3 {
			t.Fatalf("i0=%d got (%v,%v) want (%v,%v)", i0, x[i0], x[i0+1], wantA, wantB)
		}
		thetaT *= thetaScale
	}
}
