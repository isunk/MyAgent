package llm

import (
	"math"
	"math/rand"
	"sort"
)

// SamplerConfig controls token sampling.
type SamplerConfig struct {
	Temperature   float32
	TopP          float32
	TopK          int
	RepeatPenalty float32
	RepeatLastN   int
	Seed          int64
}

// DefaultSampler returns a sensible default sampling configuration.
func DefaultSampler() SamplerConfig {
	return SamplerConfig{
		Temperature:   0.7,
		TopP:          0.9,
		TopK:          40,
		RepeatPenalty: 1.1,
		RepeatLastN:   256,
		Seed:          rand.Int63(),
	}
}

// Sampler samples the next token from logits.
type Sampler struct {
	cfg    SamplerConfig
	rng    *rand.Rand
	tokens []int
}

// NewSampler creates a sampler.
func NewSampler(cfg SamplerConfig) *Sampler {
	if cfg.Temperature <= 0 {
		cfg.Temperature = 0.7
	}
	if cfg.TopP <= 0 || cfg.TopP > 1 {
		cfg.TopP = 0.9
	}
	if cfg.TopK <= 0 {
		cfg.TopK = 40
	}
	if cfg.RepeatPenalty <= 0 {
		cfg.RepeatPenalty = 1.0
	}
	if cfg.RepeatLastN <= 0 {
		cfg.RepeatLastN = 256
	}
	if cfg.Seed == 0 {
		cfg.Seed = rand.Int63()
	}
	return &Sampler{cfg: cfg, rng: rand.New(rand.NewSource(cfg.Seed))}
}

// Sample selects the next token id from raw logits.
func (s *Sampler) Sample(logits []float32, lastTokens []int) int {
	n := len(logits)
	if n == 0 {
		return 0
	}
	work := make([]float32, n)
	copy(work, logits)

	// repeat penalty
	if s.cfg.RepeatPenalty != 1.0 {
		start := 0
		if len(lastTokens) > s.cfg.RepeatLastN {
			start = len(lastTokens) - s.cfg.RepeatLastN
		}
		for _, id := range lastTokens[start:] {
			if id >= 0 && id < n {
				if work[id] > 0 {
					work[id] /= s.cfg.RepeatPenalty
				} else {
					work[id] *= s.cfg.RepeatPenalty
				}
			}
		}
	}

	// temperature
	if s.cfg.Temperature != 1.0 {
		invT := 1.0 / s.cfg.Temperature
		for i := range work {
			work[i] *= invT
		}
	}

	// top-k
	if s.cfg.TopK < n {
		// find k-th largest
		k := s.cfg.TopK
		idx := topKIndices(work, k)
		threshold := work[idx[len(idx)-1]]
		for i := range work {
			if work[i] < threshold {
				work[i] = -math.MaxFloat32
			}
		}
	}

	// softmax
	mx := work[0]
	for i := 1; i < n; i++ {
		if work[i] > mx {
			mx = work[i]
		}
	}
	sum := 0.0
	for i := range work {
		work[i] = float32(math.Exp(float64(work[i] - mx)))
		sum += float64(work[i])
	}
	invSum := 1.0 / sum
	for i := range work {
		work[i] *= float32(invSum)
	}

	// top-p
	if s.cfg.TopP < 1.0 {
		order := argsortDesc(work)
		cutoff := float32(0)
		keep := make([]bool, n)
		for _, i := range order {
			keep[i] = true
			cutoff += work[i]
			if cutoff >= s.cfg.TopP {
				break
			}
		}
		for i := range work {
			if !keep[i] {
				work[i] = 0
			}
		}
		// renormalize
		s2 := float32(0)
		for i := range work {
			s2 += work[i]
		}
		if s2 > 0 {
			for i := range work {
				work[i] /= s2
			}
		}
	}

	// sample
	r := s.rng.Float32()
	cum := float32(0)
	for i := 0; i < n; i++ {
		cum += work[i]
		if r < cum {
			return i
		}
	}
	// fallback to argmax
	best := 0
	for i := 1; i < n; i++ {
		if work[i] > work[best] {
			best = i
		}
	}
	return best
}

func topKIndices(v []float32, k int) []int {
	idx := make([]int, len(v))
	for i := range idx {
		idx[i] = i
	}
	// partial selection sort for k elements
	for i := 0; i < k; i++ {
		best := i
		for j := i + 1; j < len(v); j++ {
			if v[idx[j]] > v[idx[best]] {
				best = j
			}
		}
		idx[i], idx[best] = idx[best], idx[i]
	}
	return idx[:k]
}

func argsortDesc(v []float32) []int {
	idx := make([]int, len(v))
	for i := range idx {
		idx[i] = i
	}
	// O(n log n) sort by value desc (n = vocab, insertion sort is O(n^2))
	sort.Slice(idx, func(a, b int) bool {
		return v[idx[a]] > v[idx[b]]
	})
	return idx
}
