package llm

// GenerateParams controls a single generation run.
type GenerateParams struct {
	MaxTokens int
	Sampler   *Sampler
	// StopTokens are token ids that end generation.
	StopTokens []int
}

// Generate runs prefill + decode, invoking emit for each newly generated token.
// emit receives the token id and its decoded text. It returns false to stop early.
func (c *Context) Generate(prompt []int, params GenerateParams, emit func(id int, text string) bool) error {
	m := c.Model
	// prefill
	logits := make([]float32, m.P.VocabSize)
	c.evalTokens(prompt, logits)

	tokens := append([]int{}, prompt...)
	n := 0
	for {
		id := params.Sampler.Sample(logits, tokens)
		if len(tokens) >= c.nCtx {
			break
		}
		tokens = append(tokens, id)
		text := m.Tok.Decode([]int{id})
		if emit != nil {
			if !emit(id, text) {
				break
			}
		}
		if isStop(id, params.StopTokens) {
			break
		}
		n++
		if n >= params.MaxTokens {
			break
		}
		// decode next
		c.evalTokens([]int{id}, logits)
	}
	return nil
}

func isStop(id int, stops []int) bool {
	for _, s := range stops {
		if id == s {
			return true
		}
	}
	return false
}
