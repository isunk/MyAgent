package llm

import (
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/isunk/MyAgent/internal/gguf"
)

// gpt2ByteEncoder maps each byte to a Unicode codepoint following the GPT-2
// byte-to-unicode scheme used by the Qwen family tokenizers.
var gpt2ByteEncoder [256]rune

// gpt2ByteDecoder maps byte-encoded runes back to bytes.
var gpt2ByteDecoder map[rune]byte

func init() {
	bs := []rune{}
	for ch := rune('!'); ch <= '~'; ch++ {
		bs = append(bs, ch)
	}
	for ch := rune(0xA1); ch <= 0xAC; ch++ {
		bs = append(bs, ch)
	}
	for ch := rune(0xAE); ch <= 0xFF; ch++ {
		bs = append(bs, ch)
	}
	cs := make([]rune, len(bs))
	copy(cs, bs)
	n := 0
	for b := 0; b < 256; b++ {
		found := false
		for _, x := range bs {
			if int(x) == b {
				found = true
				break
			}
		}
		if !found {
			bs = append(bs, rune(b))
			cs = append(cs, rune(256+n))
			n++
		}
	}
	gpt2ByteDecoder = make(map[rune]byte, 256)
	for i := range bs {
		gpt2ByteEncoder[byte(bs[i])] = cs[i]
		gpt2ByteDecoder[cs[i]] = byte(bs[i])
	}
}

// Tokenizer is a byte-level BPE tokenizer loaded from GGUF metadata.
type Tokenizer struct {
	tokenToID  map[string]int
	idToToken  []string
	mergeRanks map[string]int
	vocabSize  int
	BosID      int
	EosID      int
	PadID      int
	ImStartID  int
	ImEndID    int
	ImSepID    int
	// chat template metadata (may be empty)
	ChatTemplate string
	AddBos       bool
	// ll holds a native vocabulary handle (cgo) to delegate encode/decode.
	ll llamaModelI
}

// NewTokenizer builds a tokenizer from GGUF metadata arrays.
func NewTokenizer(m *gguf.Model) (*Tokenizer, error) {
	tokens := m.Metadata["tokenizer.ggml.tokens"].AsStringArray()
	if len(tokens) == 0 {
		return nil, errNoTokenizer
	}
	scores := m.Metadata["tokenizer.ggml.scores"].AsFloatArray()
	tokTypes := m.Metadata["tokenizer.ggml.token_type"].AsIntArray()

	t := &Tokenizer{
		tokenToID:  make(map[string]int, len(tokens)),
		idToToken:  tokens,
		mergeRanks: make(map[string]int),
		vocabSize:  len(tokens),
		BosID:      -1,
		EosID:      -1,
		PadID:      -1,
		ImStartID:  -1,
		ImEndID:    -1,
		ImSepID:    -1,
	}
	_ = scores
	_ = tokTypes

	for i, tok := range tokens {
		if _, ok := t.tokenToID[tok]; !ok {
			t.tokenToID[tok] = i
		}
	}

	if merges := m.Metadata["tokenizer.ggml.merges"].AsStringArray(); len(merges) > 0 {
		for i, merge := range merges {
			idx := strings.IndexByte(merge, ' ')
			if idx < 0 {
				continue
			}
			left := merge[:idx]
			right := merge[idx+1:]
			t.mergeRanks[left+" "+right] = i
		}
	}

	// Special token ids from metadata (prefer explicit).
	t.BosID = tokenID(m, "tokenizer.ggml.bos_token_id", t.findToken("<|endoftext|>", "<|im_start|>"))
	t.EosID = tokenID(m, "tokenizer.ggml.eos_token_id", t.findToken("<|endoftext|>", "<|im_end|>"))
	t.PadID = tokenID(m, "tokenizer.ggml.pad_token_id", -1)
	t.ImStartID = t.findToken("<|im_start|>")
	t.ImEndID = t.findToken("<|im_end|>")
	t.ImSepID = t.findToken("<|im_sep|>")
	t.ChatTemplate = m.Metadata["tokenizer.chat_template"].AsString()
	t.AddBos = m.Metadata["tokenizer.ggml.add_bos_token"].AsFloat() != 0
	if v, ok := m.Metadata["tokenizer.ggml.add_bos_token"]; ok && v.Type == gguf.ValBool {
		t.AddBos = v.Num != 0
	}

	return t, nil
}

func tokenID(m *gguf.Model, key string, fallback int) int {
	if v, ok := m.Metadata[key]; ok {
		switch v.Type {
		case gguf.ValUint32, gguf.ValInt32, gguf.ValUint64, gguf.ValInt64:
			return int(v.Num)
		}
	}
	return fallback
}

func (t *Tokenizer) findToken(names ...string) int {
	for _, n := range names {
		if id, ok := t.tokenToID[n]; ok {
			return id
		}
	}
	return -1
}

// Encode tokenizes text into token ids using the Qwen2 BPE pre-tokenizer.
func (t *Tokenizer) Encode(text string) []int {
	if t.ll != nil {
		if ids, err := t.ll.Encode(text); err == nil {
			return ids
		}
	}
	words := qwen2Pretokenize(text)
	var ids []int
	for _, word := range words {
		ids = append(ids, t.encodeWord(byteEncode(word))...)
	}
	return ids
}

// Decode converts token ids back to text.
func (t *Tokenizer) Decode(ids []int) string {
	if t.ll != nil {
		return t.ll.Decode(ids)
	}
	var sb strings.Builder
	for _, id := range ids {
		if id < 0 || id >= len(t.idToToken) {
			continue
		}
		tok := t.idToToken[id]
		var bytes []byte
		for _, r := range tok {
			if b, ok := gpt2ByteDecoder[r]; ok {
				bytes = append(bytes, b)
			} else {
				bytes = utf8.AppendRune(bytes, r)
			}
		}
		sb.Write(bytes)
	}
	return sb.String()
}

// encodeWord applies byte-level BPE merges to a byte-encoded word.
func (t *Tokenizer) encodeWord(word string) []int {
	// Split the byte-encoded word into single-rune symbols.
	var syms []string
	for _, r := range word {
		syms = append(syms, string(r))
	}
	if len(syms) == 0 {
		return nil
	}

	// Greedy BPE merge: repeatedly merge the adjacent pair with the lowest rank.
	for len(syms) > 1 {
		bestRank := -1
		bestPos := -1
		for i := 0; i < len(syms)-1; i++ {
			key := syms[i] + " " + syms[i+1]
			if rank, ok := t.mergeRanks[key]; ok {
				if bestRank == -1 || rank < bestRank {
					bestRank = rank
					bestPos = i
				}
			}
		}
		if bestPos == -1 {
			break
		}
		syms[bestPos] = syms[bestPos] + syms[bestPos+1]
		syms = append(syms[:bestPos+1], syms[bestPos+2:]...)
	}

	ids := make([]int, 0, len(syms))
	for _, s := range syms {
		if id, ok := t.tokenToID[s]; ok {
			ids = append(ids, id)
			continue
		}
		// Fallback: split into single bytes (byte tokens are always present).
		for _, r := range s {
			if id, ok := t.tokenToID[string(r)]; ok {
				ids = append(ids, id)
			} else if b, ok := gpt2ByteDecoder[r]; ok {
				if id, ok := t.tokenToID[string(gpt2ByteEncoder[b])]; ok {
					ids = append(ids, id)
				}
			}
		}
	}
	return ids
}

// qwen2Pretokenize splits raw UTF-8 text into words using the Qwen2
// pre-tokenizer algorithm (equivalent to llama.cpp unicode_regex_split_custom_qwen2).
func qwen2Pretokenize(text string) []string {
	cpts := []rune(text)
	var words []string
	start := 0
	end := len(cpts)
	if end == 0 {
		return nil
	}

	const outOfRange = rune(-1)
	getCpt := func(pos int) rune {
		if start <= pos && pos < end {
			return cpts[pos]
		}
		return outOfRange
	}
	isLetter := func(pos int) bool {
		if start <= pos && pos < end {
			return unicode.IsLetter(cpts[pos])
		}
		return false
	}
	isNumber := func(pos int) bool {
		if start <= pos && pos < end {
			return unicode.IsNumber(cpts[pos])
		}
		return false
	}
	isSpace := func(pos int) bool {
		if start <= pos && pos < end {
			return unicode.IsSpace(cpts[pos])
		}
		return false
	}
	isDefined := func(pos int) bool {
		return start <= pos && pos < end
	}

	pos := start
	prevEnd := start
	addToken := func(endpos int) int {
		if prevEnd <= endpos && endpos <= end {
			l := endpos - prevEnd
			if l > 0 {
				words = append(words, string(cpts[prevEnd:endpos]))
			}
			prevEnd = endpos
			return l
		}
		return 0
	}

	for pos = start; pos < end; {
		cpt := getCpt(pos)

		// (?i:'s|'t|'re|'ve|'m|'ll|'d)
		if cpt == '\'' && pos+1 < end {
			next := unicode.ToLower(getCpt(pos + 1))
			if next == 's' || next == 't' || next == 'm' || next == 'd' {
				pos += addToken(pos + 2)
				continue
			}
			if pos+2 < end {
				nn := unicode.ToLower(getCpt(pos + 2))
				if (next == 'r' && nn == 'e') || (next == 'v' && nn == 'e') || (next == 'l' && nn == 'l') {
					pos += addToken(pos + 3)
					continue
				}
			}
		}

		// [^\r\n\p{L}\p{N}]?\p{L}+
		if !(cpt == '\r' || cpt == '\n' || isNumber(pos)) {
			if isLetter(pos) || isLetter(pos+1) {
				pos++
				for isLetter(pos) {
					pos++
				}
				addToken(pos)
				continue
			}
		}

		// \p{N}
		if isNumber(pos) {
			pos++
			addToken(pos)
			continue
		}

		// <space>?[^\s\p{L}\p{N}]+[\r\n]*
		flags2pos := pos
		if cpt == ' ' {
			flags2pos = pos + 1
		}
		flags2IsSpace := isSpace(flags2pos)
		flags2IsLetter := isLetter(flags2pos)
		flags2IsNumber := isNumber(flags2pos)
		if !(flags2IsSpace || flags2IsLetter || flags2IsNumber) && isDefined(pos) {
			if cpt == ' ' {
				pos++
			}
			for !(isSpace(pos) || isLetter(pos) || isNumber(pos)) && isDefined(pos) {
				pos++
			}
			cpt2 := getCpt(pos)
			for cpt2 == '\r' || cpt2 == '\n' {
				cpt2 = getCpt(pos + 1)
				pos++
			}
			addToken(pos)
			continue
		}

		// whitespace runs
		numWS := 0
		lastEndRN := 0
		for isSpace(pos + numWS) {
			c := getCpt(pos + numWS)
			if c == '\r' || c == '\n' {
				lastEndRN = pos + numWS + 1
			}
			numWS++
		}

		// \s*[\r\n]+
		if lastEndRN > 0 {
			pos = lastEndRN
			addToken(pos)
			continue
		}
		// \s+(?!\S)
		if numWS > 1 && isDefined(pos+numWS) {
			pos += numWS - 1
			addToken(pos)
			continue
		}
		// \s+
		if numWS > 0 {
			pos += numWS
			addToken(pos)
			continue
		}

		// no match
		pos++
		addToken(pos)
	}

	return words
}

// byteEncode maps the raw bytes of s to the byte-encoded (Unicode) form.
func byteEncode(s string) string {
	var sb strings.Builder
	sb.Grow(len(s) * 2)
	for i := 0; i < len(s); i++ {
		sb.WriteRune(gpt2ByteEncoder[s[i]])
	}
	return sb.String()
}
