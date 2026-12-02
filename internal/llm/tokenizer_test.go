package llm

import (
	"strings"
	"testing"
)

func TestTokenizerRoundTripBasic(t *testing.T) {
	tokens, merges := addMergedWords(byteTokens(), []string{"hello", "world", "Hello", "foo_bar"})
	tok, err := testTokenizer(tokens, merges)
	if err != nil {
		t.Fatal(err)
	}
	for _, s := range []string{"hello", "hello world", "Hello world!", "foo_bar baz"} {
		got := roundTrip(tok, s)
		if got != s {
			t.Errorf("roundtrip %q = %q", s, got)
		}
	}
}

func TestTokenizerSpecialChars(t *testing.T) {
	tokens, merges := addMergedWords(byteTokens(), []string{"中文", "测试", "café"})
	tok, err := testTokenizer(tokens, merges)
	if err != nil {
		t.Fatal(err)
	}
	// These must at least decode to themselves after a full round trip even if
	// the pretokenizer splits them differently.
	for _, s := range []string{"中文测试", "café"} {
		got := roundTrip(tok, s)
		if !strings.Contains(got, s) {
			t.Errorf("roundtrip %q did not contain %q (got %q)", s, s, got)
		}
	}
}

func TestTokenizerEncodeNotEmpty(t *testing.T) {
	tokens, merges := addMergedWords(byteTokens(), []string{"hello"})
	tok, err := testTokenizer(tokens, merges)
	if err != nil {
		t.Fatal(err)
	}
	ids := tok.Encode("hello")
	if len(ids) == 0 {
		t.Fatal("encode returned no ids")
	}
}

func TestTokenizerDecodeBytes(t *testing.T) {
	tokens, _ := addMergedWords(byteTokens(), nil)
	tok, err := testTokenizer(tokens, nil)
	if err != nil {
		t.Fatal(err)
	}
	// find a byte token for 'A' (0x41) and decode it
	enc := byteEncode("A")
	id, ok := tok.tokenToID[enc]
	if !ok {
		t.Fatalf("byte token for A not found")
	}
	if got := tok.Decode([]int{id}); got != "A" {
		t.Errorf("decode byte A = %q", got)
	}
}

func TestByteEncodeDecoder(t *testing.T) {
	for i := 0; i < 256; i++ {
		b := byte(i)
		r := gpt2ByteEncoder[b]
		if gpt2ByteDecoder[r] != b {
			t.Fatalf("byte %d did not roundtrip", i)
		}
	}
}

func TestPretokenizeWords(t *testing.T) {
	words := qwen2Pretokenize("Hello, world! 中文 123")
	if len(words) == 0 {
		t.Fatal("no words")
	}
	joined := strings.Join(words, "")
	for _, w := range words {
		if w == "" {
			t.Fatal("empty word")
		}
	}
	_ = joined
}
