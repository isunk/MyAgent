//go:build !cgo

package llm

func newLlamaModel(path string, threads int) (llamaModelI, error) {
	return nil, nil
}

func newLlamaCtx(m *Model, nCtx int) llamaCtxI {
	return nil
}
