package mlx

import (
	"bytes"
	"encoding/binary"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx/mlxthread/mlxthreadtest"
)

func TestArrayBytesRoundTrip(t *testing.T) {
	withMLXThread(t, func(t *mlxthreadtest.T) {
		src := []float32{0, 1, -2, 3.5, 1e-3, -65504, 7, 0.25, 9, -10, 11, 12}
		for _, dtype := range []DType{DTypeBFloat16, DTypeFloat16, DTypeUint8, DTypeInt32} {
			a := FromValues(src, 3, 4).AsType(dtype)
			b := a.Bytes()
			if len(b) != a.NumBytes() {
				t.Fatalf("%v: len(Bytes) = %d, want %d", dtype, len(b), a.NumBytes())
			}
			got := FromBytes(b, []int{3, 4}, dtype)
			if got.DType() != dtype || !slices.Equal(got.Dims(), []int{3, 4}) {
				t.Fatalf("%v: decoded %v %v", dtype, got.DType(), got.Dims())
			}
			if !bytes.Equal(got.Bytes(), b) {
				t.Fatalf("%v: bytes changed across round trip", dtype)
			}
			if !slices.Equal(got.AsType(DTypeFloat32).Floats(), a.AsType(DTypeFloat32).Floats()) {
				t.Fatalf("%v: values changed across round trip", dtype)
			}
		}
	})
}

// Bytes copies a strided view out in logical row-major order.
func TestArrayBytesRowMajor(t *testing.T) {
	withMLXThread(t, func(t *mlxthreadtest.T) {
		a := FromValues([]int32{1, 2, 3, 4, 5, 6}, 2, 3).Transpose(1, 0)
		want := make([]byte, 24)
		_, _ = binary.Encode(want, binary.LittleEndian, []int32{1, 4, 2, 5, 3, 6})
		if got := a.Bytes(); !bytes.Equal(got, want) {
			t.Fatalf("Bytes = %v, want %v", got, want)
		}
	})
}
