package qwen4_exp

import (
	"bufio"
	"encoding/binary"
	"math"
	"os"
)

// The log-prob dump (TeacherForcedOptions.Dump, cmd/qwen4-kld -dump-logprobs)
// records the exact reference pass's full next-token log-probabilities, so
// two runs that differ only in a setting meant to be bit identical (fused
// projections, the SSD embedding, residency) can be compared bit for bit on
// the real weights: runs/qwen4/logit_diff.py.
//
// Format, little endian: header magic "Q4LD", version 1, vocab, positions,
// full (positions with the whole vector); then per position: FNV-1a 64 of the
// vector's float32 bits, argmax (int32), its log-prob (float32), and for the
// first full positions the vector itself (vocab float32).
const dumpMagic = "Q4LD"

type logprobDump struct {
	f     *os.File
	w     *bufio.Writer
	full  int
	n     int
	vocab int
}

func createLogprobDump(path string, vocab, positions, full int) (*logprobDump, error) {
	f, err := os.Create(path)
	if err != nil {
		return nil, err
	}
	d := &logprobDump{f: f, w: bufio.NewWriterSize(f, 4<<20), full: min(full, positions), vocab: vocab}
	var magic [4]byte
	copy(magic[:], dumpMagic)
	if err := binary.Write(d.w, binary.LittleEndian, struct {
		Magic                           [4]byte
		Version, Vocab, Positions, Full uint32
	}{magic, 1, uint32(vocab), uint32(positions), uint32(d.full)}); err != nil {
		f.Close()
		return nil, err
	}
	return d, nil
}

// add records one position's log-probabilities.
func (d *logprobDump) add(lp []float32) error {
	h := uint64(14695981039346656037)
	best, at := float32(math.Inf(-1)), 0
	for i, v := range lp {
		b := math.Float32bits(v)
		for s := 0; s < 32; s += 8 {
			h ^= uint64(byte(b >> s))
			h *= 1099511628211
		}
		if v > best {
			best, at = v, i
		}
	}
	if err := binary.Write(d.w, binary.LittleEndian, struct {
		Hash   uint64
		Argmax int32
		Max    float32
	}{h, int32(at), best}); err != nil {
		return err
	}
	if d.n < d.full {
		if err := binary.Write(d.w, binary.LittleEndian, lp); err != nil {
			return err
		}
	}
	d.n++
	return nil
}

func (d *logprobDump) close() error {
	err := d.w.Flush()
	if cerr := d.f.Close(); err == nil {
		err = cerr
	}
	return err
}
