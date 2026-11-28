package mlxrunner

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"maps"
	"math"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"syscall"

	"golang.org/x/sync/errgroup"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxthread"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/coldtier"
	"github.com/ollama/ollama/mlxrunner/model"
	_ "github.com/ollama/ollama/mlxrunner/model/architectures"
	"github.com/ollama/ollama/mlxrunner/sample"
	"github.com/ollama/ollama/mlxrunner/tokenizer"
	"github.com/ollama/ollama/version"
)

// request is a short-lived struct that carries a completion request through
// a channel from the HTTP handler to the runner goroutine. The ctx field
// must travel with the request so that cancellation propagates across the
// channel boundary.
type request struct {
	CompletionRequest
	Responses chan CompletionResponse

	Ctx         context.Context //nolint:containedctx // Queued requests carry caller cancellation to the runner.
	Tokens      []int32
	MediaItems  []mediaItem
	Layout      any // opaque PrepareMedia layout state, stamped on every batch
	SamplerOpts sample.Options
	Grammar     *grammarCompilation
}

func (r request) context() context.Context { return r.Ctx }

func (r request) reject(err error) {
	r.Grammar.close()
	if err != nil && !errors.Is(err, context.Canceled) && !errors.Is(err, context.DeadlineExceeded) {
		// An unadmitted request has no queued responses, so the production
		// buffer accepts this error without blocking scheduler teardown.
		select {
		case r.Responses <- CompletionResponse{Error: completionStatusError(err)}:
		default:
		}
	}
	close(r.Responses)
}

func completionStatusError(err error) *api.StatusError {
	var statusErr api.StatusError
	if !errors.As(err, &statusErr) {
		statusErr = api.StatusError{
			StatusCode:   http.StatusInternalServerError,
			ErrorMessage: err.Error(),
		}
	}
	return &statusErr
}

// An evaluation computes embeddings or decision scores from the supplied input without
// entering the token decode loop. Its callback runs on the MLX worker.
type evaluationRequest struct {
	ctx    context.Context //nolint:containedctx // Queued requests carry caller cancellation to the runner.
	tokens []int32
	items  []mediaItem
	open   func(*batchSlot, []*prefixCache) (*evaluationState, error)
	done   chan error
}

func (r *evaluationRequest) reject(err error) { r.done <- err }

func (r *evaluationRequest) context() context.Context { return r.ctx }

type speechRequest struct {
	ctx   context.Context //nolint:containedctx // Queued requests carry caller cancellation to the runner.
	input llm.SpeechRequest
	state model.SpeechState
	queue *audioQueue
	done  chan error
}

func (r *speechRequest) reject(err error) { r.done <- err }

func (r *speechRequest) context() context.Context { return r.ctx }

// All request types share admission and the same slot limit. Once admitted,
// the scheduler advances each type using its own model operations.
type queuedRequest interface {
	context() context.Context
	// reject releases a request that has not acquired a slot.
	reject(error)
}

type Runner struct {
	parallel         int
	parallelContext  int
	fullContextBytes int64 // Estimated per-client storage at the projected context size.
	Model            model.Model
	weights          *mlx.Scope
	Tokenizer        *tokenizer.Tokenizer
	Requests         chan queuedRequest
	Sampler          *sample.Sampler
	cache            *prefixCache
	contextLength    int
	mlxThread        *mlxthread.Thread
	// grammarEngine is the structured-output subsystem; nil when the grammar
	// library or vocabulary failed to load.
	grammarEngine *grammarEngine
	// spec is the speculative-decoding subsystem. Nil when the model ships no
	// draft head.
	spec *speculation

	// Last retention observation for new slots; accessed on the MLX worker.
	snapshotLimitBytes int64
}

func (r *Runner) Load(modelName string) error {
	weights, err := r.loadModel(modelName)
	if err != nil {
		return err
	}
	mlx.Eval(weights...)
	mlx.ClearCache()
	r.weights = mlx.NewScope()
	r.weights.Attach(weights...)
	configureWiredMemory()
	r.configureParallelism()
	return nil
}

func (r *Runner) loadModel(modelName string) (weights []*mlx.Array, err error) {
	weights = mlx.ScopedArrays(func() []*mlx.Array {
		root, e := model.Open(modelName)
		if e != nil {
			err = e
			return nil
		}

		m, e := model.New(root)
		if e != nil {
			err = e
			return nil
		}

		var skippedTensors []string
		if s, ok := m.(model.SkippedTensorsModel); ok {
			skippedTensors = s.SkippedTensorNames()
		}
		tensors, e := loadTensorsFromManifest(root, skippedTensors)
		if e != nil {
			err = e
			return nil
		}

		// On Metal, materialize the loaded tensors with CPU reads before any
		// weight graph exists, so the weight eval never commits a command buffer
		// that waits on file data. CUDA loads read at dispatch and need no pre-pass.
		if mlx.MetalIsAvailable() {
			mlx.Eval(slices.Collect(maps.Values(tensors))...)
		}

		// Assign weights to model (model-specific logic). Target and draft weights
		// must be loaded before the load scope ends so tensors from a combined
		// manifest are not discarded before the draft model can retain them.
		if err = m.LoadWeights(tensors); err != nil {
			return nil
		}

		var draftModel model.DraftModel
		draft, e := model.NewDraft(root, m)
		if e != nil {
			err = e
			return nil
		}
		if draft != nil {
			if err = draft.LoadWeights(tensors); err != nil {
				return nil
			}
			draftModel = draft
		} else if sd, ok := m.(model.SelfDraft); ok {
			// Inline draft head: already loaded with the target; nil if none shipped.
			draftModel = sd.SelfDraft()
		}

		w := mlx.Collect(m)
		if draft != nil {
			draftArrays := mlx.Collect(draft)
			w = append(w, draftArrays...)
			if root.Draft != nil {
				slog.Info("Loaded draft model", "tensor_prefix", root.Draft.TensorPrefix, "config", root.Draft.Config, "arrays", len(draftArrays))
			} else {
				slog.Info("Loaded draft model", "arrays", len(draftArrays))
			}
		}

		r.Model = m
		mlx.EnableCompile()
		// Speech-only models have no tokenizer; models that also chat need
		// the text pipeline.
		if _, ok := m.(model.SpeechModel); ok && m.Tokenizer() == nil {
			return w
		}
		r.Tokenizer = m.Tokenizer()
		r.contextLength = m.MaxContextLength()
		// Decision and embedding models read hidden states directly. They do
		// not need a text sampler or a synthetic generation forward for grammar.
		if _, ok := m.(model.Scorer); ok {
			return w
		}
		if _, ok := m.(interface{ EmbeddingDim() int }); ok {
			return w
		}
		caches := m.NewCaches()
		draftCaches := newDraftCaches(draftModel)
		r.cache = newPrefixCache(slices.Concat(caches, draftCaches))
		r.Sampler = sample.New(r.contextLength)
		r.spec = newSpeculation(r, pipelineSlot, draftModel, caches, draftCaches)
		if dir := envconfig.KvDiskDir(); dir != "" {
			_, align := m.(snapshotAlignedPrefill)
			layers := append([]manifest.Layer{root.Manifest.Config}, root.Manifest.Layers...)
			if ident, err := newColdIdentity(layers, r.cache.draftLookahead, layoutKinds(r.cache.caches), align); err != nil {
				slog.Warn("cold tier unavailable; cannot identify the running code", "error", err)
			} else {
				id := ident.sum()
				r.cache.cold = openColdTier(dir, id, envconfig.KvDiskBytes())
				r.cache.identity, r.cache.method = id[:], coldMethod(r.spec)
			}
		}
		var capacity int
		if r.parallel <= 0 && mlx.MetalIsAvailable() {
			capacity = parallelContextLength(r.contextLength, r.parallelContext)
		}
		width, fullContextBytes := modelShapes(m, draftModel, capacity)
		r.fullContextBytes = fullContextBytes
		r.grammarEngine = newGrammarEngine(width, r.Tokenizer)

		return w
	})
	return weights, err
}

func (r *Runner) Close() {
	if r.cache != nil && r.cache.cold != nil {
		// The scheduler spilled and finished the tier as it stopped.
		r.cache.cold.Close()
	}
	r.cache.close()
	r.cache = nil
	if r.grammarEngine != nil {
		r.grammarEngine.close()
		r.grammarEngine = nil
	}
	r.weights.Close()
	r.weights = nil
}

// newDraftCaches returns nil when the model ships no draft.
func newDraftCaches(draft model.DraftModel) []cache.Cache {
	if draft == nil {
		return nil
	}
	return draft.NewCaches()
}

// modelShapes inspects the existing one-token load graph without evaluating it.
// Cache dimensions come from the same forward used for inference, including the
// drafter, at the projected context size.
func modelShapes(m model.Model, draft model.DraftModel, tokens int) (width int, fullContextBytes int64) {
	mlx.Scoped(func() {
		caches := m.NewCaches()
		var draftCaches []cache.Cache
		if tokens > 0 {
			draftCaches = newDraftCaches(draft)
		}
		defer func() {
			for _, c := range slices.Concat(caches, draftCaches) {
				if c != nil {
					c.Free()
				}
			}
		}()
		b := &batch.Batch{
			InputIDs:     mlx.FromValues([]int32{0}, 1, 1),
			SeqOffsets:   []int32{0},
			SeqQueryLens: []int32{1},
		}
		hidden, aux := m.Forward(b, cache.Layers(caches))
		logits := m.Unembed(hidden)
		width = logits.Dim(logits.NumDims() - 1)
		if tokens <= 0 {
			return
		}
		if len(draftCaches) > 0 {
			if aux == nil {
				return
			}
			b.Hidden = aux
			draft.Forward(b, cache.Layers(caches), cache.Layers(draftCaches))
		}
		checkpoints := (tokens + prefillSnapshotInterval - 1) / prefillSnapshotInterval
		for _, c := range caches {
			bytes, ok := cache.EstimateMemory(c, tokens, checkpoints)
			if !ok || bytes > math.MaxInt64-fullContextBytes {
				fullContextBytes = 0
				return
			}
			fullContextBytes += bytes
		}
		if fullContextBytes == 0 {
			return
		}
		// Scoring keeps the target's hidden outputs and briefly holds both
		// sides of a growing concatenation. It does not run the drafter.
		hiddenBytes := int64(hidden.NumBytes())
		if hiddenBytes > (math.MaxInt64-fullContextBytes)/int64(tokens)/2 {
			fullContextBytes = 0
			return
		}
		scoreBytes := fullContextBytes + 2*hiddenBytes*int64(tokens)
		for _, c := range draftCaches {
			bytes, ok := cache.EstimateMemory(c, tokens, checkpoints)
			if !ok || bytes > math.MaxInt64-fullContextBytes {
				fullContextBytes = 0
				return
			}
			fullContextBytes += bytes
		}
		fullContextBytes = max(fullContextBytes, scoreBytes)
	})
	return width, fullContextBytes
}

func configureWiredMemory() {
	if !mlx.GPUIsAvailable() {
		return
	}

	active := mlx.ActiveMemory()
	maxRecommended, err := mlx.MaxRecommendedWorkingSetSize()
	if err != nil {
		slog.Warn("Unable to query MLX recommended working set; using pageable memory", "error", err)
		return
	}

	limit := min(active, maxRecommended)
	previous, err := mlx.SetWiredLimit(limit)
	if err != nil {
		slog.Warn("Unable to configure MLX wired memory; using pageable memory",
			"active", mlx.PrettyBytes(active),
			"limit", mlx.PrettyBytes(limit),
			"error", err)
		return
	}

	if active > maxRecommended {
		slog.Warn("MLX model exceeds the recommended working set; performance may be degraded",
			"active", mlx.PrettyBytes(active),
			"recommended", mlx.PrettyBytes(maxRecommended))
	}
	// Limiting residency to the loaded model's active allocations avoids
	// reserving the remaining capacity for growing KV caches.
	slog.Debug("Configured MLX wired memory",
		"active", mlx.PrettyBytes(active),
		"limit", mlx.PrettyBytes(limit),
		"previous", mlx.PrettyBytes(previous))
}

// loadTensorsFromManifest loads tensor blobs into a flat map, excluding specified
// tensors, deduplicating by digest and remapping key suffixes.
//
// Uses a two-phase approach: first loads all raw tensors, then remaps
// .bias → _qbias with complete knowledge of which base names have .scale
// entries. This avoids a race condition where Go map iteration order could
// cause .bias to be processed before .scale within the same blob.
func loadTensorsFromManifest(root *model.Root, skippedTensors []string) (map[string]*mlx.Array, error) {
	skip := make(map[string]bool, len(skippedTensors))
	for _, name := range skippedTensors {
		skip[name] = true
	}
	skipped, skippedBytes := 0, 0
	// Phase 1: Load all tensors raw from all blobs
	rawTensors := make(map[string]*mlx.Array)
	seen := make(map[string]bool)
	for _, layer := range root.Manifest.TensorLayers() {
		if seen[layer.Digest] {
			continue
		}
		seen[layer.Digest] = true
		blobPath, err := manifest.BlobsPath(layer.Digest)
		if err != nil {
			return nil, err
		}
		for name, arr := range mlx.Load(blobPath) {
			// Native safetensors loads are lazy. Filter excluded arrays before
			// the Metal pre-pass materializes their payloads, including when a
			// blob also contains tensors needed by the target or draft model.
			if skip[name] {
				skipped++
				skippedBytes += arr.NumBytes()
				continue
			}
			rawTensors[name] = arr
		}
	}

	// Phase 2: Identify all base names that have .scale tensors and remap them
	scaleBaseNames := make(map[string]bool)
	allTensors := make(map[string]*mlx.Array, len(rawTensors))
	for name, arr := range rawTensors {
		if strings.HasSuffix(name, ".scale") {
			baseName := strings.TrimSuffix(name, ".scale")
			allTensors[baseName+"_scale"] = arr
			scaleBaseNames[baseName] = true
		}
	}

	// Phase 3: Process remaining tensors with complete scale knowledge
	for name, arr := range rawTensors {
		if strings.HasSuffix(name, ".scale") {
			continue // already handled
		}
		if strings.HasSuffix(name, ".bias") && !strings.HasSuffix(name, ".weight_qbias") {
			baseName := strings.TrimSuffix(name, ".bias")
			if scaleBaseNames[baseName] {
				allTensors[baseName+"_qbias"] = arr
			} else {
				allTensors[name] = arr
			}
		} else {
			allTensors[name] = arr
		}
	}

	slog.Info("Loaded tensors from manifest", "count", len(allTensors))
	if skipped > 0 {
		slog.Debug("Skipped tensors from manifest", "count", skipped, "bytes", skippedBytes)
	}
	return allTensors, nil
}

// Run serves until the HTTP server fails or ctx ends. With a cold tier,
// SIGTERM (how the server unloads a runner, see Client.Close) ends it
// gracefully: the scheduler's teardown spills the caches to the cold tier
// before Run returns nil, and the caller's Close then frees the weights.
func (r *Runner) Run(ctx context.Context, host, port string, mux http.Handler) error {
	// Without a cold tier there is nothing to spill: signals keep their
	// default handling and end the process.
	stopCtx, stop := ctx, context.CancelFunc(func() {})
	if r.cache != nil && r.cache.cold != nil {
		// Ctrl-C on a foreground server also reaches the runner (same
		// process group); the server then unloads it with SIGTERM, which
		// must be the first signal trapped, so SIGINT is ignored.
		signal.Ignore(os.Interrupt)
		defer signal.Reset(os.Interrupt)
		stopCtx, stop = signal.NotifyContext(ctx, syscall.SIGTERM)
		// Trap only the first SIGTERM; a second one ends the process at once.
		context.AfterFunc(stopCtx, stop)
	}
	defer stop()
	g, ctx := errgroup.WithContext(stopCtx)
	srv := &http.Server{Addr: net.JoinHostPort(host, port), Handler: mux}

	g.Go(func() error { return r.runBatchRequests(ctx) })

	g.Go(func() error {
		slog.Info("Starting HTTP server", "host", host, "port", port)
		if err := srv.ListenAndServe(); !errors.Is(err, http.ErrServerClosed) {
			return err
		}
		return nil
	})
	g.Go(func() error {
		<-ctx.Done()
		return srv.Close()
	})

	err := g.Wait()
	if stopCtx.Err() != nil {
		slog.Info("runner stopped")
		return nil
	}
	return err
}

// coldIdentity is what a cold entry's bytes depend on besides its tokens and
// drafting method; its sum names the tier's directory, so a change to any
// field misses every older entry.
type coldIdentity struct {
	// Layers is the model manifest's config and every layer, in manifest
	// order: weights, config.json (RoPE, windows, head counts), the draft's
	// config and tensors (draft models ship in the same manifest, see
	// model.Root.Draft) and also layers that cannot change K/V, such as the
	// template, which only over-invalidates.
	Layers       []manifest.Layer
	KVCacheType  string   // OLLAMA_KV_CACHE_TYPE
	Lookahead    int      // prefixCache.draftLookahead
	Kinds        []string // Go type of each cache layer, target then draft
	MLX          string
	Ollama       string // "0.0.0" on every source build, hence Executable
	Executable   string // sha256 of the running binary (executableIdentity)
	MLXLibrary   string // the loaded MLX library (mlxLibraryIdentity)
	AlignPrefill bool
}

// newColdIdentity is the identity of a model load: the given layout plus the
// environment and the running code. An error (the binary or the MLX library
// cannot be identified) means no cold tier.
func newColdIdentity(layers []manifest.Layer, lookahead int, kinds []string, align bool) (coldIdentity, error) {
	exe, err := executableIdentity()
	if err != nil {
		return coldIdentity{}, fmt.Errorf("executable: %w", err)
	}
	lib, err := mlxLibraryIdentity()
	if err != nil {
		return coldIdentity{}, fmt.Errorf("mlx library: %w", err)
	}
	return coldIdentity{
		Layers:       layers,
		KVCacheType:  envconfig.KvCacheType(),
		Lookahead:    lookahead,
		Kinds:        kinds,
		MLX:          mlx.Version(),
		Ollama:       version.Version,
		Executable:   exe,
		MLXLibrary:   lib,
		AlignPrefill: align,
	}, nil
}

// executableIdentity and mlxLibraryIdentity name the code that gives cold
// entries their meaning (attention, RoPE, codecs, prefill alignment), so a
// rebuild misses every older entry. Variables so tests need no real binaries.
var (
	executableIdentity = func() (string, error) {
		p, err := os.Executable()
		if err != nil {
			return "", err
		}
		return fileSum(p)
	}
	mlxLibraryIdentity = func() (string, error) {
		p, err := mlx.LoadedLibraryPath()
		if err != nil {
			return "", err
		}
		return libraryIdentity(p)
	}
)

// fileSum is the hex sha256 of path's contents, streamed.
func fileSum(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// libraryIdentity is the sha256 of the loaded library (libmlxc, about a
// megabyte) plus name, size and mtime of every file beside it: libmlx and
// the kernels are too large to hash on every load.
func libraryIdentity(path string) (string, error) {
	sum, err := fileSum(path)
	if err != nil {
		return "", err
	}
	des, err := os.ReadDir(filepath.Dir(path))
	if err != nil {
		return "", err
	}
	var b strings.Builder
	fmt.Fprintf(&b, "%s|%s", path, sum)
	for _, de := range des { // sorted by name
		if fi, err := de.Info(); err == nil && fi.Mode().IsRegular() {
			fmt.Fprintf(&b, "|%s:%d:%d", de.Name(), fi.Size(), fi.ModTime().UnixNano())
		}
	}
	return b.String(), nil
}

// sum hashes each field prefixed by its length (uint64 LE), as
// coldtier.EntryKeyFor does; lists are prefixed by their count.
func (id coldIdentity) sum() [32]byte {
	h := sha256.New()
	put := func(b []byte) {
		h.Write(binary.LittleEndian.AppendUint64(nil, uint64(len(b))))
		h.Write(b)
	}
	list := func(xs []string) {
		h.Write(binary.LittleEndian.AppendUint64(nil, uint64(len(xs))))
		for _, x := range xs {
			put([]byte(x))
		}
	}
	h.Write(binary.LittleEndian.AppendUint64(nil, uint64(len(id.Layers))))
	for _, l := range id.Layers {
		put([]byte(l.MediaType))
		put([]byte(l.Name))
		put([]byte(l.Digest))
	}
	put([]byte(id.KVCacheType))
	put(binary.LittleEndian.AppendUint64(nil, uint64(id.Lookahead)))
	list(id.Kinds)
	put([]byte(id.MLX))
	put([]byte(id.Ollama))
	put([]byte(id.Executable))
	put([]byte(id.MLXLibrary))
	put([]byte(strconv.FormatBool(id.AlignPrefill)))
	var out [32]byte
	copy(out[:], h.Sum(nil))
	return out
}

func layoutKinds(caches []cache.Cache) []string {
	kinds := make([]string, len(caches))
	for i, c := range caches {
		kinds[i] = fmt.Sprintf("%T", c)
	}
	return kinds
}

// coldMethod names the drafter in cold entry keys: "Plain", "Mtp" or "DFlash".
func coldMethod(s *speculation) string {
	if s == nil {
		return "Plain"
	}
	if _, ok := s.drafter.(*dflashDrafter); ok {
		return "DFlash"
	}
	return "Mtp"
}

// openColdTier opens the tier at base/<identity hex>, first collecting other
// identities' dirs down to budget. It returns nil when base is empty or the
// budget is not positive (logged once), and
// when opening fails, which is logged once: the model then runs without a
// cold tier.
func openColdTier(base string, id [32]byte, budget int64) *coldtier.Tier {
	if base == "" {
		return nil
	}
	if budget <= 0 { // every spill would be written only to be evicted
		slog.Warn("cold tier disabled: OLLAMA_KV_DISK_BYTES is 0", "dir", base)
		return nil
	}
	hex := coldtier.EntryKey(id).Hex()
	tier, err := coldtier.Open(filepath.Join(base, hex), budget)
	if err != nil {
		slog.Warn("cold tier unavailable; running without it", "dir", base, "error", err)
		return nil
	}
	if _, err := coldtier.CollectIdentityDirs(base, hex, budget); err != nil {
		slog.Warn("cold tier collection failed", "dir", base, "error", err)
	}
	slog.Info("cold tier", "dir", filepath.Join(base, hex), "budget", budget, "can_spill", tier.CanSpill())
	return tier
}
