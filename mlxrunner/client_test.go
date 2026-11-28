package mlxrunner

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"io/fs"
	"net"
	"net/http"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"runtime"
	"strconv"
	"syscall"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/xgrammar"
	"github.com/ollama/ollama/model/parsers"
	"github.com/ollama/ollama/types/model"
)

func TestRequestGrammar(t *testing.T) {
	schema := `{"type":"object","properties":{"answer":{"type":"string"}}}`
	tag := `{"type":"structural_tag","format":{"type":"json_schema","json_schema":` + schema + `}}`
	for _, tt := range []struct {
		name string
		req  llm.CompletionRequest
		want string
	}{
		{name: "unset"},
		{name: "null", req: llm.CompletionRequest{Format: json.RawMessage(`null`)}},
		{name: "empty", req: llm.CompletionRequest{Format: json.RawMessage(`""`)}},
		{
			name: "json",
			req:  llm.CompletionRequest{Format: json.RawMessage(`"json"`)},
			want: `{"type":"structural_tag","format":{"type":"json_schema","json_schema":{"type":"object"}}}`,
		},
		{name: "schema", req: llm.CompletionRequest{Format: json.RawMessage(schema)}, want: tag},
		{
			name: "schema after thinking",
			req:  llm.CompletionRequest{Format: json.RawMessage(schema), ThinkingClose: []string{"</think>"}},
			want: `{"type":"structural_tag","format":{"type":"sequence","elements":[{"type":"any_text","excludes":["</think>"]},` +
				`{"type":"optional","content":{"type":"sequence","elements":[{"type":"const_string","value":"</think>"},` +
				`{"type":"json_schema","json_schema":` + schema + `}]}}]}}`,
		},
		{
			name: "schema after thinking with two closings",
			req:  llm.CompletionRequest{Format: json.RawMessage(schema), ThinkingClose: []string{"<|final|>", "<|final|>json"}},
			want: `{"type":"structural_tag","format":{"type":"sequence","elements":[{"type":"any_text","excludes":["<|final|>","<|final|>json"]},` +
				`{"type":"optional","content":{"type":"sequence","elements":[{"type":"or","elements":[{"type":"const_string","value":"<|final|>"},{"type":"const_string","value":"<|final|>json"}]},` +
				`{"type":"json_schema","json_schema":` + schema + `}]}}]}}`,
		},
		{name: "thinking without a format", req: llm.CompletionRequest{ThinkingClose: []string{"</think>"}}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if got := string(requestGrammar(tt.req)); got != tt.want {
				t.Fatalf("requestGrammar = %s, want %s", got, tt.want)
			}
		})
	}
}

func TestInkling2StructuredGrammarFrames(t *testing.T) {
	const (
		thoughtOpen int32 = iota
		thoughtClose
		contentOpen
		plain
		jsonBody
		eos
	)
	pieces := []string{"<|message_model|><|content_thinking|>", "<|end_message|>", "<|message_model|><|content_text|>", "plain text", `{"x":"<|end_message|>"}`, "<eos>"}
	path, err := mlx.LoadedLibraryPath()
	if err != nil {
		t.Skipf("native MLX payload is unavailable: %v", err)
	}
	compiler, err := xgrammar.New(filepath.Dir(path), pieces, len(pieces), []int32{eos}, 1, 0)
	if errors.Is(err, fs.ErrNotExist) {
		t.Skipf("native xgrammar payload is unavailable: %v", err)
	}
	if err != nil {
		t.Fatal(err)
	}
	defer compiler.Close()
	for _, tc := range []struct {
		name     string
		prompt   string
		suppress bool
		accepted []int32
		rejected int32
	}{
		{prompt: pieces[thoughtClose], name: "plain text before a frame", rejected: plain},
		{prompt: pieces[thoughtClose], name: "plain text after thinking", accepted: []int32{thoughtOpen, plain, thoughtClose}, rejected: plain},
		{prompt: pieces[thoughtClose], name: "stop before an answer", accepted: []int32{thoughtOpen, plain, thoughtClose}, rejected: eos},
		{prompt: pieces[thoughtClose], name: "plain text inside the answer frame", accepted: []int32{contentOpen}, rejected: plain},
		{prompt: pieces[thoughtClose], name: "answer after thinking", accepted: []int32{thoughtOpen, plain, thoughtClose, contentOpen, jsonBody, eos}, rejected: -1},
		{prompt: pieces[thoughtClose], name: "answer without thinking", accepted: []int32{contentOpen, jsonBody, eos}, rejected: -1},
		{name: "continue prefilled thought", prompt: pieces[thoughtOpen], accepted: []int32{plain, thoughtClose, contentOpen, jsonBody, eos}, rejected: -1},
		{name: "close prefilled thought even when hidden", prompt: pieces[thoughtOpen], suppress: true, accepted: []int32{plain, thoughtClose, contentOpen, jsonBody, eos}, rejected: -1},
		{name: "early stop in prefilled thought", prompt: pieces[thoughtOpen], accepted: []int32{plain}, rejected: eos},
		{name: "prefilled answer", prompt: pieces[contentOpen], accepted: []int32{jsonBody, eos}, rejected: -1},
		{name: "disabled thought", prompt: pieces[thoughtClose], suppress: true, rejected: thoughtOpen},
		{name: "unframed answer with thinking disabled", prompt: pieces[thoughtClose], suppress: true, rejected: jsonBody},
		{name: "framed answer with thinking disabled", prompt: pieces[thoughtClose], suppress: true, accepted: []int32{contentOpen, jsonBody, eos}, rejected: -1},
	} {
		p := parsers.ParserForName("inkling2")
		p.Init(nil, nil, &api.ThinkValue{Value: !tc.suppress})
		framed := p.(interface {
			StructuredOutputFrames(string) *model.StructuredOutputFrames
		})
		frames := framed.StructuredOutputFrames(tc.prompt)
		format := requestGrammar(llm.CompletionRequest{Format: json.RawMessage(`"json"`), FormatFrames: frames, ThinkingClose: p.ThinkingClose()})
		matcher, err := compiler.Compile(string(format))
		if err != nil {
			t.Fatal(err)
		}
		for _, token := range tc.accepted {
			if err := matcher.Accept(token); err != nil {
				t.Errorf("%s rejected token %q: %v", tc.name, pieces[token], err)
				break
			}
		}
		if tc.rejected >= 0 {
			if err := matcher.Accept(tc.rejected); err == nil {
				t.Errorf("%s accepted token %q", tc.name, pieces[tc.rejected])
			}
		} else if !matcher.Terminated() {
			t.Errorf("%s did not reach the stop token", tc.name)
		}
		matcher.Close()
	}
}

// TestStopProcessHelper is the subprocess for TestStopProcess.
func TestStopProcessHelper(t *testing.T) {
	mode := os.Getenv("MLXRUNNER_STOP_HELPER")
	if mode == "" {
		t.Skip("helper process")
	}
	if mode == "run-notier" {
		// A runner without a cold tier: Run must not trap SIGTERM.
		r := &Runner{parallel: 1, Requests: make(chan queuedRequest)}
		port := os.Getenv("MLXRUNNER_STOP_PORT")
		go func() {
			_ = r.Run(context.Background(), "127.0.0.1", port, http.NotFoundHandler())
			_ = os.WriteFile(os.Getenv("MLXRUNNER_STOP_MARKER"), []byte("graceful"), 0o644)
			os.Exit(0)
		}()
		for {
			if c, err := net.Dial("tcp", net.JoinHostPort("127.0.0.1", port)); err == nil {
				c.Close()
				break
			}
			time.Sleep(10 * time.Millisecond)
		}
		os.Stdout.WriteString("ready\n")
		select {}
	}
	c := make(chan os.Signal, 1)
	if mode == "ignore" {
		signal.Ignore(syscall.SIGTERM)
	} else {
		signal.Notify(c, syscall.SIGTERM)
	}
	os.Stdout.WriteString("ready\n")
	<-c
	_ = os.WriteFile(os.Getenv("MLXRUNNER_STOP_MARKER"), []byte("graceful"), 0o644)
	os.Exit(0)
}

// startHelper runs TestStopProcessHelper as a runner subprocess behind a
// Client: "term" exits on SIGTERM leaving a marker, "ignore" never does.
func startHelper(t *testing.T, mode string) (*Client, string) {
	t.Helper()
	marker := filepath.Join(t.TempDir(), "marker")
	cmd := exec.Command(os.Args[0], "-test.run=^TestStopProcessHelper$")
	cmd.Env = append(os.Environ(), "MLXRUNNER_STOP_HELPER="+mode, "MLXRUNNER_STOP_MARKER="+marker)
	out, err := cmd.StdoutPipe()
	if err != nil {
		t.Fatal(err)
	}
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	if line, err := bufio.NewReader(out).ReadString('\n'); err != nil || line != "ready\n" {
		t.Fatalf("helper: %q %v", line, err)
	}
	c := &Client{cmd: cmd, done: make(chan struct{})}
	go func() { _ = cmd.Wait(); close(c.done) }()
	return c, marker
}

func shortGrace(t *testing.T, d time.Duration) {
	prev := unloadSpillGrace
	unloadSpillGrace = d
	t.Cleanup(func() { unloadSpillGrace = prev })
}

// With the disk cache on, Close sends SIGTERM and waits for the runner to
// spill, killing it only once the grace period is over. With it off, Close
// kills at once as it always has.
func TestClientCloseStopsRunner(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("no SIGTERM")
	}
	t.Run("graceful", func(t *testing.T) {
		t.Setenv("OLLAMA_KV_DISK_DIR", t.TempDir())
		c, marker := startHelper(t, "term")
		c.Close()
		if b, _ := os.ReadFile(marker); string(b) != "graceful" {
			t.Fatal("runner did not shut down gracefully")
		}
	})
	t.Run("killed after grace", func(t *testing.T) {
		t.Setenv("OLLAMA_KV_DISK_DIR", t.TempDir())
		shortGrace(t, 200*time.Millisecond)
		c, marker := startHelper(t, "ignore")
		begin := time.Now()
		c.Close()
		if time.Since(begin) < 200*time.Millisecond {
			t.Fatal("killed before the grace period")
		}
		if _, err := os.Stat(marker); err == nil {
			t.Fatal("ignored SIGTERM yet exited gracefully")
		}
	})
	t.Run("disk cache off kills at once", func(t *testing.T) {
		t.Setenv("OLLAMA_KV_DISK_DIR", "")
		c, marker := startHelper(t, "term")
		c.SignalStop()
		c.Close()
		if _, err := os.Stat(marker); err == nil {
			t.Fatal("signalled instead of killed")
		}
	})
}

// Runners signalled together share one grace period: closing them one after
// another waits about one grace in total, not one per runner. Six runners
// closed serially would take six graces; the bound of five leaves room for
// slow (-race, loaded) machines.
func TestClientsSignalledTogetherShareGrace(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("no SIGTERM")
	}
	t.Setenv("OLLAMA_KV_DISK_DIR", t.TempDir())
	const grace = 300 * time.Millisecond
	shortGrace(t, grace)
	var clients []*Client
	for range 6 {
		c, _ := startHelper(t, "ignore")
		clients = append(clients, c)
	}
	begin := time.Now()
	for _, c := range clients {
		c.SignalStop()
	}
	for _, c := range clients {
		c.Close()
	}
	if took := time.Since(begin); took < grace || took > 5*grace {
		t.Fatalf("closing 6 slow runners took %v, want about one grace (%v)", took, grace)
	}
}

// With the disk cache off the runner keeps the default SIGTERM and SIGINT
// behaviour: either signal ends the process at once.
func TestRunWithoutTierKeepsDefaultSIGTERM(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("no SIGTERM")
	}
	for _, sig := range []syscall.Signal{syscall.SIGTERM, syscall.SIGINT} {
		t.Run(sig.String(), func(t *testing.T) {
			l, err := net.Listen("tcp", "127.0.0.1:0")
			if err != nil {
				t.Fatal(err)
			}
			port := strconv.Itoa(l.Addr().(*net.TCPAddr).Port)
			l.Close()
			t.Setenv("MLXRUNNER_STOP_PORT", port)
			c, marker := startHelper(t, "run-notier")
			if err := c.cmd.Process.Signal(sig); err != nil {
				t.Fatal(err)
			}
			select {
			case <-c.done:
			case <-time.After(10 * time.Second):
				t.Fatalf("runner ignored %v", sig)
			}
			if ws, ok := c.cmd.ProcessState.Sys().(syscall.WaitStatus); !ok || !ws.Signaled() || ws.Signal() != sig {
				t.Fatalf("runner exited with %v, want killed by %v", c.cmd.ProcessState, sig)
			}
			if _, err := os.Stat(marker); err == nil {
				t.Fatalf("runner trapped %v without a cold tier", sig)
			}
		})
	}
}
