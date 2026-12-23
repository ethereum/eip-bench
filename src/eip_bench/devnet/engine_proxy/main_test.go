package main

import (
	"bytes"
	"compress/gzip"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestRuleMatchAndPath(t *testing.T) {
	attrs := json.RawMessage(`{"slotNumber":"0x21","requestOutcomes":[{"requestKey":"0xAB","code":"0x1"}]}`)
	var ru rule
	if err := json.Unmarshal([]byte(`{"id":"a","method":"m","index":1,"path":"requestOutcomes","value":[],"match":{"slotNumber":"0x21"},"contains":"0xab"}`), &ru); err != nil {
		t.Fatal(err)
	}
	if !ru.matches(attrs) {
		t.Fatal("should match")
	}
	ru.Match["slotNumber"] = json.RawMessage(`"0x22"`)
	if ru.matches(attrs) {
		t.Fatal("wrong slot matched")
	}
	ru.Match = nil
	ru.Contains = "0xcd"
	if ru.matches(attrs) {
		t.Fatal("contains matched")
	}
	out, err := setPath(attrs, "requestOutcomes", json.RawMessage(`[{"requestKey":"0xee","code":"0x0"}]`))
	if err != nil || !strings.Contains(string(out), `"0xee"`) || !strings.Contains(string(out), `"slotNumber":"0x21"`) {
		t.Fatalf("setPath: %s %v", out, err)
	}
	out, err = setPath(attrs, "requestOutcomes.0.code", json.RawMessage(`"0xd"`))
	if err != nil || !strings.Contains(string(out), `"code":"0xd"`) {
		t.Fatalf("nested setPath: %s %v", out, err)
	}
	if (rule{}).matches(json.RawMessage(`null`)) != true {
		t.Fatal("a rule without conditions matches everything")
	}
}

func TestResponsePathRule(t *testing.T) {
	dir = t.TempDir()
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte(`{"jsonrpc":"2.0","id":1,"result":{"executionPayload":{"feeRecipient":"0xaa","blockHash":"0x01"},"blockValue":"0x0"}}`))
	}))
	defer upstream.Close()
	var err error
	if logf, err = os.OpenFile(filepath.Join(dir, "calls.jsonl"), os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644); err != nil {
		t.Fatal(err)
	}
	os.WriteFile(filepath.Join(dir, "rules.json"), []byte(`[{"id":"fr","method":"engine_getPayloadV6","response_path":"result.executionPayload.feeRecipient","value":"0xbb","times":1}]`), 0o644)
	h := handler(upstream.URL)
	call := func(method string) string {
		rec := httptest.NewRecorder()
		h(rec, httptest.NewRequest("POST", "/", strings.NewReader(`{"jsonrpc":"2.0","id":1,"method":"`+method+`","params":["0x1234"]}`)))
		return rec.Body.String()
	}
	if got := call("engine_forkchoiceUpdatedV4"); !strings.Contains(got, `"0xaa"`) {
		t.Fatalf("other method rewritten: %s", got)
	}
	if got := call("engine_getPayloadV6"); !strings.Contains(got, `"feeRecipient":"0xbb"`) || !strings.Contains(got, `"blockHash":"0x01"`) {
		t.Fatalf("response not rewritten: %s", got)
	}
	if got := call("engine_getPayloadV6"); !strings.Contains(got, `"0xaa"`) {
		t.Fatalf("times:1 exceeded: %s", got)
	}
	logf.Close()
	b, _ := os.ReadFile(filepath.Join(dir, "calls.jsonl"))
	lines := strings.Split(strings.TrimSpace(string(b)), "\n")
	if len(lines) != 3 {
		t.Fatalf("%d log lines", len(lines))
	}
	var e map[string]any
	json.Unmarshal([]byte(lines[1]), &e)
	if e["response_mutated"] != true || e["mutated"] != false || !strings.Contains(lines[1], `"feeRecipient":"0xaa"`) || !strings.Contains(lines[1], `"served_response"`) {
		t.Fatalf("log line: %s", lines[1])
	}
	if strings.Contains(lines[2], "response_mutated") {
		t.Fatalf("unmutated call logged as mutated: %s", lines[2])
	}
}

// -restore-withdrawals: a payload built from attributes whose withdrawals a rule rewrote is served to the beacon node
// with the attributes' original withdrawals (its blockHash, computed by the EL for the rewritten list, is kept), so a CL
// that checks its own payload before proposing (Lighthouse) still proposes; other payloads and the flag off: unchanged.
func TestRestoreWithdrawals(t *testing.T) {
	dir = t.TempDir()
	defer func() { restoreWithdrawals, restore = false, map[string]json.RawMessage{} }()
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		if strings.Contains(string(b), "engine_forkchoiceUpdated") {
			pid := "0x0000000000000001"
			if strings.Contains(string(b), `"slotNumber":"0x22"`) {
				pid = "0x0000000000000002"
			}
			w.Write([]byte(`{"jsonrpc":"2.0","id":1,"result":{"payloadStatus":{"status":"VALID"},"payloadId":"` + pid + `"}}`))
			return
		}
		w.Write([]byte(`{"jsonrpc":"2.0","id":1,"result":{"executionPayload":{"withdrawals":[],"blockHash":"0x0b"},"blockValue":"0x0"}}`))
	}))
	defer upstream.Close()
	var err error
	if logf, err = os.OpenFile(filepath.Join(dir, "calls.jsonl"), os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644); err != nil {
		t.Fatal(err)
	}
	os.WriteFile(filepath.Join(dir, "rules.json"), []byte(`[{"id":"empty","method":"engine_forkchoiceUpdatedV4","index":1,`+
		`"path":"withdrawals","value":[],"match":{"slotNumber":"0x21"},"times":10}]`), 0o644)
	h := handler(upstream.URL)
	w := `{"index":"0x5","validatorIndex":"0x3","address":"0xabababababababababababababababababababab","amount":"0x1"}`
	call := func(body string) string {
		rec := httptest.NewRecorder()
		h(rec, httptest.NewRequest("POST", "/", strings.NewReader(body)))
		return rec.Body.String()
	}
	fcu := func(slot string) string {
		return call(`{"jsonrpc":"2.0","id":1,"method":"engine_forkchoiceUpdatedV4","params":[{"headBlockHash":"0x01"},` +
			`{"slotNumber":"` + slot + `","withdrawals":[` + w + `]},null]}`)
	}
	getPayload := func(pid string) string {
		return call(`{"jsonrpc":"2.0","id":1,"method":"engine_getPayloadV6","params":["` + pid + `"]}`)
	}
	// flag off: the rewritten payload is served as the EL built it
	fcu("0x21")
	if got := getPayload("0x0000000000000001"); !strings.Contains(got, `"withdrawals":[]`) {
		t.Fatalf("restored without the flag: %s", got)
	}
	restoreWithdrawals = true
	fcu("0x21") // rule applies: the EL sees no withdrawals
	got := getPayload("0x0000000000000001")
	if !strings.Contains(got, `"address":"0xabababababababababababababababababababab"`) || !strings.Contains(got, `"blockHash":"0x0b"`) {
		t.Fatalf("not restored (or blockHash changed): %s", got)
	}
	fcu("0x22") // no rule applies to this slot: nothing to restore
	if got := getPayload("0x0000000000000002"); !strings.Contains(got, `"withdrawals":[]`) {
		t.Fatalf("an unrewritten payload was changed: %s", got)
	}
	logf.Close()
	b, _ := os.ReadFile(filepath.Join(dir, "calls.jsonl"))
	lines := strings.Split(strings.TrimSpace(string(b)), "\n")
	if len(lines) != 6 {
		t.Fatalf("%d log lines", len(lines))
	}
	var e map[string]any
	json.Unmarshal([]byte(lines[3]), &e)
	if e["restored_withdrawals"] != true || e["response_mutated"] != true || !strings.Contains(lines[3], `"response":{"jsonrpc":"2.0","id":1,"result":{"executionPayload":{"withdrawals":[]`) {
		t.Fatalf("restored getPayload log line: %s", lines[3])
	}
	for _, i := range []int{1, 5} {
		if strings.Contains(lines[i], "restored_withdrawals") {
			t.Fatalf("line %d logged as restored: %s", i, lines[i])
		}
	}
}

// -sticky-response-rewrites: a one-shot response rule ("times": 1) rewrites the first getPayload of a payloadId; a
// second getPayload of the same payloadId (Lighthouse's validator client retries block production) gets the same
// rewrite, also once the rules are cleared; another payloadId and the flag off are unchanged.
func TestStickyResponseRewrites(t *testing.T) {
	dir = t.TempDir()
	defer func() { stickyResponses, sticky = false, map[string][]rule{} }()
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte(`{"jsonrpc":"2.0","id":1,"result":{"executionPayload":{"feeRecipient":"0xaa","slotNumber":"0x23"},"blockValue":"0x0"}}`))
	}))
	defer upstream.Close()
	var err error
	if logf, err = os.OpenFile(filepath.Join(dir, "calls.jsonl"), os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644); err != nil {
		t.Fatal(err)
	}
	rules := filepath.Join(dir, "rules.json")
	h := handler(upstream.URL)
	getPayload := func(pid string) string {
		rec := httptest.NewRecorder()
		h(rec, httptest.NewRequest("POST", "/", strings.NewReader(`{"jsonrpc":"2.0","id":1,"method":"engine_getPayloadV6","params":["`+pid+`"]}`)))
		return rec.Body.String()
	}
	oneShot := []byte(`[{"id":"rep","method":"engine_getPayloadV6","index":0,"response_path":"result.executionPayload.feeRecipient","value":"0xf2","times":1}]`)
	// flag off: the retry gets the EL's answer
	os.WriteFile(rules, oneShot, 0o644)
	if got := getPayload("0x01"); !strings.Contains(got, `"feeRecipient":"0xf2"`) {
		t.Fatalf("first getPayload not rewritten: %s", got)
	}
	if got := getPayload("0x01"); !strings.Contains(got, `"feeRecipient":"0xaa"`) {
		t.Fatalf("flag off: retry rewritten: %s", got)
	}
	stickyResponses = true
	os.WriteFile(rules, bytes.ReplaceAll(oneShot, []byte(`"rep"`), []byte(`"rep2"`)), 0o644)
	if got := getPayload("0x02"); !strings.Contains(got, `"feeRecipient":"0xf2"`) {
		t.Fatalf("first getPayload not rewritten: %s", got)
	}
	os.WriteFile(rules, []byte(`[]`), 0o644) // the scenario clears its rules once it saw the rewrite
	if got := getPayload("0x02"); !strings.Contains(got, `"feeRecipient":"0xf2"`) || !strings.Contains(got, `"slotNumber":"0x23"`) {
		t.Fatalf("retry of the same payloadId not rewritten: %s", got)
	}
	if got := getPayload("0x03"); !strings.Contains(got, `"feeRecipient":"0xaa"`) {
		t.Fatalf("another payloadId rewritten: %s", got)
	}
	logf.Close()
	b, _ := os.ReadFile(filepath.Join(dir, "calls.jsonl"))
	lines := strings.Split(strings.TrimSpace(string(b)), "\n")
	if len(lines) != 5 {
		t.Fatalf("%d log lines", len(lines))
	}
	if !strings.Contains(lines[3], `"sticky_rewrite":true`) || !strings.Contains(lines[3], `"response_mutated":true`) ||
		strings.Contains(lines[2], "sticky_rewrite") || strings.Contains(lines[4], "sticky_rewrite") {
		t.Fatalf("log lines: %s / %s / %s", lines[2], lines[3], lines[4])
	}
}

// Attribute slots: "times" of a forkchoiceUpdated attribute rule counts distinct slots, and every call of a counted slot
// is rewritten (a beacon node that sends a slot's attributes twice gets both rewritten, and the window still covers
// "times" slots); with one call per slot nothing changes; a rule on another parameter still counts calls.
func TestAttributeRulesCountSlots(t *testing.T) {
	dir = t.TempDir()
	slotOrd, slotRules, seen = map[string]map[string]int{}, map[string][]rule{}, map[string]int{}
	defer func() { slotOrd, slotRules, seen = map[string]map[string]int{}, map[string][]rule{}, map[string]int{} }()
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte(`{"jsonrpc":"2.0","id":1,"result":{"payloadStatus":{"status":"VALID"},"payloadId":"0x01"}}`))
	}))
	defer upstream.Close()
	var err error
	if logf, err = os.OpenFile(filepath.Join(dir, "calls.jsonl"), os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644); err != nil {
		t.Fatal(err)
	}
	h := handler(upstream.URL)
	fcu := func(slot string) {
		rec := httptest.NewRecorder()
		h(rec, httptest.NewRequest("POST", "/", strings.NewReader(`{"jsonrpc":"2.0","id":1,"method":"engine_forkchoiceUpdatedV4",`+
			`"params":[{"headBlockHash":"0x01"},{"slotNumber":"`+slot+`","suggestedFeeRecipient":"0xaa"},null]}`)))
	}
	run := func(id string, index int, path string, slots ...string) []bool {
		os.WriteFile(filepath.Join(dir, "rules.json"), []byte(fmt.Sprintf(`[{"id":"%s","method":"engine_forkchoiceUpdatedV4","index":%d,`+
			`"path":"%s","value":"0xf1","times":2}]`, id, index, path)), 0o644)
		before, _ := os.ReadFile(filepath.Join(dir, "calls.jsonl"))
		for _, s := range slots {
			fcu(s)
		}
		after, _ := os.ReadFile(filepath.Join(dir, "calls.jsonl"))
		var out []bool
		for _, l := range strings.Split(strings.TrimSpace(string(after[len(before):])), "\n") {
			var e map[string]any
			json.Unmarshal([]byte(l), &e)
			out = append(out, e["mutated"] == true)
		}
		return out
	}
	// two calls per slot (Lighthouse): the window is 2 slots, every call of them rewritten
	if got := fmt.Sprint(run("lh", 1, "suggestedFeeRecipient", "0x10", "0x10", "0x11", "0x11", "0x12")); got != "[true true true true false]" {
		t.Fatalf("two calls per slot: %s", got)
	}
	// one call per slot (Prysm): the same as counting calls
	if got := fmt.Sprint(run("prysm", 1, "suggestedFeeRecipient", "0x20", "0x21", "0x22")); got != "[true true false]" {
		t.Fatalf("one call per slot: %s", got)
	}
	// a rule on the forkchoice state (index 0) counts calls
	if got := fmt.Sprint(run("state", 0, "headBlockHash", "0x30", "0x30", "0x31")); got != "[true true false]" {
		t.Fatalf("index 0 rule: %s", got)
	}
	logf.Close()
}

// A slot whose attributes a rule rewrote keeps that rewrite in its later calls, also once the scenario cleared its
// rules (Lighthouse sends a slot's attributes again after the scenario counted its rewrites); other slots do not.
func TestAttributeSlotRewriteSticks(t *testing.T) {
	dir = t.TempDir()
	slotOrd, slotRules, seen = map[string]map[string]int{}, map[string][]rule{}, map[string]int{}
	defer func() { slotOrd, slotRules, seen = map[string]map[string]int{}, map[string][]rule{}, map[string]int{} }()
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Write([]byte(`{"jsonrpc":"2.0","id":1,"result":{"payloadStatus":{"status":"VALID"},"payloadId":"0x01"}}`))
	}))
	defer upstream.Close()
	var err error
	if logf, err = os.OpenFile(filepath.Join(dir, "calls.jsonl"), os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644); err != nil {
		t.Fatal(err)
	}
	h := handler(upstream.URL)
	fcu := func(slot string) string {
		rec := httptest.NewRecorder()
		h(rec, httptest.NewRequest("POST", "/", strings.NewReader(`{"jsonrpc":"2.0","id":1,"method":"engine_forkchoiceUpdatedV4",`+
			`"params":[{"headBlockHash":"0x01"},{"slotNumber":"`+slot+`","suggestedFeeRecipient":"0xaa"},null]}`)))
		return rec.Body.String()
	}
	rules := filepath.Join(dir, "rules.json")
	os.WriteFile(rules, []byte(`[{"id":"one","method":"engine_forkchoiceUpdatedV4","index":1,"path":"suggestedFeeRecipient","value":"0xf1","times":1}]`), 0o644)
	fcu("0x10")
	os.WriteFile(rules, []byte(`[]`), 0o644)
	fcu("0x10") // the slot's late call, rules cleared
	fcu("0x11")
	logf.Close()
	b, _ := os.ReadFile(filepath.Join(dir, "calls.jsonl"))
	lines := strings.Split(strings.TrimSpace(string(b)), "\n")
	if len(lines) != 3 {
		t.Fatalf("%d log lines", len(lines))
	}
	for i, want := range []string{`"suggestedFeeRecipient":"0xf1"`, `"suggestedFeeRecipient":"0xf1"`, `"suggestedFeeRecipient":"0xaa"`} {
		var e map[string]json.RawMessage
		json.Unmarshal([]byte(lines[i]), &e)
		if !strings.Contains(string(e["sent_params"]), want) {
			t.Fatalf("call %d sent %s, want %s", i, e["sent_params"], want)
		}
	}
	if strings.Contains(lines[0], "sticky_slot") || !strings.Contains(lines[1], `"sticky_slot":true`) || strings.Contains(lines[2], "sticky_slot") {
		t.Fatalf("sticky_slot marks: %s | %s | %s", lines[0], lines[1], lines[2])
	}
}

func TestForwardHardeningAndNegativeRuleIndex(t *testing.T) {
	dir = t.TempDir()
	slotOrd, slotRules, seen = map[string]map[string]int{}, map[string][]rule{}, map[string]int{}
	defer func() { slotOrd, slotRules, seen = map[string]map[string]int{}, map[string][]rule{}, map[string]int{} }()

	var gotConn string
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotConn = r.Header.Get("Connection")
		if strings.Contains(r.Header.Get("Accept-Encoding"), "gzip") {
			w.Header().Set("Content-Encoding", "gzip")
			gz := gzip.NewWriter(w)
			gz.Write([]byte(`{"jsonrpc":"2.0","id":1,"result":"ok"}`))
			gz.Close()
			return
		}
		w.Write([]byte(`{"jsonrpc":"2.0","id":1,"result":"ok"}`))
	}))
	defer upstream.Close()

	var err error
	if logf, err = os.OpenFile(filepath.Join(dir, "calls.jsonl"), os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644); err != nil {
		t.Fatal(err)
	}
	// Negative index rule must be ignored cleanly rather than panicking.
	os.WriteFile(filepath.Join(dir, "rules.json"), []byte(`[{"id":"neg","method":"engine_exchangeCapabilities","index":-1,"value":[]}]`), 0o644)

	h := handler(upstream.URL)
	req := httptest.NewRequest("POST", "/", strings.NewReader(`{"jsonrpc":"2.0","id":1,"method":"engine_exchangeCapabilities","params":[[]]}`))
	req.Header.Set("Accept-Encoding", "gzip")
	req.Header.Set("Connection", "keep-alive")
	rec := httptest.NewRecorder()
	h(rec, req)
	if rec.Code != 200 || gotConn != "" || !strings.Contains(rec.Body.String(), `"result":"ok"`) {
		t.Fatalf("code=%d connection=%q body=%q", rec.Code, gotConn, rec.Body.String())
	}

	// Unreachable upstream must return valid JSON (properly escaped) and still log to calls.jsonl.
	dead := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {}))
	deadURL := dead.URL
	dead.Close()
	rec2 := httptest.NewRecorder()
	handler(deadURL)(rec2, httptest.NewRequest("POST", "/", strings.NewReader(`{"jsonrpc":"2.0","id":2,"method":"engine_exchangeCapabilities","params":[[]]}`)))
	if rec2.Code != 502 {
		t.Fatalf("expected 502, got %d", rec2.Code)
	}
	var errResp map[string]any
	if err := json.Unmarshal(rec2.Body.Bytes(), &errResp); err != nil {
		t.Fatalf("502 response is not valid JSON: %v (%s)", err, rec2.Body.String())
	}
	logf.Close()
	b, _ := os.ReadFile(filepath.Join(dir, "calls.jsonl"))
	lines := strings.Split(strings.TrimSpace(string(b)), "\n")
	if len(lines) != 2 {
		t.Fatalf("expected 2 logged lines, got %d", len(lines))
	}
	for i, ln := range lines {
		var entry map[string]any
		if err := json.Unmarshal([]byte(ln), &entry); err != nil {
			t.Fatalf("calls.jsonl line %d invalid JSON: %v", i, err)
		}
	}
}
