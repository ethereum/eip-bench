// engine_proxy: a recording (and, on request, rewriting) JSON-RPC proxy between a beacon node and an execution client.
//
//	engine_proxy -listen :8551 -upstream http://geth:8551 -dir /proxy
//
// Every request is forwarded unchanged (all headers, so the JWT passes) and appended as one JSON line to <dir>/calls.jsonl:
// {"seq":N,"time":unix,"method":..,"params":[..],"sent_params":[..],"response":{..},"mutated":bool}. Rules in <dir>/rules.json
// (re-read on every request) rewrite parameters before forwarding:
//
//	[{"id":"r1","method":"engine_newPayloadV6","index":4,"value":"0x00..","skip":0,"times":1}]
//
// A rule applies to the (skip+1)-th, ... (skip+times)-th matching call; counters live in memory and are keyed by the rule id,
// so a new id restarts it. Matching = same method and, when given, every condition below on params[index]:
//
//	"match":    {"slotNumber": "0x21"}   fields (dotted paths inside params[index]) that must equal these JSON values
//	                                      (strings compared case-insensitively)
//	"contains": "0xabcd.."               substring of the raw JSON of params[index] (case-insensitive)
//
// "path": "requestOutcomes" (dotted, numeric parts index arrays, e.g. "a.0.b") replaces that field inside params[index]
// instead of the whole parameter. A rule with "drop":true answers {"result":null} without forwarding.
//
// "response_path": "result.executionPayload.feeRecipient" (dotted, like "path") makes the rule rewrite the RESPONSE
// instead of the parameters: the call is forwarded unchanged and `value` is written at that path of the upstream
// response before it is returned to the beacon node (e.g. one engine_getPayloadV6 response). The log line keeps the
// original upstream response in "response" and adds "served_response" and "response_mutated": true.
//
// -restore-withdrawals (set by the devnet for a CL role that asks for it, pair/roles.py CLRole.proxy_flags): when a
// rule rewrote the "withdrawals" of an engine_forkchoiceUpdated* call's payload attributes, the payload that call
// started is served to the beacon node (engine_getPayload* of its payloadId) with the attributes' ORIGINAL withdrawals,
// i.e. the list the CL asked for. The EL built it from the rewritten list and its blockHash commits to that, so the
// payload is still rejected at import (the EL answers newPayload INVALID: block hash mismatch); only the CL's own
// pre-proposal check no longer sees the rewritten list. Scenarios rewrite the withdrawals to make one slot's payload
// undeliverable ("slot T keeps its beacon block, no payload"): Prysm proposes the block and rejects the payload at
// import, while Lighthouse verifies its own payload before proposing (verify_execution_payload_envelope at block
// production) and, seeing the rewritten list, proposed no block at all (a missed slot, so nothing to judge). The log
// line of such a getPayload has "served_response", "response_mutated": true and "restored_withdrawals": true.
//
// -sticky-response-rewrites (also a CL role's proxy flag): once response rules rewrote the engine_getPayload* response
// of a payloadId, every later engine_getPayload* of that payloadId gets the same rewrites, also after the rules are
// gone, so the payload looks the same to the beacon node each time it fetches it, as the EL's own answer would. A
// scenario's one-shot rewrite ("times": 1) is the payload of that slot on Prysm, which fetches it once; Lighthouse's
// validator client asks for the block a second time when the first production fails (SSZ, then JSON:
// block_service.rs), and the retry fetched the untouched payload, so a block the candidate rightly refused was
// proposed anyway (fee-recipient-rotation x13_cl_rejects_repeating_bid). Such a log line has "sticky_rewrite": true.
//
// Attribute slots: a rule on the payload attributes of engine_forkchoiceUpdated* (index 1) whose attributes carry a
// slotNumber counts "skip" and "times" in distinct slotNumbers, not calls; every call of a slot inside the window gets
// the rule, a call of a slot outside it none. A beacon node may send a slot's attributes more than once: Prysm sent one
// call per slot (45 of 45 Gloas slots measured), Lighthouse prepares each slot for an empty and for a full parent and
// may build again (2-4 calls), so "the next 6 attribute calls" covered 3 slots there, and a slot's payload followed its
// LAST call, which the window could miss (fee-recipient-rotation x13_suggested_is_fallback: "only 2 payloads built with
// F1 suggested"). Counted in slots, a window is the same slots on every client, and a slot it covers is rewritten in
// every call, also in a call that comes after the scenario cleared its rules (the scenario stopped after 6 rewritten
// calls, i.e. after 3 Lighthouse slots, and a slot's late call kept the CL's own attributes); such a log line has
// "sticky_slot": true. With one call per slot (Prysm) nothing changes.
package main

import (
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"
)

type rule struct {
	ID     string          `json:"id"`
	Method string          `json:"method"`
	Index  int             `json:"index"`
	Value  json.RawMessage `json:"value"`
	Skip   int             `json:"skip"`
	Times  int             `json:"times"`
	// optional (absent = the original behaviour: match on the method, replace the whole parameter)
	Path     string                     `json:"path"`
	Match    map[string]json.RawMessage `json:"match"`
	Contains string                     `json:"contains"`
	Drop     bool                       `json:"drop"`
	// ResponsePath: rewrite the upstream response at this dotted path instead of the parameters.
	ResponsePath string `json:"response_path"`
}

type request struct {
	JSONRPC string            `json:"jsonrpc"`
	ID      json.RawMessage   `json:"id"`
	Method  string            `json:"method"`
	Params  []json.RawMessage `json:"params"`
}

var (
	mu     sync.Mutex
	seq    int
	seen   = map[string]int{} // rule id -> matching calls seen
	logf   *os.File
	dir    string
	client = &http.Client{Timeout: 60 * time.Second}
	// -restore-withdrawals: payloadId (lower case) -> the original withdrawals of the attributes a rule rewrote
	restoreWithdrawals bool
	restore            = map[string]json.RawMessage{}
	// -sticky-response-rewrites: payloadId (lower case) -> the response rules that rewrote its getPayload response
	stickyResponses bool
	sticky          = map[string][]rule{}
	// attribute slots: rule id -> attribute slotNumber (lower case) -> its ordinal among that rule's slots; and
	// slotNumber -> the rules that rewrote (or dropped) the attributes of a call of that slot
	slotOrd   = map[string]map[string]int{}
	slotRules = map[string][]rule{}
)

func loadRules() []rule {
	b, err := os.ReadFile(filepath.Join(dir, "rules.json"))
	if err != nil {
		return nil
	}
	var rs []rule
	if json.Unmarshal(b, &rs) != nil {
		return nil
	}
	return rs
}

func main() {
	listen := flag.String("listen", ":8551", "")
	upstream := flag.String("upstream", "", "")
	flag.StringVar(&dir, "dir", "/proxy", "")
	flag.BoolVar(&restoreWithdrawals, "restore-withdrawals", false, "serve a payload built from rewritten attribute "+
		"withdrawals with the attributes' original withdrawals (see the package doc)")
	flag.BoolVar(&stickyResponses, "sticky-response-rewrites", false, "repeat a getPayload response rewrite for every "+
		"later getPayload of the same payloadId (see the package doc)")
	flag.Parse()
	var err error
	if logf, err = os.OpenFile(filepath.Join(dir, "calls.jsonl"), os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644); err != nil {
		log.Fatal(err)
	}
	http.HandleFunc("/", handler(*upstream))
	log.Fatal(http.ListenAndServe(*listen, nil))
}

// handler forwards one JSON-RPC call to upstream, applying the rules and logging it.
func handler(upstream string) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		var req request
		sent := body
		mutated := false
		if json.Unmarshal(body, &req) == nil && req.Method != "" {
			orig := append([]json.RawMessage(nil), req.Params...)
			drop := false
			var respRules, slotApplied []rule
			mu.Lock()
			for _, ru := range loadRules() {
				if ru.Method != req.Method || ru.Index < 0 || ru.Index >= len(req.Params) || !ru.matches(req.Params[ru.Index]) {
					continue
				}
				n := seen[ru.ID]
				seen[ru.ID] = n + 1
				if slot, ok := attributeSlot(req.Method, ru.Index, req.Params[ru.Index]); ok {
					m := slotOrd[ru.ID]
					if m == nil {
						m = map[string]int{}
						slotOrd[ru.ID] = m
					}
					ord, known := m[slot]
					if !known {
						ord = len(m)
						m[slot] = ord
					}
					n = ord
				}
				times := ru.Times
				if times == 0 {
					times = 1
				}
				if n >= ru.Skip && n < ru.Skip+times {
					if ru.ResponsePath != "" && !ru.Drop {
						respRules = append(respRules, ru)
						continue
					}
					if ru.Drop {
						drop = true
					} else if ru.Path == "" {
						req.Params[ru.Index] = ru.Value
					} else if v, err := setPath(req.Params[ru.Index], ru.Path, ru.Value); err == nil {
						req.Params[ru.Index] = v
					} else {
						log.Printf("rule %s: %v", ru.ID, err)
						continue
					}
					mutated = true
					if _, ok := attributeSlot(req.Method, ru.Index, orig[ru.Index]); ok {
						slotApplied = append(slotApplied, ru)
					}
				}
			}
			slotReplayed := false
			if len(orig) > 1 {
				if slot, ok := attributeSlot(req.Method, 1, orig[1]); ok {
					if len(slotApplied) > 0 {
						slotRules[slot] = append(slotRules[slot], slotApplied...)
					} else {
						// a later call of a slot whose attributes rules rewrote: the same rewrite, rules or not
						for _, ru := range slotRules[slot] {
							if ru.Drop {
								drop = true
							} else if ru.Path == "" {
								req.Params[1] = ru.Value
							} else if v, err := setPath(req.Params[1], ru.Path, ru.Value); err == nil {
								req.Params[1] = v
							} else {
								continue
							}
							mutated, slotReplayed = true, true
						}
					}
				}
			}
			mu.Unlock()
			if mutated {
				sent, _ = json.Marshal(req)
			}
			var resp []byte
			status := http.StatusOK
			if drop {
				resp, _ = json.Marshal(map[string]any{"jsonrpc": "2.0", "id": req.ID, "result": nil})
			} else {
				resp, status = forward(r, upstream, sent)
			}
			served := resp
			respMutated := false
			var applied []rule
			for _, ru := range respRules {
				if v, err := setPath(served, ru.ResponsePath, ru.Value); err == nil {
					served, respMutated = v, true
					applied = append(applied, ru)
				} else {
					log.Printf("rule %s: response: %v", ru.ID, err)
				}
			}
			stickyApplied := false
			if stickyResponses && strings.HasPrefix(req.Method, "engine_getPayload") {
				if v, ok := stickyFor(req.Params, served, applied); ok {
					served, respMutated, stickyApplied = v, true, true
				}
			}
			restored := false
			if restoreWithdrawals {
				if mutated && strings.HasPrefix(req.Method, "engine_forkchoiceUpdated") {
					rememberWithdrawals(orig, req.Params, resp)
				} else if strings.HasPrefix(req.Method, "engine_getPayload") {
					if v, ok := restoreFor(req.Params, served); ok {
						served, respMutated, restored = v, true, true
					}
				}
			}
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(status)
			w.Write(served)
			mu.Lock()
			seq++
			entry := map[string]any{"seq": seq, "time": time.Now().UnixMilli(), "method": req.Method, "params": orig,
				"sent_params": req.Params, "response": json.RawMessage(resp), "mutated": mutated}
			if respMutated {
				entry["served_response"] = json.RawMessage(served)
				entry["response_mutated"] = true
			}
			if restored {
				entry["restored_withdrawals"] = true
			}
			if stickyApplied {
				entry["sticky_rewrite"] = true
			}
			if slotReplayed {
				entry["sticky_slot"] = true
			}
			line, err := json.Marshal(entry)
			if err != nil {
				entry["response"] = string(resp)
				if respMutated {
					entry["served_response"] = string(served)
				}
				line, err = json.Marshal(entry)
			}
			if err == nil {
				logf.Write(append(line, '\n'))
			}
			mu.Unlock()
			return
		}
		resp, status := forward(r, upstream, sent)
		w.WriteHeader(status)
		w.Write(resp)
	}
}

// attributeSlot: the slotNumber (lower case) of the payload attributes `param` of an engine_forkchoiceUpdated* call
// (index 1); ok=false for any other parameter or attributes without a slot.
func attributeSlot(method string, index int, param json.RawMessage) (string, bool) {
	if index != 1 || !strings.HasPrefix(method, "engine_forkchoiceUpdated") {
		return "", false
	}
	var a struct {
		SlotNumber string `json:"slotNumber"`
	}
	if json.Unmarshal(param, &a) != nil || a.SlotNumber == "" {
		return "", false
	}
	return strings.ToLower(a.SlotNumber), true
}

// rememberWithdrawals (-restore-withdrawals): when rules changed the withdrawals of this forkchoiceUpdated call's payload
// attributes (orig: as the beacon node sent them, sent: as forwarded) and the EL answered with a payloadId, remember the
// original list for that payload.
func rememberWithdrawals(orig, sent []json.RawMessage, resp []byte) {
	if len(orig) < 2 || len(sent) < 2 {
		return
	}
	var o, s map[string]json.RawMessage
	if json.Unmarshal(orig[1], &o) != nil || json.Unmarshal(sent[1], &s) != nil {
		return
	}
	ow, ok := o["withdrawals"]
	if !ok || jsonEqual(ow, s["withdrawals"]) {
		return
	}
	var r struct {
		Result struct {
			PayloadID string `json:"payloadId"`
		} `json:"result"`
	}
	if json.Unmarshal(resp, &r) != nil || r.Result.PayloadID == "" {
		return
	}
	mu.Lock()
	restore[strings.ToLower(r.Result.PayloadID)] = ow
	mu.Unlock()
}

// restoreFor (-restore-withdrawals): the engine_getPayload* response `served` with executionPayload.withdrawals set to
// the original attribute withdrawals remembered for its payloadId; ok=false when that payload's were not rewritten.
func restoreFor(params []json.RawMessage, served []byte) ([]byte, bool) {
	if len(params) < 1 {
		return nil, false
	}
	var pid string
	if json.Unmarshal(params[0], &pid) != nil {
		return nil, false
	}
	mu.Lock()
	ow, ok := restore[strings.ToLower(pid)]
	mu.Unlock()
	if !ok {
		return nil, false
	}
	v, err := setPath(served, "result.executionPayload.withdrawals", ow)
	if err != nil {
		log.Printf("restore-withdrawals %s: %v", pid, err)
		return nil, false
	}
	return v, true
}

// stickyFor (-sticky-response-rewrites): `applied` are the response rules that just rewrote this engine_getPayload*
// response; they are remembered for its payloadId. A later getPayload of that payloadId that no rule rewrites gets the
// remembered rewrites replayed on `served`; ok=false when nothing was replayed.
func stickyFor(params []json.RawMessage, served []byte, applied []rule) ([]byte, bool) {
	if len(params) < 1 {
		return nil, false
	}
	var pid string
	if json.Unmarshal(params[0], &pid) != nil || pid == "" {
		return nil, false
	}
	key := strings.ToLower(pid)
	mu.Lock()
	defer mu.Unlock()
	if len(applied) > 0 {
		sticky[key] = append(sticky[key], applied...)
		return nil, false
	}
	rs := sticky[key]
	if len(rs) == 0 {
		return nil, false
	}
	out := served
	for _, ru := range rs {
		v, err := setPath(out, ru.ResponsePath, ru.Value)
		if err != nil {
			log.Printf("sticky rule %s: response: %v", ru.ID, err)
			continue
		}
		out = v
	}
	return out, true
}

func jsonEqual(a, b json.RawMessage) bool {
	var x, y any
	if json.Unmarshal(a, &x) != nil || json.Unmarshal(b, &y) != nil {
		return false
	}
	xa, _ := json.Marshal(x)
	ya, _ := json.Marshal(y)
	return bytes.Equal(xa, ya)
}

// matches: the optional conditions of the rule on the parameter it targets.
func (ru rule) matches(param json.RawMessage) bool {
	if ru.Contains != "" && !strings.Contains(strings.ToLower(string(param)), strings.ToLower(ru.Contains)) {
		return false
	}
	if len(ru.Match) == 0 {
		return true
	}
	var doc any
	if json.Unmarshal(param, &doc) != nil {
		return false
	}
	for path, want := range ru.Match {
		got, ok := getPath(doc, path)
		if !ok {
			return false
		}
		var w any
		if json.Unmarshal(want, &w) != nil {
			return false
		}
		gs, gok := got.(string)
		ws, wok := w.(string)
		if gok && wok {
			if !strings.EqualFold(gs, ws) {
				return false
			}
			continue
		}
		a, _ := json.Marshal(got)
		b, _ := json.Marshal(w)
		if !bytes.Equal(a, b) {
			return false
		}
	}
	return true
}

func getPath(doc any, path string) (any, bool) {
	cur := doc
	for _, part := range strings.Split(path, ".") {
		switch c := cur.(type) {
		case map[string]any:
			v, ok := c[part]
			if !ok {
				return nil, false
			}
			cur = v
		case []any:
			i, err := strconv.Atoi(part)
			if err != nil || i < 0 || i >= len(c) {
				return nil, false
			}
			cur = c[i]
		default:
			return nil, false
		}
	}
	return cur, true
}

// setPath replaces the value at a dotted path inside a JSON document (the last part must exist or be a new object key).
func setPath(param json.RawMessage, path string, value json.RawMessage) (json.RawMessage, error) {
	var doc any
	if err := json.Unmarshal(param, &doc); err != nil {
		return nil, err
	}
	var val any
	if err := json.Unmarshal(value, &val); err != nil {
		return nil, err
	}
	parts := strings.Split(path, ".")
	parent := doc
	if len(parts) > 1 {
		p, ok := getPath(doc, strings.Join(parts[:len(parts)-1], "."))
		if !ok {
			return nil, fmt.Errorf("path %s not found", path)
		}
		parent = p
	}
	last := parts[len(parts)-1]
	switch c := parent.(type) {
	case map[string]any:
		c[last] = val
	case []any:
		i, err := strconv.Atoi(last)
		if err != nil || i < 0 || i >= len(c) {
			return nil, fmt.Errorf("path %s: bad index", path)
		}
		c[i] = val
	default:
		return nil, fmt.Errorf("path %s: not a container", path)
	}
	return json.Marshal(doc)
}

func forward(r *http.Request, upstream string, body []byte) ([]byte, int) {
	out, err := http.NewRequest(r.Method, upstream, bytes.NewReader(body))
	if err != nil {
		return []byte(`{"error":"proxy"}`), 502
	}
	for k, v := range r.Header {
		switch http.CanonicalHeaderKey(k) {
		case "Content-Length", "Accept-Encoding", "Connection", "Keep-Alive",
			"Proxy-Connection", "Transfer-Encoding", "Te", "Trailer", "Upgrade":
			continue
		}
		out.Header[k] = v
	}
	resp, err := client.Do(out)
	if err != nil {
		b, _ := json.Marshal(map[string]any{
			"jsonrpc": "2.0",
			"id":      0,
			"error":   map[string]any{"code": -32000, "message": "proxy upstream: " + err.Error()},
		})
		return b, 502
	}
	defer resp.Body.Close()
	b, _ := io.ReadAll(resp.Body)
	return b, resp.StatusCode
}
