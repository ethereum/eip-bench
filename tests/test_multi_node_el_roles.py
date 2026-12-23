"""multi_node_devnet (and cross_interop's mixed leg) start each EL node with its client's own command (2026-12-09: every
node was started as geth, `--entrypoint /geth`, so Reth / Nethermind EL images failed with a docker error counted as
the candidate's 0)."""
import json
from pathlib import Path

from eip_bench.devnet.roles import GethEL, NethermindEL, RethEL
from eip_bench.scorers.multi_node_devnet import MultiNodeDevnet


def _devnet(tmp_path: Path) -> MultiNodeDevnet:
    d = MultiNodeDevnet.__new__(MultiNodeDevnet)    # no docker: only what el_node_args reads
    d.w = tmp_path
    (tmp_path / "el-genesis.json").write_text(json.dumps({"config": {"chainId": 1}, "alloc": {"aa" * 20: {"balance": "0x1"}},
                                                          "baseFeePerGas": None}))
    return d


def _image_and_cmd(args: list[str]) -> tuple[str, str, list[str]]:
    i = args.index("--entrypoint")
    return args[i + 1], args[i + 2], args[i + 3:]


def test_reth_node_runs_reths_own_command(tmp_path):
    args = _devnet(tmp_path).el_node_args(RethEL("eipbench/cand-reth:x", flags=["--foo"]))
    ep, img, cmd = _image_and_cmd(args)
    assert (ep, img) == ("/bin/sh", "eipbench/cand-reth:x") and "/geth" not in " ".join(args)
    assert "reth init --chain /w/el-genesis.json --datadir /d" in cmd[1] and "--authrpc.jwtsecret /w/jwt" in cmd[1]
    assert "--foo" in cmd[1] and {"-p", "127.0.0.1::8545", "127.0.0.1::8551"} <= set(args)
    assert f"{tmp_path}:/w:ro" in args and not any(a.endswith(":/data") for a in args)   # datadir in the container layer


def test_nethermind_node_persists_its_database(tmp_path):
    args = _devnet(tmp_path).el_node_args(NethermindEL("eipbench/cand-nethermind:x"))
    ep, img, cmd = _image_and_cmd(args)
    assert (ep, img) == ("/nethermind/nethermind", "eipbench/cand-nethermind:x")
    assert "MemDb" not in cmd and "--Init.MemoryHint" in cmd                         # a kill + start keeps the chain
    assert cmd[cmd.index("--Init.ChainSpecPath") + 1] == "/w/el-genesis.nethermind.json"
    g = json.loads((tmp_path / "el-genesis.nethermind.json").read_text())             # the role's normalized genesis
    assert "baseFeePerGas" not in g and list(g["alloc"]) == ["0x" + "aa" * 20]


def test_pair_devnet_nethermind_keeps_memdb():
    cmd = NethermindEL("img").args()
    assert cmd[cmd.index("--Init.DiagnosticMode") + 1] == "MemDb"                      # unchanged for the pair devnet


def test_geth_roles_keep_the_geth_path():
    assert GethEL("img").client == "geth" and RethEL("img").client == "reth" and NethermindEL("img").client == "nethermind"
