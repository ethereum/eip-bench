"""Fixed parameters of the pair devnet and the ONE function that aligns CL and EL fork activations.

Layout (minimal preset, 8 slots/epoch): CL Fulu (and all earlier forks) at genesis, CL Gloas at epoch
`gloas_epoch` with EL Amsterdam at the same instant, then BenchFork (EL and CL, same instant). Everything is derived from
`genesis_time` by `fork_schedule`, so a run is described by (genesis_time, ForkParams).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

CHAIN_ID = 1337
SLOTS_PER_EPOCH = 8                      # minimal preset
SECONDS_PER_SLOT = 3
VALIDATORS = 32
JWT_HEX = "00" * 15 + "01" + "ab" * 16    # fixed 32-byte secret
DEPOSIT_CONTRACT = "0x00000000219ab540356cBB839Cbe05303d7705Fa"   # real contract (code + zero-hash storage) from system_alloc.json
FEE_RECIPIENT = "0x" + "ab" * 20
BLS_R = 0x73EDA753299D7D483339D80809A1D80553BDA402FFFE5BFEFFFFFFFF00000001
GAS_LIMIT = 60_000_000
CL_FORK = "BENCHFORK"                   # Prysm config name of the CL BenchFork (patches/prysm/benchfork.patch)

# resource caps (geth 1 GiB, Prysm 2 GiB, 3 cpus total)
GETH_MEM, GETH_CPUS = "1g", "1.0"
BEACON_MEM, BEACON_CPUS = "2g", "1.5"
VALIDATOR_MEM, VALIDATOR_CPUS = "512m", "0.5"


@dataclass(frozen=True)
class ForkParams:
    gloas_epoch: int = 1            # CL Gloas == EL Amsterdam
    benchfork_epoch: int = 2           # EL BenchFork == CL BenchFork
    seconds_per_slot: int = SECONDS_PER_SLOT
    slots_per_epoch: int = SLOTS_PER_EPOCH
    benchfork2_epoch: int | None = None   # Optional second fork (CL-L2, X-L1)


@dataclass(frozen=True)
class ForkSchedule:
    genesis_time: int
    amsterdam_time: int
    benchfork_time: int
    gloas_epoch: int
    benchfork_epoch: int
    benchfork_slot: int
    seconds_per_slot: int
    slots_per_epoch: int
    benchfork2_epoch: int | None = None
    benchfork2_slot: int | None = None
    benchfork2_time: int | None = None

    def slot_time(self, slot: int) -> int:
        return self.genesis_time + slot * self.seconds_per_slot

    def slot_of(self, ts: int) -> int:
        return (ts - self.genesis_time) // self.seconds_per_slot


def fork_schedule(genesis_time: int, p: ForkParams = ForkParams()) -> ForkSchedule:
    """The only place where fork epochs become EL timestamps.

    EL Amsterdam = CL Gloas epoch start; EL BenchFork = epoch start of `benchfork_epoch`, which is also
    the CL BenchFork epoch, so both flip on the same slot."""
    if p.benchfork_epoch <= p.gloas_epoch or p.gloas_epoch < 1:
        raise ValueError("need 1 <= gloas_epoch < benchfork_epoch")
    es = p.seconds_per_slot * p.slots_per_epoch
    bf2_ep = p.benchfork2_epoch
    if bf2_ep is not None and bf2_ep <= p.benchfork_epoch:
        raise ValueError("need benchfork2_epoch > benchfork_epoch")
    bf2_slot = bf2_ep * p.slots_per_epoch if bf2_ep is not None else None
    bf2_time = genesis_time + bf2_ep * es if bf2_ep is not None else None
    return ForkSchedule(genesis_time, genesis_time + p.gloas_epoch * es, genesis_time + p.benchfork_epoch * es,
                        p.gloas_epoch, p.benchfork_epoch, p.benchfork_epoch * p.slots_per_epoch,
                        p.seconds_per_slot, p.slots_per_epoch, bf2_ep, bf2_slot, bf2_time)


def fork_version(n: int) -> str:
    return "0x%02x0000a1" % n


def cl_config(p: ForkParams, validators: int) -> dict:
    """Prysm/CL chain config (YAML key -> value). genesis time is NOT in the config (it is in genesis.ssz)."""
    sps = p.seconds_per_slot
    cfg = {"PRESET_BASE": "minimal", "CONFIG_NAME": "eipbench-pair", "TERMINAL_TOTAL_DIFFICULTY": 0,
           "MIN_GENESIS_ACTIVE_VALIDATOR_COUNT": validators, "MIN_GENESIS_TIME": 0, "GENESIS_DELAY": 0,
           "GENESIS_FORK_VERSION": fork_version(0), "SECONDS_PER_SLOT": sps, "SLOT_DURATION_MS": sps * 1000,
           "SECONDS_PER_ETH1_BLOCK": 1, "ETH1_FOLLOW_DISTANCE": 1, "DEPOSIT_CHAIN_ID": CHAIN_ID,
           "DEPOSIT_NETWORK_ID": CHAIN_ID, "DEPOSIT_CONTRACT_ADDRESS": DEPOSIT_CONTRACT,
           "MIN_PER_EPOCH_CHURN_LIMIT": 2, "SHARD_COMMITTEE_PERIOD": 4, "MIN_VALIDATOR_WITHDRAWABILITY_DELAY": 1}
    for i, n in enumerate(["ALTAIR", "BELLATRIX", "CAPELLA", "DENEB", "ELECTRA", "FULU"], 1):
        cfg[f"{n}_FORK_VERSION"] = fork_version(i)
        cfg[f"{n}_FORK_EPOCH"] = 0
    cfg["GLOAS_FORK_VERSION"] = fork_version(7)
    cfg["GLOAS_FORK_EPOCH"] = p.gloas_epoch
    # forks after Gloas that Prysm knows: pin unique versions, never scheduled (defaults would clash with the minimal config's)
    cfg["HEZE_FORK_VERSION"] = fork_version(9)
    cfg["HEZE_FORK_EPOCH"] = 18446744073709551615
    cfg[f"{CL_FORK}_FORK_VERSION"] = fork_version(8)
    cfg[f"{CL_FORK}_FORK_EPOCH"] = p.benchfork_epoch
    if p.benchfork2_epoch is not None:
        cfg["BENCHFORK2_FORK_VERSION"] = fork_version(10)
        cfg["BENCHFORK2_FORK_EPOCH"] = p.benchfork2_epoch
    return cfg


def interop_sk(i: int) -> int:
    """eth2 interop keygen: sha256(i as 32-byte LE) read as LE int mod r."""
    return int.from_bytes(hashlib.sha256(i.to_bytes(32, "little")).digest(), "little") % BLS_R
