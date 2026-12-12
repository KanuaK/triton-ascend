#!/usr/bin/env python3
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Merge editable candidates and import selected, attribute-free v7/v8 graphs.

This produces source, not a certified database. compile_graph_rules.py must certify
all imported rules again under the lane value/poison contract.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re

OPS = {"arith.addi", "arith.subi", "arith.muli", "arith.andi", "arith.ori", "arith.xori", "arith.select"}
MAX_INPUT_BYTES = 64 * 1024 * 1024


def load_database(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as stream:
        data = stream.read(MAX_INPUT_BYTES + 1)
    if len(data) > MAX_INPUT_BYTES:
        raise ValueError("database exceeds 64 MiB uncompressed")
    db = json.loads(data)
    if db.get("schema_version") not in (7, 8):
        raise ValueError("expected a v7/v8 graph database")
    return db, hashlib.sha256(data).hexdigest()


def import_entry(db, digest, lhs_hash, widths):
    graphs = {g["graph_hash"]: g for g in db["graphs"]}
    entries = [e for e in db["entries"] if e["lhs_graph_hash"] == lhs_hash]
    if len(entries) != 1 or not entries[0]["candidates"]:
        raise ValueError("selected lhs has no unique replacement entry: " + lhs_hash)
    # Keep the database's first ranked choice. Do not copy its cost/proof claims.
    rhs_hash = entries[0]["candidates"][0]["root_graph_hash"]
    inputs, containers, seen_lhs, active = {}, set(), set(), set()
    nodes = 0

    def expression(h, lhs, depth=0):
        nonlocal nodes
        nodes += 1
        if nodes > 128 or depth > 32 or h in active:
            raise ValueError("selected rule exceeds expression budget or has a cycle")
        g = graphs[h]
        if g["effect_kind"] != 0:
            raise ValueError("effectful rule is outside the lane language")
        t = re.fullmatch(r"(tensor<(?:(?:[1-9][0-9]*)x)+)?i(1|32|64)(>)?", g["result_type"])
        if not t or bool(t[1]) != bool(t[3]):
            raise ValueError("unsupported result type: " + g["result_type"])
        containers.add(t[1] or "scalar")
        op = g["operation_name"]
        if op == "ags.input":
            match = re.fullmatch(r"\{ags.symbol_id = ([0-9]+) : i64\}", g["attributes"])
            if not match or g["operand_hashes"]:
                raise ValueError("unsupported input attributes")
            name = "x" + match[1]
            kind = "bool" if t[2] == "1" else "int"
            if not lhs and name not in seen_lhs:
                raise ValueError("RHS introduces a new input")
            if name in inputs and inputs[name] != kind:
                raise ValueError("input type conflict")
            inputs[name] = kind
            if lhs:
                seen_lhs.add(name)
            return name
        if op not in OPS or g["attributes"] != "{}":
            raise ValueError("unsupported operation/attributes: " + op)
        if len(g["operand_hashes"]) != (3 if op == "arith.select" else 2):
            raise ValueError("wrong arity")
        active.add(h)
        result = [op, *[expression(x, lhs, depth + 1) for x in g["operand_hashes"]]]
        active.remove(h)
        return result

    lhs, rhs = expression(lhs_hash, True), expression(rhs_hash, False)
    if len(containers) != 1:
        raise ValueError("rule does not have one common nonempty container shape")
    return {"id": "enum_" + lhs_hash, "origin": "enumerator:" + digest + ":" + lhs_hash,
            "inputs": inputs, "widths": widths, "lhs": lhs, "rhs": rhs}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources", nargs="*", type=Path)
    p.add_argument("--from-db", type=Path)
    p.add_argument("--lhs", action="append", default=[])
    p.add_argument("--widths", default="32,64")
    p.add_argument("-o", required=True, type=Path)
    a = p.parse_args()
    try:
        widths = sorted(set(map(int, a.widths.split(","))))
        if not widths or any(w not in (32, 64) for w in widths):
            raise ValueError("widths must be a nonempty subset of 32,64")
        rules = []
        for path in a.sources:
            if path.stat().st_size > 2 * 1024 * 1024:
                raise ValueError("source exceeds 2 MiB")
            source = json.loads(path.read_text())
            if source.get("schema_version") != 1:
                raise ValueError("expected editable schema_version 1")
            rules.extend(source["rules"])
        if bool(a.from_db) != bool(a.lhs):
            raise ValueError("--from-db and at least one --lhs must be supplied together")
        if a.from_db:
            db, digest = load_database(a.from_db)
            rules.extend(import_entry(db, digest, h, widths) for h in a.lhs)
        if not 1 <= len(rules) <= 128:
            raise ValueError("source must contain 1..128 rules")
        a.o.write_text(json.dumps({"schema_version": 1, "rules": rules}, indent=2) + "\n")
        print(json.dumps({"source_rules": len(rules), "imported_rules": len(a.lhs),
                          "output_bytes": a.o.stat().st_size}))
    except (ValueError, KeyError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
