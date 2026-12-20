"""Parse Kaggle kernel output JSON (log) -> readable stdout text + tail."""
import json, sys

def parse(path, out_txt, tail=80):
    d = json.load(open(path))
    entries = json.loads(d["logNullable"])
    lines = [e["data"] if e["stream_name"] == "stdout" else "[stderr] " + e["data"]
             for e in entries]
    txt = "".join(lines)
    open(out_txt, "w").write(txt)
    print(f"=== {path}: {len(txt)} chars, {len(entries)} entries ===")
    # key progress lines
    keys = ("[round]", "[gate]", "[train]", "[core]", "[expert", "[result]",
            "[verdict]", "[clip]", "[summary]", "TARGETS", "[error]", "[fail]")
    for ln in txt.splitlines():
        if any(k in ln for k in keys):
            print(ln[:220])
    print("--- TAIL ---")
    print(txt[-tail * 220:])
    return txt

if __name__ == "__main__":
    parse(sys.argv[1], sys.argv[2], tail=int(sys.argv[3]) if len(sys.argv) > 3 else 30)
