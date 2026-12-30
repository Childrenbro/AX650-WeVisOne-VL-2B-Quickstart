"""Serve only the 14 frozen axmodels. No tokenization, embeddings, or request preparation."""

from pathlib import Path
import socketserver, json, hashlib, re, os, time, argparse

ROOT = Path("models")


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for data in iter(lambda: f.read(8388608), b""):
            h.update(data)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("board")
    parser.add_argument("--port", type=int, default=19146)
    args = parser.parse_args()
    folder = Path(__file__).parent
    files = {}
    for p in ROOT.glob("*.axmodel"):
        files[p.stem] = (p, sha(p))
    assert len(files) == 14

    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            if self.client_address[0] != args.board:
                return
            self.connection.settimeout(180)
            parts = self.rfile.readline(256).decode("ascii").strip().split()
            if len(parts) != 2 or parts[0] != "GET" or parts[1] not in files:
                self.wfile.write(b"ERROR axmodel-only endpoint\n")
                return
            key = parts[1]
            p, digest = files[key]
            n = p.stat().st_size
            self.wfile.write(f"OK {n} {digest}\n".encode())
            self.wfile.flush()
            with p.open("rb") as f:
                for data in iter(lambda: f.read(1048576), b""):
                    self.wfile.write(data)
            self.wfile.flush()
            with (folder / "model_requests.jsonl").open("a") as f:
                f.write(
                    json.dumps(
                        dict(
                            time=time.time(),
                            client=self.client_address[0],
                            key=key,
                            bytes=n,
                            sha256=digest,
                        )
                    )
                    + "\n"
                )

    class Server(socketserver.ThreadingTCPServer):
        allow_reuse_address = True
        daemon_threads = True

    (folder / "model_only_server.pid").write_text(str(os.getpid()))
    (folder / "models_verified.json").write_text(
        json.dumps(
            {k: dict(path=str(p), bytes=p.stat().st_size, sha256=h) for k, (p, h) in files.items()},
            indent=2,
        )
    )
    print("AXMODEL_ONLY_SERVER_READY", args.port, flush=True)
    with Server(("0.0.0.0", args.port), Handler) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
