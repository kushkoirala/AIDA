"""Minimal HTTPS CONNECT proxy for Cesium for Omniverse.

Works around libcurl 8.2.1 DNS resolution failure in the Cesium plugin.
Python's socket.getaddrinfo() works fine in the same process, so this proxy
uses Python networking to forward curl's HTTPS traffic.

Usage:
    python cesium_proxy.py            # starts on localhost:8899
    set HTTPS_PROXY=http://localhost:8899
    set HTTP_PROXY=http://localhost:8899
"""

import socket
import threading
import time
import os

LISTEN_PORT = 8899
BUFFER_SIZE = 65536
LOG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cesium_proxy.log")

_log_lock = threading.Lock()


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    with _log_lock:
        try:
            with open(LOG_FILE, "a") as f:
                f.write(line + "\n")
        except Exception:
            pass
        print(line, flush=True)


def _pipe(src, dst, label):
    """Copy bytes src -> dst until EOF or error."""
    total = 0
    try:
        while True:
            data = src.recv(BUFFER_SIZE)
            if not data:
                log(f"  {label}: EOF after {total} bytes")
                break
            total += len(data)
            dst.sendall(data)
    except Exception as e:
        log(f"  {label}: {type(e).__name__} after {total} bytes: {e}")
    # Signal "done writing" to dst without killing the reverse direction
    try:
        dst.shutdown(socket.SHUT_WR)
    except Exception:
        pass


def handle_client(client_sock, addr):
    """Handle one CONNECT request: read header, connect upstream, relay."""
    upstream = None
    try:
        client_sock.settimeout(30)
        raw = b""
        while b"\r\n\r\n" not in raw:
            chunk = client_sock.recv(4096)
            if not chunk:
                return
            raw += chunk

        # Separate CONNECT headers from any trailing data (TLS ClientHello)
        hdr_end = raw.index(b"\r\n\r\n") + 4
        extra = raw[hdr_end:]

        first_line = raw.split(b"\r\n")[0].decode()
        parts = first_line.split()
        if len(parts) < 2 or parts[0] != "CONNECT":
            log(f"Rejected non-CONNECT from {addr}: {first_line}")
            client_sock.sendall(b"HTTP/1.1 400 Bad Request\r\n\r\n")
            return

        host_port = parts[1]
        if ":" in host_port:
            host, port = host_port.rsplit(":", 1)
            port = int(port)
        else:
            host, port = host_port, 443

        log(f"CONNECT {host}:{port}")

        # Connect upstream using Python's socket (DNS works here)
        upstream = socket.create_connection((host, port), timeout=30)
        log(f"  Upstream connected to {host}:{port}")

        # Tell curl the tunnel is ready
        client_sock.sendall(b"HTTP/1.1 200 Connection Established\r\n\r\n")

        # Forward any data that arrived after CONNECT headers
        if extra:
            log(f"  Forwarding {len(extra)} extra bytes after CONNECT")
            upstream.sendall(extra)

        # Pure blocking mode for relay — settimeout(None) is truly blocking
        client_sock.settimeout(None)
        upstream.settimeout(None)
        client_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        upstream.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

        # Two-thread relay (one per direction)
        t1 = threading.Thread(
            target=_pipe,
            args=(client_sock, upstream, f"cli->{host}"),
            daemon=True,
        )
        t2 = threading.Thread(
            target=_pipe,
            args=(upstream, client_sock, f"{host}->cli"),
            daemon=True,
        )
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        log(f"  Tunnel closed {host}:{port}")

    except Exception as e:
        log(f"Error for {addr}: {type(e).__name__}: {e}")
    finally:
        for s in (client_sock, upstream):
            if s:
                try:
                    s.close()
                except Exception:
                    pass


def main():
    # Clear log on start
    with open(LOG_FILE, "w") as f:
        f.write(f"[{time.strftime('%H:%M:%S')}] Proxy starting\n")

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", LISTEN_PORT))
    server.listen(64)
    log(f"Listening on 127.0.0.1:{LISTEN_PORT}")

    while True:
        client_sock, addr = server.accept()
        threading.Thread(
            target=handle_client, args=(client_sock, addr), daemon=True
        ).start()


if __name__ == "__main__":
    main()
