"""Launch the TrainingChestBot web server with copy-safe terminal controls."""

from __future__ import annotations

import argparse
import os
import signal
import sys
import threading
import time
import uvicorn


class CopySafeServer(uvicorn.Server):
    """Uvicorn server subclass that keeps custom signal handlers when copy-safe mode is active."""

    def __init__(self, config: uvicorn.Config, custom_signals: bool = False) -> None:
        super().__init__(config)
        self._custom_signals = custom_signals

    def install_signal_handlers(self) -> None:
        if not self._custom_signals:
            super().install_signal_handlers()


def _start_stop_watcher(server: uvicorn.Server) -> None:
    """Allow clean shutdown via 'q' + Enter (or Ctrl+X / Ctrl+Q on Windows, Ctrl+D on Unix)."""

    def _request_stop(reason: str) -> None:
        print(f"\n[TrainingChestBot] Stopping server ({reason})...", flush=True)
        server.should_exit = True

    def _watch_windows() -> None:
        import msvcrt  # type: ignore[import-not-found]

        buf: list[str] = []
        while not server.should_exit:
            if msvcrt.kbhit():
                ch = msvcrt.getwch()
                if ch in ("\x11", "\x18"):  # Ctrl+Q or Ctrl+X
                    _request_stop("shortcut key")
                    return
                if ch in ("\r", "\n"):
                    cmd = "".join(buf).strip().lower()
                    buf.clear()
                    if cmd in ("q", "quit", "exit"):
                        _request_stop(f"'{cmd}'")
                        return
                elif ch == "\x08":  # Backspace
                    if buf:
                        buf.pop()
                elif ch.isprintable():
                    buf.append(ch)
            time.sleep(0.05)

    def _watch_posix() -> None:
        while not server.should_exit:
            try:
                line = sys.stdin.readline()
            except Exception:
                return
            if line == "":
                _request_stop("EOF / Ctrl+D")
                return
            cmd = line.strip().lower()
            if cmd in ("q", "quit", "exit"):
                _request_stop(f"'{cmd}'")
                return

    target = _watch_windows if os.name == "nt" else _watch_posix
    threading.Thread(target=target, daemon=True, name="stop-watcher").start()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TrainingChestBot web studio.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument(
        "--allow-ctrl-c",
        action="store_true",
        help="Use default Ctrl+C shutdown instead of copy-safe mode.",
    )
    args = parser.parse_args()

    copy_safe = sys.stdin.isatty() and not args.allow_ctrl_c
    config = uvicorn.Config("chess_bot.server:app", host=args.host, port=args.port, reload=False)
    server = CopySafeServer(config, custom_signals=copy_safe)

    if copy_safe:
        last_notice = [0.0]

        def _ignore_sigint(_sig: int, _frame: object) -> None:
            now = time.monotonic()
            if now - last_notice[0] > 3.0:
                last_notice[0] = now
                stop_hint = (
                    "press Ctrl+X / Ctrl+Q or type 'q' + Enter"
                    if os.name == "nt"
                    else "type 'q' + Enter or press Ctrl+D"
                )
                print(
                    f"\n[TrainingChestBot] Ctrl+C is disabled so you can copy safely. "
                    f"To stop the server, {stop_hint}.",
                    flush=True,
                )

        def _graceful_exit(_sig: int, _frame: object) -> None:
            server.should_exit = True

        signal.signal(signal.SIGINT, _ignore_sigint)
        if hasattr(signal, "SIGTERM"):
            signal.signal(signal.SIGTERM, _graceful_exit)
        if hasattr(signal, "SIGBREAK"):
            signal.signal(signal.SIGBREAK, _graceful_exit)

        stop_hint = (
            "press Ctrl+X / Ctrl+Q or type 'q' + Enter"
            if os.name == "nt"
            else "type 'q' + Enter or press Ctrl+D"
        )
        print(
            f"[TrainingChestBot] Starting at http://{args.host}:{args.port}\n"
            f"[TrainingChestBot] Copy-safe terminal enabled (Ctrl+C will NOT kill the server). "
            f"To stop: {stop_hint}.",
            flush=True,
        )
        _start_stop_watcher(server)

    server.run()


if __name__ == "__main__":
    main()
