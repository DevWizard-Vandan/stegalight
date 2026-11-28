"""Protect a Windows desktop with the StegaLight optical watermark."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
import logging
import math
import os
from pathlib import Path
from queue import Empty, SimpleQueue
import sys
import threading
import time
import webbrowser

import numpy as np
from PIL import Image, ImageDraw

from desktop_agent.agent import CHECKPOINT, TileClient, load_agent_config
from desktop_agent.compositor import PROFILES as PROFILE_NAMES, compose_overlay, premultiplied_tile, tile_to_monitor
from desktop_agent.watchdog import background_reporter, supervise, worker_command
from desktop_agent.win32_overlay import (
    DesktopUnavailableError, OverlayController, enable_dpi_awareness, pump_messages, sample_screen_luminance_grid,
    self_test,
)

LOG = logging.getLogger("StegaLight")
STRENGTHS = ((.7, "0.7× (Ultra-Stealth)"), (.75, "0.75× (Dark-App Stealth)"), (1., "1.0× (Default)"),
             (1.5, "1.5× (Office Glare)"), (2.5, "2.5× (Calibration)"))
SCALES = ((2., "2× Broadcast (512 px)"), (1., "1× Fine-Crop (256 px)"))
PROFILES = (("adaptive", "Adaptive"), ("standard", "Standard"), ("stealth", "Stealth (Blue-Dominant)"),
            ("dark_stealth", "Dark Stealth"))


class AgentArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        # Explorer starts the one-file executable with its own hidden console.
        # Keep CLI, redirected output, and supervised workers non-interactive.
        if (sys.platform == "win32" and getattr(sys, "frozen", False) and sys.stderr.isatty()
                and not {"--cli-only", "--managed", "--watchdog", "--worker"}.intersection(sys.argv[1:])):
            import ctypes
            from ctypes import wintypes

            processes = (wintypes.DWORD * 3)()
            count = ctypes.windll.kernel32.GetConsoleProcessList(processes, len(processes))
            if 0 < count <= 2:
                ctypes.windll.user32.MessageBoxW(None, message, "StegaLight Desktop startup", 0x10)
        super().error(message)


@dataclass(frozen=True)
class Settings:
    strength: float
    tile_scale: float
    profile: str
    temporal: bool
    enabled: bool = True


class DesktopAgent:
    def __init__(self, client: TileClient, settings: Settings, *, primary_only: bool, cli_only: bool,
                 managed: bool = False) -> None:
        self.client = client
        self.settings = settings
        self.cli_only = cli_only
        self.managed = managed
        self.overlay = OverlayController(primary_only=primary_only)
        self.commands = SimpleQueue()
        self.updates = SimpleQueue()
        self.stop = threading.Event()
        self.heartbeat_ready = threading.Event()
        self.heartbeat_state = None
        self.tile = client.cached_tile()
        self.registered = False
        self.tray = None
        self.tray_thread = None

    def status(self) -> str:
        settings = self.settings
        if not settings.enabled:
            state = "Paused"
        elif self.tile is None:
            state = "Waiting for tile"
            if self.client.tile_error:
                state += f" ({self.client.tile_error})"
        elif not self.overlay.windows:
            state = "Waiting for monitor"
        elif self.tile.source == "cached":
            state = "Active (cached)"
        elif self.tile.source == "local":
            state = "Active (local)"
        else:
            state = "Active" if self.registered else "Active (registration pending)"
        scale = "2× Broadcast" if settings.tile_scale == 2 else "1× Fine-Crop"
        if self.managed:
            return f"Protected by Corporate Policy · {state}"
        return f"{state} · #{self.client.user_id} · {self.client.machine_name} · {scale} · {settings.strength}×"

    def _fetch_loop(self) -> None:
        while not self.stop.is_set():
            start_minute = int(time.time() // 60)
            tile = self.client.get_tile()
            self.updates.put((tile, self.client.registered))
            now = time.time()
            minute = int(now // 60)
            remaining = 60 - now % 60
            current = tile is not None and tile.source == "server" and self.client.registered
            if current and minute != start_minute and tile.minute != minute % 65536:
                delay = .25
            else:
                delay = remaining if current else min(10, remaining)
            self.stop.wait(delay)

    def _heartbeat_loop(self) -> None:
        while not self.stop.is_set():
            self.heartbeat_ready.wait(60)
            self.heartbeat_ready.clear()
            sample = self.heartbeat_state
            if sample is not None and not self.stop.is_set():
                settings, count, status = sample
                self.client.send_heartbeat(strength=settings.strength, tile_scale=settings.tile_scale,
                                           profile=settings.profile, monitor_count=count, status=status)

    def _publish_heartbeat_state(self) -> None:
        count = len(self.overlay.windows)
        active = self.settings.enabled and self.settings.strength > 0 and self.tile is not None and count > 0
        sample = self.settings, count, "active" if active else "paused"
        if sample != self.heartbeat_state:
            self.heartbeat_state = sample
            self.heartbeat_ready.set()

    def _tray_menu(self, menu, item):
        status = item(lambda _item: self.status(), None, enabled=False)
        if self.managed:
            return menu(status)

        def choices(field, values):
            def option(value, label):
                def select(_icon, _item):
                    self.commands.put((field, value))

                def checked(_item):
                    return getattr(self.settings, field) == value

                return item(label, select, checked=checked, radio=True)
            return menu(*(option(value, label) for value, label in values))

        return menu(
            status,
            item(lambda _item: "Pause Protection" if self.settings.enabled else "Protection On",
                 lambda _icon, _item: self.commands.put(("enabled", not self.settings.enabled))),
            item("Optical Strength", choices("strength", STRENGTHS)),
            item("Tile Scale", choices("tile_scale", SCALES)),
            item("Profile", choices("profile", PROFILES)),
            item("60 Hz Temporal Polarity",
                 lambda _icon, _item: self.commands.put(("temporal", not self.settings.temporal)),
                 checked=lambda _item: self.settings.temporal),
            menu.SEPARATOR,
            item("Open Forensic Portal", lambda _icon, _item: webbrowser.open(self.client.portal_url)),
            item("Quit", lambda _icon, _item: self.stop.set()),
        )

    def _start_tray(self) -> None:
        if self.cli_only:
            return
        try:
            import pystray

            image = Image.new("RGBA", (64, 64))
            draw = ImageDraw.Draw(image)
            draw.rounded_rectangle((2, 2, 61, 61), radius=13, fill="#10272a")
            draw.rounded_rectangle((10, 13, 53, 43), radius=5, outline="#78ffce", width=3)
            draw.line([(14, 29), (23, 29), (28, 21), (35, 36), (41, 29), (50, 29)], fill="#78ffce", width=3)
            draw.line((24, 50, 40, 50), fill="#78ffce", width=3)
            tray_menu = self._tray_menu(pystray.Menu, pystray.MenuItem)
            icon = pystray.Icon("StegaLight", image, "StegaLight Desktop", tray_menu)

            def setup(ready_icon):
                if self.stop.is_set():
                    ready_icon.stop()
                    return
                try:
                    ready_icon.visible = True
                except (OSError, RuntimeError, ValueError) as exc:
                    LOG.warning("Tray unavailable. Press Ctrl+C to quit. %s", exc)
                    ready_icon.stop()
                else:
                    self.tray = ready_icon
                    if self.stop.is_set():
                        ready_icon.stop()

            def run_tray():
                try:
                    icon.run(setup)
                except (OSError, RuntimeError, NotImplementedError) as exc:
                    LOG.warning("Tray unavailable. Press Ctrl+C to quit. %s", exc)
                finally:
                    self.tray = None

            self.tray_thread = threading.Thread(target=run_tray, name="StegaLight tray", daemon=True)
            self.tray_thread.start()
        except (ImportError, OSError, RuntimeError, NotImplementedError) as exc:
            LOG.warning("Tray unavailable. Press Ctrl+C to quit. %s", exc)

    def _apply_changes(self) -> bool:
        dirty = False
        try:
            while True:
                field, value = self.commands.get_nowait()
                if not self.managed:
                    self.settings = replace(self.settings, **{field: value})
                    dirty = True
        except Empty:
            pass
        try:
            while True:
                tile, self.registered = self.updates.get_nowait()
                if tile is not None:
                    dirty |= self.tile is None or tile.residual is not self.tile.residual
                    self.tile = tile
        except Empty:
            return dirty

    def run(self) -> None:
        enable_dpi_awareness()
        self.tile = self.client.cached_tile()
        buffers = {}
        luminance = {}
        sampler = ThreadPoolExecutor(max_workers=1, thread_name_prefix="StegaLight luminance")
        pending_sample = None
        sample_layout = None
        polarity = 0
        next_watchdog = next_frame = next_sample = 0.0
        previous_status = None
        desktop_unavailable = False
        try:
            self._start_tray()
            threading.Thread(target=self._fetch_loop, name="StegaLight tile fetch", daemon=True).start()
            threading.Thread(target=self._heartbeat_loop, name="StegaLight heartbeat", daemon=True).start()
            while not self.stop.is_set() and pump_messages():
                dirty = self._apply_changes()
                now = time.monotonic()
                try:
                    if now >= next_watchdog:
                        dirty |= self.overlay.refresh_monitors()
                        next_watchdog = now + 2
                        for window in self.overlay.windows.values():
                            window.reaffirm_topmost()
                    settings = self.settings
                    active = settings.enabled and self.tile is not None and self.overlay.windows
                    if pending_sample is not None and pending_sample.done():
                        samples = pending_sample.result()
                        pending_sample = None
                    else:
                        samples = None
                    if active and settings.profile == "adaptive" and settings.strength > 0:
                        if samples is not None and sample_layout == tuple(self.overlay.windows):
                            if samples.keys() != luminance.keys() or any(
                                (grid is None) != (luminance[monitor] is None)
                                or (grid is not None and luminance[monitor] is not None and
                                    np.max(np.abs(grid - luminance[monitor])) >= .025)
                                for monitor, grid in samples.items()
                            ):
                                luminance = samples
                                dirty = True
                        if now >= next_sample and pending_sample is None:
                            next_sample = now + 2
                            sample_layout = tuple(self.overlay.windows)
                            pending_sample = sampler.submit(_sample_monitors, sample_layout)
                    else:
                        luminance.clear()
                        sample_layout = None
                    if dirty or (desktop_unavailable and self.overlay.windows):
                        buffers.clear()
                        if active:
                            residual = self.tile.residual
                            options = {"strength": settings.strength, "tile_scale": settings.tile_scale,
                                       "profile": settings.profile}
                            adaptive = settings.profile == "adaptive"
                            if not adaptive:
                                positive = premultiplied_tile(residual, **options)
                                negative = premultiplied_tile(-residual, **options) if settings.temporal else None
                            for monitor, window in self.overlay.windows.items():
                                size = (monitor.width, monitor.height)
                                if adaptive:
                                    grid = luminance.get(monitor)
                                    pixels = compose_overlay(residual, *size, **options, luminance_grid=grid)
                                    if settings.temporal:
                                        buffers[monitor] = (pixels, compose_overlay(-residual, *size, **options,
                                                                                   luminance_grid=grid))
                                else:
                                    pixels = tile_to_monitor(positive, *size)
                                    if negative is not None:
                                        buffers[monitor] = (pixels, tile_to_monitor(negative, *size))
                                window.update(pixels)
                            polarity, next_frame = 0, time.monotonic() + 1 / 60
                            del pixels
                            if desktop_unavailable:
                                LOG.info("Desktop overlay restored")
                                desktop_unavailable = False
                        else:
                            for window in self.overlay.windows.values():
                                window.hide()
                    elif buffers and now >= next_frame:
                        ticks = math.floor((now - next_frame) * 60) + 1
                        if ticks % 2:
                            polarity ^= 1
                            for monitor, pair in buffers.items():
                                self.overlay.windows[monitor].update(pair[polarity])
                        next_frame += ticks / 60
                except DesktopUnavailableError as exc:
                    self.overlay.close()
                    buffers.clear()
                    luminance.clear()
                    sample_layout = None
                    if not desktop_unavailable:
                        LOG.warning("Desktop surface temporarily unavailable; waiting to restore overlay: %s", exc)
                    desktop_unavailable = True
                    next_watchdog = now + 2
                status = self.status()
                self._publish_heartbeat_state()
                status_changed = status != previous_status
                if status_changed:
                    previous_status = status
                    LOG.info("%s", status)
                tray = self.tray
                if tray is not None and (status_changed or (dirty and not self.managed)):
                    try:
                        tray.update_menu()
                    except (OSError, RuntimeError) as exc:
                        LOG.warning("Tray unavailable. Press Ctrl+C to quit. %s", exc)
                        tray.stop()
                wait_for = .5 if desktop_unavailable else (max(0, min(.025, next_frame - time.monotonic())) if buffers else .025)
                self.stop.wait(wait_for)
        finally:
            self.stop.set()
            self.heartbeat_ready.set()
            sampler.shutdown(wait=False, cancel_futures=True)
            self.overlay.close()
            tray = self.tray
            if tray is not None:
                tray.stop()
            if self.tray_thread is not None:
                self.tray_thread.join(timeout=1)


def _sample_monitors(monitors):
    return {monitor: sample_screen_luminance_grid(monitor) for monitor in monitors}


def parse_agent_args(argv: list[str] | None = None, *, config_dir: Path | None = None):
    parser = AgentArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Path to a StegaLight JSON configuration file")
    parser.add_argument("--server", default="http://127.0.0.1:8000")
    parser.add_argument("--registry-token", default=os.getenv("STEGALIGHT_REGISTRY_TOKEN"))
    parser.add_argument("--tile-token", default=os.getenv("STEGALIGHT_SEAT_TOKEN"))
    parser.add_argument("--user-id", type=int)
    parser.add_argument("--machine")
    parser.add_argument("--display-name")
    parser.add_argument("--strength", type=float, default=1.0)
    parser.add_argument("--tile-scale", type=float, choices=(1., 2.), default=1.)
    parser.add_argument("--profile", choices=PROFILE_NAMES, default="adaptive")
    parser.add_argument("--primary-only", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--temporal", action="store_true", help="Alternate polarity at a best-effort 60 Hz")
    parser.add_argument("--cli-only", action="store_true")
    parser.add_argument("--offline-local", action="store_true", help="Generate on CPU on outage (requires PyTorch)")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--managed", action="store_true")
    parser.add_argument("--watchdog", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    config_args = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    config_args.add_argument("--config", type=Path)
    config_args.add_argument("--self-test", action="store_true")
    config, unknown = config_args.parse_known_args(argv)
    raw_argv = sys.argv[1:] if argv is None else argv
    cli_managed = "--managed" in raw_argv
    if config_dir is None:
        entry = sys.executable if getattr(sys, "frozen", False) else __file__
        config_dir = Path(entry).resolve().parent
    default_path = config_dir / "stegalight_agent.json"
    path = default_path if cli_managed else (config.config or default_path)
    if (path.is_file() or (not cli_managed and config.config is not None)) and not config.self_test and "-h" not in unknown and "--help" not in unknown:
        try:
            parser.set_defaults(**load_agent_config(path))
        except (OSError, ValueError) as exc:
            parser.error(f"Could not load {path}: {exc}")
    args = parser.parse_args(argv)
    if args.tile_scale not in (1., 2.) or args.profile not in PROFILE_NAMES:
        parser.error("Tile scale must be 1 or 2 and profile must be adaptive, standard, stealth, or dark-stealth")
    args.profile = args.profile.replace("-", "_")
    if not math.isfinite(args.strength) or not 0 <= args.strength <= 10:
        parser.error("--strength must be between 0 and 10")
    if args.managed and args.strength < 0.5:
        args.strength = 0.5
    return parser, args


def main() -> int:
    parser, args = parse_agent_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(errors="backslashreplace")
    if sys.platform != "win32":
        parser.error("The desktop agent requires Windows")
    if args.self_test:
        try:
            displays = self_test()
        except (OSError, RuntimeError) as exc:
            LOG.error("Overlay self-test failed: %s", exc)
            return 1
        for display in displays:
            LOG.info("Layered overlay passed on %s×%s at (%s, %s)", display.width, display.height,
                     display.left, display.top)
        return 0
    if args.user_id is None:
        parser.error("No user ID is configured. Set user_id and server_url in stegalight_agent.json next to "
                     "the executable, or launch from PowerShell with --user-id.")
    if args.offline_local and getattr(sys, "frozen", False):
        parser.error("The standalone agent uses the cached server tile when offline")
    if args.offline_local and args.tile_token:
        parser.error("Tenant seats use the cached authenticated tile when offline")
    try:
        client = TileClient(args.server, args.user_id, machine_name=args.machine, display_name=args.display_name,
                            cache_path=args.cache, offline_local=args.offline_local, checkpoint=args.checkpoint,
                            registry_token=args.registry_token, tile_token=args.tile_token)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        if args.watchdog and not args.worker:
            return supervise(worker_command(str(Path(__file__).resolve()), sys.argv[1:]),
                             background_reporter(client.send_tamper), restart_clean_exit=args.managed)
        DesktopAgent(client, Settings(args.strength, args.tile_scale, args.profile, args.temporal),
                     primary_only=args.primary_only, cli_only=args.cli_only, managed=args.managed).run()
    except KeyboardInterrupt:
        pass
    except OSError as exc:
        LOG.error("Could not run desktop protection: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
