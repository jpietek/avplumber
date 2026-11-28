"""On, off, fades and opacity of named scene items: ``mixer.item``.

An item's state belongs to the scene item, ``<scene>/<item>``, not to the compositor that happens
to draw the scene: the two scene slots swap Program and Preview on every take, and AUX cells,
multiviews and flattened scenes draw the same scenes. So this module is the one writer: it keeps
the state and sends every compositor of the mixer the same command, and each keeps the whole map
(``layer_fades``, src/mixer/primitives/layer_fades.hpp) whether or not it draws that scene now.
The downstream keyer is not among them: a key's own on/off is the keyer's.
"""
from __future__ import annotations

import json
import threading
from typing import Any, Dict, List

from .config import ConfigError, fade_curve, key_fade_seconds


class ItemStates:
    def __init__(self, avp, mixer, cfg):
        self.avp, self.mixer, self.cfg = avp, mixer, cfg
        # What the show describes, per key: the state of an item nothing has commanded yet.
        self.described = {f"{scene.id}/{item.id}": item for scene in cfg.scenes for item in scene.items if item.id}
        self.state: Dict[str, Dict[str, Any]] = {}   # commanded: {"on": bool, "opacity": float}
        self.lock = threading.Lock()

    def _on(self, key: str) -> bool:
        return self.state.get(key, {}).get("on", self.described[key].on)

    def _send(self, command: Dict[str, Any]) -> List[str]:
        """*command* to every compositor; the names of those that took it."""
        took = []
        for node in self.mixer.compositors:
            try:
                self.avp.executeCommandsFromString(f"node.object.set {node} layer_fades {json.dumps(command)}")
                took.append(node)
            except Exception:   # a bus not built yet, or stopped: resync() brings it up to date
                pass
        return took

    def set(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """{"scene", "item", "on"?, "opacity"?, "fade_seconds"?, "curve"?} or {"scene", "item",
        "reset": true}. `on` fades the item in or out over `fade_seconds` (the show's key fade
        unless given; 0 cuts); `opacity` (0..1) applies at once, a slider sends steps; `reset`
        returns the item to what the show describes. {"resync": true} sends every compositor the
        whole state again, without fades, for one that started after a command."""
        if request.get("resync"):
            with self.lock:
                nodes: List[str] = []
                for key, state in self.state.items():
                    nodes = self._send({"key": key, "seconds": 0, **state})
                return {"resync": True, "keys": len(self.state), "nodes": len(nodes)}
        key = f"{request.get('scene')}/{request.get('item')}"
        if key not in self.described:
            raise ConfigError(f"mixer.item: scene '{request.get('scene')}' has no item with id '{request.get('item')}'")
        with self.lock:
            if request.get("reset"):
                self.state.pop(key, None)
                nodes = self._send({"key": key, "reset": True})
                return self._row(key, nodes)
            command: Dict[str, Any] = {"key": key}
            if "on" in request:
                if not isinstance(request["on"], bool):
                    raise ConfigError("mixer.item: on must be a boolean")
                seconds = key_fade_seconds(request.get("fade_seconds", self.cfg.dsk_fade_seconds), "mixer.item fade_seconds")
                curve = fade_curve(request.get("curve", self.cfg.dsk_fade_curve), "mixer.item curve")
                # Only a change is sent: a compositor's first command for a key fades from the
                # other state, so one that repeats the state would fade in what is already there.
                if request["on"] != self._on(key):
                    command.update(on=request["on"], seconds=seconds, curve=curve)
            if "opacity" in request:
                opacity = request["opacity"]
                if isinstance(opacity, bool) or not isinstance(opacity, (int, float)) or not 0 <= opacity <= 1:
                    raise ConfigError("mixer.item: opacity must be within 0..1")
                command["opacity"] = float(opacity)
            if len(command) == 1 and "on" not in request:
                raise ConfigError("mixer.item needs on, opacity or reset")
            nodes = self._send(command) if len(command) > 1 else list(self.mixer.compositors)
            self.state.setdefault(key, {}).update({k: command[k] for k in ("on", "opacity") if k in command})
            return self._row(key, nodes)

    def _row(self, key: str, nodes: List[str]) -> Dict[str, Any]:
        scene, item = key.split("/", 1)
        described = self.described[key]
        state = self.state.get(key, {})
        row = {"scene": scene, "item": item, "key": key, "on": self._on(key),
               "opacity": described.opacity * state.get("opacity", 1.0), "nodes": len(nodes)}
        for node in nodes[:1]:   # any compositor: they hold the same map
            try:
                level = next((r.get("level") for r in self.avp.node(node).getObject("layer_fades") if r["key"] == key), None)
            except Exception:
                level = None
            row["level"] = level if level is not None else (1.0 if row["on"] else 0.0)
        return row

    def rows(self, scene_id: str) -> List[Dict[str, Any]]:
        """The named items of a scene as mixer.flat_status lists them."""
        with self.lock:
            return [{"id": key.split("/", 1)[1], "source": item.source, **{k: v for k, v in self._row(key, self.mixer.compositors[:1]).items()
                                                                          if k in ("on", "opacity", "level")}}
                    for key, item in self.described.items() if key.split("/", 1)[0] == scene_id]
