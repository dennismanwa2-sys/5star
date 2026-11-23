"""A small local web page that draws the map. Only reachable from this laptop."""
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from . import training
from .world import GROUND_NAMES, PLANT_NAMES, SEASONS

PAGE = os.path.join(os.path.dirname(__file__), "viewer.html")


class Viewer:
    def __init__(self, world, port=8765):
        self.world = world
        self.port = port
        self.lock = threading.Lock()

    def start(self):
        viewer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, body, ctype="application/json"):
                data = body.encode("utf-8") if isinstance(body, str) else body
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                url = urlparse(self.path)
                with viewer.lock:
                    if url.path == "/":
                        with open(PAGE, "rb") as f:
                            return self._send(f.read(), "text/html; charset=utf-8")
                    if url.path == "/ground":
                        return self._send(json.dumps(viewer.ground()))
                    if url.path == "/state":
                        return self._send(json.dumps(viewer.state()))
                    if url.path == "/bot":
                        q = parse_qs(url.query)
                        return self._send(json.dumps(viewer.bot(int(q["id"][0]))))
                self.send_response(404)
                self.end_headers()

        server = ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()

    def ground(self):
        w = self.world
        return {"w": w.w, "h": w.h, "names": GROUND_NAMES, "ground": w.ground,
                "height": [round(v, 3) for v in w.height]}

    def state(self):
        w = self.world
        plants = [[i, p, round(w.growth[i], 2), w.fruit[i]]
                  for i, p in enumerate(w.plant) if p]
        return {
            "tick": w.tick, "year": w.year, "season": SEASONS[w.season],
            "day": w.day % 30 + 1, "hour": round(w.hour, 2), "light": w.light(),
            "weather": w.weather, "plant_names": PLANT_NAMES, "plants": plants,
            "air": round(w.air_temperature(), 1), "fog": training.fog(w),
            "fires": list(w.fires), "items": [i for i, v in w.items.items() if v],
            "snow": {i: round(v, 2) for i, v in getattr(w, "snow", {}).items()},
            "ice": {i: round(v, 2) for i, v in getattr(w, "ice", {}).items()},
            "animals": [[a.x, a.y, a.kind] for a in getattr(w, "animals", []) if a.alive],
            "bots": [{"id": b.id, "name": b.name, "x": b.x, "y": b.y,
                      "alive": b.alive, "main": b.is_main, "life": b.life,
                      "brain": b.brain_kind} for b in w.bots],
        }

    def bot(self, bot_id):
        w = self.world
        b = next((b for b in w.bots if b.id == bot_id), None)
        if b is None:
            return {}
        return {
            "name": b.name, "alive": b.alive, "age_days": b.age // 96,
            "cause_of_death": b.cause_of_death, "traits": b.traits,
            "needs": {"hunger": b.hunger, "thirst": b.thirst, "warmth": b.warmth,
                      "energy": b.energy, "health": b.health},
            "sick": b.sick > 0, "brain": b.brain_kind,
            "hands": [h["kind"] if h else None for h in b.hands],
            "skills": list(b.skill_library),
            "life": b.life, "lives": b.lives[-20:], "fear": round(b.fear, 2),
            "story": [e for e in w.history if e["who"] == bot_id][-200:],
            "book": b.brain.model.beliefs(15) if getattr(b.brain, "model", None) else [],
            "physics": b.brain.model.skill_report() if getattr(b.brain, "model", None) else {},
            "words": b.brain.words.summary(b.brain.steps, 15) if hasattr(b.brain, "words") else [],
            "reading": b.brain.reading_summary() if hasattr(b.brain, "reading_summary") else {},
        }
