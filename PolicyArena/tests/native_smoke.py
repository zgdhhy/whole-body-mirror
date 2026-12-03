"""Opens a MuJoCo window for a few seconds and injects keys (needs a display; not collected by pytest)."""
import threading
import time

from policy_arena.arena import Arena
from policy_arena.ui import native as N

ar = Arena()
for name in ("x2_gencoord_12k", "x2_gencoord_13k"):
    ar.add_policy(f"assets/agibot-x2-ultra/policies/{name}/{name}.onnx")
ar.add_motions("assets/agibot-x2-ultra/motions/test")
ui = N.NativeUI(ar)
def inject():
    for t, k in [(2.0, N.KEY_RIGHT), (3.0, N.KEY_P), (4.0, N.KEY_O), (5.0, N.KEY_EQUAL), (5.5, N.KEY_V), (6.0, N.KEY_PAGE_DOWN)]:
        time.sleep(max(0.0, t - (time.perf_counter() - t0))); ui.keys.append(k)
t0 = time.perf_counter()
threading.Thread(target=inject, daemon=True).start()
ui.run(duration=8.0)
print("clip", ar.clip_name, "layout", ar.cfg.layout, "speed", ui.clock.speed, "plots", ui.show_plots, f"fps {ui.meter.fps:.0f} realtime {ui.meter.realtime:.2f}",
      [(a.name, a.error, round(a.metrics.mean_reward, 3)) for a in ar.agents])
