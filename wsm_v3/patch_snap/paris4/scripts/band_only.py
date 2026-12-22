"""infer_volume of villa's winding_models/atlas_surface, stopped once stage 1 has written the band: stage 2 and 3 only build the
phase field (not used here) and stage 2 ran out of 128 GB on the PHercParis4 box (job p4-band-a). usage: as infer_volume"""
import sys
import vesuvius.neural_tracing.winding_models.atlas_surface.infer_volume as m
class BandDone(Exception): pass
def stop(*a, **k): raise BandDone
assert callable(m.run_stage2_phase_sync)
m.run_stage2_phase_sync = stop
try: m.main(sys.argv[1:])
except BandDone: print('[band only] stage 1 complete, phase stages skipped', flush=True)
else: raise SystemExit('stage 2 was never reached')
