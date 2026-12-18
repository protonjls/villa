"""Local, run-only patch: atlas_surface model.normalize_ct runs vc_reader's Normalize on CPU and moves the result back.
The job's vc_reader is built without VC_READER_ENABLE_CUDA, and Normalize on a CUDA tensor raises
'CUDA transform is unavailable' (wsm-lines-v3-a). normalize_ct's docstring states CPU and CUDA give identical results."""
import sys
p = sys.argv[1]
s = open(p).read()
a_old = "    with torch.no_grad():\n        x_in = x.detach()\n"
a_new = "    with torch.no_grad():\n        dev = x.device\n        x_in = x.detach().cpu()\n"
b_old = "        return out.float() if out.dtype != torch.float32 else out\n"
b_new = "        out = out.float() if out.dtype != torch.float32 else out\n        return out.to(dev)\n"
assert s.count(a_old) == 1 and s.count(b_old) == 1, "normalize_ct text changed; patch not applied"
s = s.replace(a_old, a_new).replace(b_old, b_new)
open(p, "w").write(s)
print("patched normalize_ct to CPU:", p)
