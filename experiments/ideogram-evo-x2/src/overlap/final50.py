from actual import *
from rotation import fusion
from rocm_diffusion_kernels import GroupNormSiLU
from rocm_diffusion_kernels.decoder import fused_decoder
from contextlib import nullcontext
import paced


@torch.inference_mode()
def run():
    dest.mkdir()
    import widened

    widened.configure()
    pipe, obj = setup()
    if "pace" in sys.argv:
        paced.enable(obj)
    op = GroupNormSiLU(verify=True) if "gn" in sys.argv else None
    ctx = fused_decoder(pipe.vae, op) if op else nullcontext()
    with ctx:
        qualify(pipe, obj)
        if op:
            print("NORMALIZATION CHECKS", op.calls, op.fallbacks)
            assert op.calls > 0
            op.verify = False
        measure(obj)
        if op:
            print("TOTAL NORMALIZATION CALLS", op.calls, op.fallbacks)


if __name__ == "__main__":
    run()
