from common import *
from diffusers import AutoencoderKLFlux2
from rocm_diffusion_kernels import GroupNormSiLU
from rocm_diffusion_kernels.decoder import fused_decoder


@torch.inference_mode()
def test():
    torch.manual_seed(234)
    vae = (
        AutoencoderKLFlux2.from_pretrained(
            os.environ["SNAP"], subfolder="vae", local_files_only=True, torch_dtype=bf
        )
        .eval()
        .cuda()
    )
    z = rand(1, 32, 128, 128)
    op = GroupNormSiLU(verify=True)

    def run():
        return vae.decode(z, return_dict=False)[0]

    ref = run()
    with fused_decoder(vae, op):
        assert same(run(), ref)
    print("exact", op.calls, op.fallbacks)
    op.verify = False

    def new():
        with fused_decoder(vae, op):
            return run()

    data = timed({"base": run, "gn": new}, 4, 1)
    print("decoder", rank(data))
    save(data)
    assert same(new(), ref)


if __name__ == "__main__":
    test()
