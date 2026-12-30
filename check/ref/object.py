"""Writes the numbers for the parts "sight", "patches", "sculpt" and "cast" of Check, with the reference code of TripoSplat.

python object.py <checkout of github.com/VAST-AI-Research/TripoSplat> <folder with its weights> <flux-2-vae.safetensors> <picture> [folder for the numbers]
Needs PyTorch, torchvision, safetensors, Pillow and tqdm, and an NVIDIA GPU with 24 GB.
"""
import pathlib
import sys
import time

import numpy as np
import torch

code, weights, vae, picture = map(pathlib.Path, sys.argv[1:5])
sys.path.insert(0, str(code))
import triposplat as t  # noqa: E402
from model import OctreeProbabilityFixedlenDecoder  # noqa: E402

to = pathlib.Path(sys.argv[5]) if len(sys.argv) > 5 else pathlib.Path(__file__).parent / "num/object"
to.mkdir(parents=True, exist_ok=True)


def save(name, x):
    x.detach().float().cpu().numpy().astype("<f4").tofile(to / f"{name}.bin")


def timed(name, f):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    began = time.time()
    y = f()
    torch.cuda.synchronize()
    print(f"{name}: {time.time() - began:.2f} s, at most {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
    return y


with torch.no_grad():
    # the places of the rows, which are not in the file of the weights
    points = torch.quasirandom.SobolEngine(3, scramble=True, seed=123).draw(8192)
    save("places", points)

    cuda = dict(device="cuda", dtype=torch.float16)
    # a picture that is cut out already needs no network for that
    alone = t.Image.open(picture).mode == "RGBA"
    cut = None if alone else t.load_rmbg(str(weights / "background_removal/birefnet.safetensors"), **cuda)
    prepared = timed("cut out", lambda: t.preprocess_image(str(picture), cut))
    prepared.save(to / "prepared.png")
    del cut
    dino = t.load_dinov3(str(weights / "clip_vision/dino_v3_vit_h.safetensors"), "cuda", torch.bfloat16)
    encoder = t.load_vae_encoder(str(vae), "cuda", torch.bfloat16)
    timed("seen", lambda: t.encode_image(prepared, dino, encoder))
    seen = timed("seen again", lambda: t.encode_image(prepared, dino, encoder))
    pixels = torch.from_numpy(np.array(prepared)).permute(2, 0, 1)[None].cuda().float() / 255
    likeliest = encoder.float().encode(pixels * 2 - 1, deterministic=True)
    exact = torch.nn.functional.layer_norm(dino.float()((pixels - torch.tensor([.485, .456, .406], device="cuda").view(1, 3, 1, 1)) / torch.tensor([.229, .224, .225], device="cuda").view(1, 3, 1, 1)), (1280,))
    save("sight", exact)
    save("patches", likeliest)
    print("16 bits against 32, sight:", torch.nn.functional.cosine_similarity(seen["feature1"].flatten(), exact.flatten(), 0).item())
    del dino, encoder
    given = {"feature1": exact, "feature2": torch.cat([torch.zeros(1, 5, 128, device="cuda"), likeliest], 1)}

    flow = t.load_flow_model(str(weights / "diffusion_models/triposplat_fp16.safetensors"), **cuda)
    generator = torch.Generator("cuda").manual_seed(42)
    noise = {"latent": torch.randn(1, 8192, 16, device="cuda", generator=generator), "camera": torch.randn(1, 1, 5, device="cuda", generator=generator)}
    save("noise", torch.cat([noise["latent"].flatten(), noise["camera"].flatten()]))
    sampler = t.FlowEulerCfgSampler()
    way = sampler._cfg_prediction(flow, {k: v.clone() for k, v in noise.items()}, 1.0, given, {k: torch.zeros_like(v) for k, v in given.items()}, 3.0)
    save("look", torch.cat([way["latent"].flatten(), way["camera"].flatten()]))
    for steps in (20, 10):
        out = timed(f"{steps} steps", lambda: sampler.sample(flow, {k: v.clone() for k, v in noise.items()}, given, {k: torch.zeros_like(v) for k, v in given.items()}, steps=steps, shift=3.0, guidance_scale=3.0))
        save(f"idea{steps}", torch.cat([out["latent"].flatten(), out["camera"].flatten()]))
        if steps == 20:
            idea = out["latent"]
    del flow

    caster = t.load_decoder(str(weights / "vae/triposplat_vae_decoder_fp16.safetensors"), **cuda)
    torch.manual_seed(1)
    timed("cast", lambda: caster.decode(idea, 262144))
    thing = timed("cast again", lambda: caster.decode(idea, 262144))
    thing.save_splat(str(to / "thing.splat")) if hasattr(thing, "save_splat") else None
    caster.float()
    middles = (torch.rand(1, 8192, 3, device="cuda") * 64).floor().add(.5) / 64
    save("middles", middles)
    save("cut", caster.octree(middles, torch.tensor([128], device="cuda"), idea.float())["logits"])
    found = OctreeProbabilityFixedlenDecoder.sample(caster.octree, idea.float(), num_points=8192, level=8)["points"]
    save("points", found)
    save("around", caster.gs(x={"points": found}, cond=idea.float())["features"])
