"""
Evaluate FID on val split with generated samples.
"""
import argparse
import os
import os.path as osp

import numpy as np
import torch as th
import matplotlib.pyplot as plt
from torchvision.utils import make_grid, save_image

from dataset import create_loader
from model import select_model
from model.set_diffusion import dist_util, logger
from model.set_diffusion.script_util import (
    model_and_diffusion_defaults,
    add_dict_to_argparser,
)
from model.set_diffusion.train_util import get_inception_model, get_activations, calculate_fid
from utils.util import set_seed
from utils.path import set_folder

DIR = set_folder()


def conditional_sampling_fixed(args, model, loader, steps, num_samples=100, mode="val"):
    """Fixed version of conditional_sampling that handles film mode correctly."""
    logger.log("sampling starting...")
    all_images = []
    all_conditioning_images = []
    all_images_tensor = []  # For FID calculation
    all_cond_tensor = []    # For FID calculation

    bs = args.batch_size_eval

    while len(all_images) * bs < num_samples:
        with th.no_grad():
            try:
                batch = next(loader)
            except StopIteration:
                loader = iter(loader)
                batch = next(loader)

            x_set = batch[:, :-1].to(args.device)
            ns = x_set.shape[1]

            if args.model == "ddpm":
                c = None
            else:
                out = model.sample_conditional(x_set, ns)
                c = out["c"]
                # For film mode, c is (batch, hidden_dim)
                # Need to expand to (batch*ns, hidden_dim)
                if args.mode_conditioning in ["film", "bias"]:
                    # c has shape (batch, hidden_dim)
                    c = c.unsqueeze(1)  # (batch, 1, hidden_dim)
                    c = th.repeat_interleave(c, ns, dim=1)  # (batch, ns, hidden_dim)
                    c = c.view(-1, c.size(-1))  # (batch*ns, hidden_dim) - 2D for film
                else:
                    # For lag mode, keep 3D
                    c = c.unsqueeze(1)
                    c = th.repeat_interleave(c, ns, dim=1)
                    c = c.view(-1, c.size(-2), c.size(-1))

            sample_fn = (
                model.diffusion.p_sample_loop
                if not args.use_ddim
                else model.diffusion.ddim_sample_loop
            )

            sample = sample_fn(
                model.generative_model,
                (bs * ns, args.in_channels, args.image_size, args.image_size),
                c=c,
                clip_denoised=args.clip_denoised,
                model_kwargs={},
            )

        # Keep tensor version for FID (normalize to [0, 1])
        sample_for_fid = ((sample + 1) / 2).clamp(0, 1)
        all_images_tensor.append(sample_for_fid.cpu())

        # Keep conditioning tensor for FID
        x_set_flat = x_set.view(-1, args.in_channels, args.image_size, args.image_size)
        x_set_for_fid = ((x_set_flat + 1) / 2).clamp(0, 1)
        all_cond_tensor.append(x_set_for_fid.cpu())

        sample = ((sample + 1) * 127.5).clamp(0, 255).to(th.uint8)
        sample = sample.permute(0, 2, 3, 1).contiguous()
        all_images.extend([sample.cpu().numpy()])

        # normalize x_set
        x_set = x_set.view(-1, args.in_channels, args.image_size, args.image_size)
        x_set = ((x_set + 1) * 127.5).clamp(0, 255).to(th.uint8)
        x_set = x_set.permute(0, 2, 3, 1).contiguous()
        all_conditioning_images.extend([x_set.cpu().numpy()])

        logger.log(f"created {len(all_images) * bs} samples")

    arr = np.concatenate(all_images, axis=0)[:num_samples]
    arr_cond = np.concatenate(all_conditioning_images, axis=0)[:num_samples]
    output_dir = logger.get_dir()

    # Calculate FID
    try:
        logger.log("Calculating FID...")
        inception_model = get_inception_model(args.device)

        gen_images = th.cat(all_images_tensor, dim=0)[:num_samples]
        real_images = th.cat(all_cond_tensor, dim=0)[:num_samples]

        gen_acts = get_activations(gen_images, inception_model, device=args.device)
        real_acts = get_activations(real_images, inception_model, device=args.device)

        fid_value = calculate_fid(real_acts, gen_acts)
        logger.log(f"\n=== FID ({mode}, {num_samples} samples): {fid_value:.4f} ===\n")
    except Exception as e:
        logger.log(f"FID calculation failed: {e}")
        import traceback
        traceback.print_exc()
        fid_value = -1

    # Save visualization - comparison grid showing conditioning and generated
    try:
        n_vis = min(8, len(arr) // ns)  # number of sets to visualize
        fig, axes = plt.subplots(n_vis, ns * 2 + 1, figsize=(20, n_vis * 2))
        for i in range(n_vis):
            # Conditioning images
            for j in range(ns):
                idx = i * ns + j
                img = arr_cond[idx]
                axes[i, j].imshow(img)
                axes[i, j].axis('off')
                if i == 0:
                    axes[i, j].set_title(f'Cond {j+1}', fontsize=8)
            # Separator
            axes[i, ns].axis('off')
            if i == 0:
                axes[i, ns].set_title('|', fontsize=8)
            # Generated images
            for j in range(ns):
                idx = i * ns + j
                img = arr[idx]
                axes[i, ns + 1 + j].imshow(img)
                axes[i, ns + 1 + j].axis('off')
                if i == 0:
                    axes[i, ns + 1 + j].set_title(f'Gen {j+1}', fontsize=8)
        plt.tight_layout()
        comparison_path = osp.join(output_dir, f"comparison_cond_vs_gen_{mode}.png")
        plt.savefig(comparison_path, dpi=150, bbox_inches='tight')
        plt.close()
        logger.log(f"Saved comparison to: {comparison_path}")
    except Exception as e:
        logger.log(f"Visualization failed: {e}")

    # Save generated samples grid
    n_display = min(64, len(gen_images))
    grid = make_grid(gen_images[:n_display], nrow=8, padding=2, normalize=False)
    grid_path = osp.join(output_dir, f"generated_samples_{mode}.png")
    save_image(grid, grid_path)
    logger.log(f"Saved sample grid to: {grid_path}")

    return fid_value


def main():
    args = create_argparser().parse_args()
    print("\n=== FID Evaluation ===")
    print(f"Model path: {args.model_path}")
    print(f"Num samples: {args.num_samples}")
    print(f"Split: val")
    print()

    logger.configure(dir=DIR, mode="fid-evaluation", args=args, tag="")

    logger.log("Creating model and diffusion...")
    model = select_model(args)(args)

    # Load checkpoint
    model_path = osp.join(DIR, args.model_path)
    logger.log(f"Loading checkpoint from {model_path}")
    model.load_state_dict(
        dist_util.load_state_dict(model_path, map_location="cpu")
    )
    model.to(args.device)
    model.eval()

    logger.log("Creating val data loader...")
    val_loader = create_loader(args, split="val", shuffle=True)

    logger.log(f"Generating {args.num_samples} samples and computing FID...")

    fid_value = conditional_sampling_fixed(args, model, val_loader, steps=90000,
                                           num_samples=args.num_samples, mode="val")

    logger.log("Evaluation complete!")
    print(f"\nFID: {fid_value:.4f}")
    print(f"Results saved to: {logger.get_dir()}")


def create_argparser():
    defaults = dict(
        model_path="",
        clip_denoised=True,
        num_samples=1024,
        batch_size=16,
        batch_size_eval=16,
        use_ddim=False,
        model='vfsddpm',
        dataset='cifar100',
        pool='mean',
        image_size=32,
        sample_size=5,
        patch_size=8,
        hdim=256,
        in_channels=3,
        encoder_mode='vit',
        context_channels=256,
        num_classes=1,
        mode_context="deterministic",
        mode_conditioning='film',
        augment=False,
        device="cuda",
        data_dir="/workspace/few-shot-diffusion-models/data",
    )
    defaults.update(model_and_diffusion_defaults())
    parser = argparse.ArgumentParser()
    add_dict_to_argparser(parser, defaults)
    return parser


if __name__ == "__main__":
    set_seed(0)
    main()
