import os
from pathlib import Path
import torch
from PIL import Image
import numpy as np
from torchvision import transforms
from torchvision.utils import save_image
from tqdm import tqdm
from skimage.metrics import structural_similarity as ssim
import torch.nn.functional as F
import glob
import matplotlib.pyplot as plt
import matplotlib.cm as cm


from models import UNET_models


def to_rgb(tensor):
    """Convert a [1, H, W] tensor to [3, H, W] by repeating channels."""
    if tensor.shape[0] == 1:
        return tensor.repeat(3, 1, 1)
    return tensor

    
def tensor_to_heatmap(tensor, cmap_name='jet'):
    """Convert a [1, H, W] tensor to a 3-channel heatmap tensor [3, H, W]."""
    if tensor.dim() == 3:
        tensor = tensor.squeeze(0)
    array = tensor.detach().cpu().numpy()
    colormap = plt.colormaps.get_cmap(cmap_name)  # <-- preferred for matplotlib 3.7+
    heatmap = colormap(array)[:, :, :3]  # Drop alpha
    heatmap_tensor = torch.from_numpy(heatmap).permute(2, 0, 1).float()  # [3, H, W]
    return heatmap_tensor




device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.cuda.empty_cache()

output_dir = './evaluation_output'
os.makedirs(output_dir, exist_ok=True)

model_size = 'UNet_L'
model_class = UNET_models[model_size]
model = model_class(latent_size=32)

image_size = 128
batch_size = 1

model_path = 'Results_UNet_L_UNet_L/003-UNet_L/checkpoints/best_mse.pt'
checkpoint_path = 'Results_UNet_L_UNet_L/003-UNet_L/checkpoints/best_mse.pt'
checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
model.load_state_dict(checkpoint['model'])
model = model.to(device)
model.eval()

print("Model loaded successfully and ready for inference!")


transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((image_size, image_size)),
    transforms.ToTensor()
])


root_dir = '/home/maia-user/GLASS/GLASS-main/datasets/chest-x-ray/'
image_dir = os.path.join(root_dir, 'test_anomaly/images')
gt_mask_dir = os.path.join(root_dir, 'test_anomaly/anomaly')
lung_mask_dir = os.path.join(root_dir, 'test_anomaly/lung_masks')

# Load images 
image_paths = sorted(glob.glob(os.path.join(image_dir, "*.png")))

# Create lung mask dictionary: stem -> path
lung_mask_dict = {
    Path(p).stem.replace("_mask", ""): p
    for p in glob.glob(os.path.join(lung_mask_dir, "*_mask.png"))
}

# Create anomaly mask dictionary: stem -> path
anomaly_mask_dict = {
    Path(p).stem.replace("a_mask", ""): p
    for p in glob.glob(os.path.join(gt_mask_dir, "*a_mask.png"))
}

print("Checking masks...")
print("Image files found:", len(image_paths))
print("Lung masks found:", len(lung_mask_dict))
print("Anomaly masks found:", len(anomaly_mask_dict))


# Filter only images that have both lung and anomaly masks
valid_image_paths = []
for p in image_paths:
    stem = Path(p).stem
    if stem in lung_mask_dict and stem in anomaly_mask_dict:
        valid_image_paths.append((p, anomaly_mask_dict[stem], lung_mask_dict[stem]))

print(f"Found {len(valid_image_paths)} valid image-mask-ground truth combinations")

if not valid_image_paths:
    print("No valid image-mask-ground truth combinations found!")
    exit()

mse_scores = []
ssim_scores = []

model.eval()

with torch.no_grad():
    for image_path, anomaly_path, lung_path in tqdm(valid_image_paths):
        filename = Path(image_path).stem 
        image = Image.open(image_path).convert('L')
        image_tensor = transform(image).unsqueeze(0).to(device)

        lung_mask = Image.open(lung_path).convert('L')
        lung_mask_tensor = transform(lung_mask).unsqueeze(0).to(device)
        lung_mask_tensor = (lung_mask_tensor > 0.5).float()

        masked_image_tensor = image_tensor * lung_mask_tensor
        
        if masked_image_tensor.shape[1] == 1:
            masked_image_tensor = masked_image_tensor.repeat(1, 4, 1, 1)

        t = torch.tensor([0], device=device)
        pred_mask = model(masked_image_tensor, t)
        
        if isinstance(pred_mask, tuple):
            pred_mask = pred_mask[0]
        
        pred_mask = pred_mask.squeeze(0).mean(dim=0)  # [H, W]
        pred_mask = torch.sigmoid(pred_mask).cpu()
        pred_mask_bin = (pred_mask > 0.5).float()
        
        gt_mask = transform(Image.open(anomaly_path).convert('L')).squeeze()
        gt_mask = gt_mask.to(dtype=torch.float32)
 
        assert pred_mask_bin.shape == gt_mask.shape, f"Shape mismatch: pred {pred_mask_bin.shape}, gt {gt_mask.shape}"
        
        mse_val = F.mse_loss(pred_mask_bin, gt_mask).item()

        pred_np = pred_mask_bin.numpy()
        gt_np = gt_mask.numpy()
        
        ssim_val = ssim(pred_np, gt_np, data_range=1.0)
        
        mse_scores.append(mse_val)
        ssim_scores.append(ssim_val)
        
        image_vis = image_tensor[0, 0, :, :].unsqueeze(0).cpu() 


        resize = transforms.Resize((256, 256))
        
        image_vis = resize(to_rgb(image_tensor[0, :, :, :].cpu()))
        gt_vis    = resize(to_rgb(gt_mask.unsqueeze(0).cpu()))
        lung_vis  = resize(to_rgb(lung_mask_tensor[0, 0, :, :].unsqueeze(0).cpu()))
        
        pred_vis_norm = (pred_mask - pred_mask.min()) / (pred_mask.max() - pred_mask.min() + 1e-8)
        
        threshold = 0.2
        pred_vis_thresh = torch.where(pred_vis_norm >= threshold, pred_vis_norm, torch.tensor(0.0))
        pred_vis_heatmap = tensor_to_heatmap(pred_vis_thresh, cmap_name='jet')

        pred_vis_heatmap = resize(pred_vis_heatmap)

        comparison = torch.cat([
            image_vis,
            gt_vis,
            pred_vis_heatmap
        ], dim=-1)


        assert comparison.dim() == 3, f"Expected 3D tensor, got {comparison.shape}"
        
        save_path = Path(output_dir) / f"{filename}_comparison.png"
        save_image(comparison, save_path)


avg_mse = np.mean(mse_scores)
avg_ssim = np.mean(ssim_scores)

print(f"\nEvaluation complete on {len(valid_image_paths)} samples.")
print(f"Average MSE:   {avg_mse:.4f}")
print(f"Average SSIM: {avg_ssim:.4f}")
