import os
import random
import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from PIL import Image
from tqdm import tqdm

from .oxford_pets import OxfordPets
from .eurosat import EuroSAT
from .ucf101 import UCF101
from .caltech101 import Caltech101
from .dtd import DescribableTextures
from .fgvc import FGVCAircraft
from .food101 import Food101
from .oxford_flowers import OxfordFlowers
from .stanford_cars import StanfordCars
from .utils import Datum, build_data_loader


DATASET_CLASSES = {
    "oxford_pets": OxfordPets,
    "eurosat": EuroSAT,
    "ucf101": UCF101,
    "caltech101": Caltech101,
    "dtd": DescribableTextures,
    "fgvc": FGVCAircraft,
    "food101": Food101,
    "oxford_flowers": OxfordFlowers,
    "stanford_cars": StanfordCars,
}

MAX_SAMPLES_PER_DATASET = 5000

def fast_dpp_map(embeddings, k, eps=1e-6, block_size=4096):
    import time

    N = embeddings.shape[0]
    if k >= N:
        return list(range(N))

    embeddings = F.normalize(embeddings, p=2, dim=1)

    selected = []
    remaining = torch.ones(N, device=embeddings.device, dtype=torch.bool)

    diag = torch.full((N,), 1.0 + eps, device=embeddings.device, dtype=embeddings.dtype)
    proj_sq = torch.zeros(N, device=embeddings.device, dtype=embeddings.dtype)

    L_chol = None

    start_time = time.time()
    print(f"  DPP-MAP(log-det): start (N={N}, k={k})")

    for t in tqdm(range(k), desc="DPP-MAP selection", leave=False):
        gain = diag - proj_sq
        gain = torch.clamp(gain, min=1e-12)
        gain = torch.log(gain)
        gain = gain.masked_fill(~remaining, float('-inf'))

        best_idx = int(torch.argmax(gain).item())
        if not remaining[best_idx].item():
            break

        selected.append(best_idx)
        remaining[best_idx] = False

        if t == k - 1:
            break

        if t == 0:
            L_chol = torch.sqrt(diag[best_idx]).unsqueeze(0).unsqueeze(0)
        else:
            s = torch.tensor(selected[:-1], device=embeddings.device, dtype=torch.long)
            v = embeddings[s] @ embeddings[best_idx]
            y = torch.linalg.solve_triangular(L_chol, v.unsqueeze(1), upper=False).squeeze(1)
            delta = torch.sqrt(torch.clamp(diag[best_idx] - (y @ y), min=1e-12))
            new_L = torch.zeros((t + 1, t + 1), device=embeddings.device, dtype=embeddings.dtype)
            new_L[:t, :t] = L_chol
            new_L[t, :t] = y
            new_L[t, t] = delta
            L_chol = new_L

        u = embeddings[best_idx]
        s = torch.tensor(selected[:-1], device=embeddings.device, dtype=torch.long)
        if len(s) == 0:
            denom = torch.sqrt(diag[best_idx])
            for st in range(0, N, block_size):
                ed = min(st + block_size, N)
                sims = embeddings[st:ed] @ u
                c = sims / denom
                proj_sq[st:ed] += c * c
        else:
            denom = L_chol[-1, -1]
            y = L_chol[-1, :-1]
            for st in range(0, N, block_size):
                ed = min(st + block_size, N)
                sims_sel = embeddings[st:ed] @ embeddings[s].t()
                sims_u = embeddings[st:ed] @ u
                c = (sims_u - sims_sel @ y) / denom
                proj_sq[st:ed] += c * c

        proj_sq = torch.minimum(proj_sq, diag - 1e-12)

    elapsed = time.time() - start_time
    print(f"  DPP-MAP(log-det): done in {elapsed:.2f}s, selected={len(selected)}")

    return selected


class MixedVLECalibDataset:
    def __init__(self, root_path, model=None, model_type='clip', device='cuda', include_imagenet=True):
        self.root_path = root_path
        self.model = model
        self.model_type = model_type
        self.device = device
        self.all_data = []
        
        print("Loading datasets for mix_vle_calib (DPP-based selection)...")
        
        for name, dataset_cls in DATASET_CLASSES.items():
            try:
                dataset = dataset_cls(root_path, num_shots=-1)
                if dataset.train_x is not None:
                    data = dataset.train_x
                    if len(data) > MAX_SAMPLES_PER_DATASET:
                        data = random.sample(data, MAX_SAMPLES_PER_DATASET)
                    for d in data:
                        d._dataset_name = name
                    self.all_data.extend(data)
                    print(f"  {name}: {len(data)} samples")
            except Exception as e:
                print(f"  {name}: Failed to load ({e})")
        
        if include_imagenet:
            try:
                imagenet_dir = os.path.join(root_path, 'imagenet', 'images')
                preprocess = transforms.Compose([
                    transforms.Resize((224, 224), interpolation=Image.BICUBIC),
                    transforms.ToTensor(),
                ])
                imagenet_train = torchvision.datasets.ImageNet(imagenet_dir, split='train', transform=preprocess)
                
                from data.imagenet import imagenet_classes
                
                num_to_sample = min(MAX_SAMPLES_PER_DATASET, len(imagenet_train.imgs))
                sampled_indices = random.sample(range(len(imagenet_train.imgs)), num_to_sample)
                
                imagenet_data = []
                for idx in sampled_indices:
                    img_path, label = imagenet_train.imgs[idx]
                    classname = imagenet_classes[label] if label < len(imagenet_classes) else str(label)
                    datum = Datum(impath=img_path, label=label, classname=classname, dataset_name='imagenet')
                    imagenet_data.append(datum)
                
                self.all_data.extend(imagenet_data)
                print(f"  imagenet: {len(imagenet_data)} samples")
            except Exception as e:
                print(f"  imagenet: Failed to load ({e})")
        
        print(f"Total candidate samples: {len(self.all_data)}")
    
    def _get_embeddings(self, data, preprocess, input_size):
        loader = build_data_loader(
            data_source=data,
            batch_size=64,
            input_size=input_size,
            tfm=preprocess,
            is_train=False,
            shuffle=False
        )
        
        all_embeddings = []
        with torch.no_grad():
            for images, _ in tqdm(loader, desc="Extracting embeddings", leave=False):
                images = images.to(self.device)
                
                if self.model_type == 'clip':
                    emb = self.model.get_image_features(images)
                elif self.model_type == 'siglip':
                    outputs = self.model.vision_model(images)
                    emb = outputs.pooler_output
                
                all_embeddings.append(emb.cpu())
        
        return torch.cat(all_embeddings, dim=0)
    
    def select_diverse(self, n_samples, preprocess, input_size, seed=None):
        if seed is not None:
            random.seed(seed)
            torch.manual_seed(seed)
        
        if len(self.all_data) <= n_samples:
            return self.all_data
        
        if self.model is None:
            print("Warning: No model provided, falling back to random selection")
            return random.sample(self.all_data, n_samples)
        
        print(f"Computing embeddings for {len(self.all_data)} candidates...")
        embeddings = self._get_embeddings(self.all_data, preprocess, input_size)
        embeddings = embeddings.to(self.device)
        
        print(f"Running DPP-based selection for {n_samples} samples...")
        selected_indices = fast_dpp_map(embeddings, n_samples)
        
        return [self.all_data[i] for i in selected_indices]


def get_mixed_vle_calib_data(root_path, n_samples, preprocess, input_size, 
                              model=None, model_type='clip', device='cuda',
                              seed=None, include_imagenet=True):
    dataset = MixedVLECalibDataset(
        root_path, 
        model=model, 
        model_type=model_type, 
        device=device,
        include_imagenet=include_imagenet
    )
    return dataset.select_diverse(n_samples, preprocess, input_size, seed=seed)
