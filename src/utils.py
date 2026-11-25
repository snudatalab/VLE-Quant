import csv
import os
import random
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
from tqdm import tqdm
from PIL import Image

from data import build_dataset
from data.utils import build_data_loader
from data.imagenet import ImageNet

DEFAULT_DATASETS = [
    "oxford_pets",
    "eurosat",
    "ucf101",
    "caltech101",
    "dtd",
    "fgvc",
    "food101",
    "oxford_flowers",
    "stanford_cars",
    "imagenet",
]

# Model Zoo: (model_id, input_size, model_type)
MODEL_ZOO = {
    # CLIP models
    'clip_base_32': ('openai/clip-vit-base-patch32', 224, 'clip'),
    'clip_base_16': ('openai/clip-vit-base-patch16', 224, 'clip'),
    'clip_large_14': ('openai/clip-vit-large-patch14', 224, 'clip'),
    # OpenCLIP models
    'openclip_base': ('laion/CLIP-ViT-B-32-laion2B-s34B-b79K', 224, 'clip'),
    'openclip_large': ('laion/CLIP-ViT-L-14-laion2B-s32B-b82K', 224, 'clip'),
    # SigLIP models
    'siglip_base': ('google/siglip-base-patch16-256', 256, 'siglip'),
    'siglip_large': ('google/siglip-large-patch16-256', 256, 'siglip'),
}


def cls_acc(output, target, topk=1):
    pred = output.topk(topk, 1, True, True)[1].t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))
    acc = float(correct[: topk].reshape(-1).float().sum(0, keepdim=True).cpu().numpy())
    acc = 100 * acc / target.shape[0]
    return acc


def clip_classifier(classnames, template, model, processor, device, model_type='clip'):
    with torch.no_grad():
        clip_weights = []

        for classname in classnames:
            classname = classname.replace('_', ' ')
            texts = [t.format(classname) for t in template]
            if model_type == 'siglip':
                inputs = processor(text=texts, return_tensors="pt", padding="max_length", truncation=True)
            else:
                inputs = processor(text=texts, return_tensors="pt", padding=True, truncation=True)
            inputs = {k: v.to(device) for k, v in inputs.items() if isinstance(v, torch.Tensor)}
            
            class_embeddings = model.get_text_features(**inputs)
            
            class_embeddings /= class_embeddings.norm(dim=-1, keepdim=True)
            class_embedding = class_embeddings.mean(dim=0)
            class_embedding /= class_embedding.norm()
            clip_weights.append(class_embedding)

        clip_weights = torch.stack(clip_weights, dim=1).to(device)
    return clip_weights


def build_cache_model(cfg, clip_model, train_loader_cache):

    if cfg['load_cache'] == False:    
        cache_keys = []
        cache_values = []

        with torch.no_grad():
            for augment_idx in range(cfg['augment_epoch']):
                train_features = []

                print('Augment Epoch: {:} / {:}'.format(augment_idx, cfg['augment_epoch']))
                for i, (images, target) in enumerate(tqdm(train_loader_cache)):
                    images = images.cuda()
                    image_features = clip_model.encode_image(images)
                    train_features.append(image_features)
                    if augment_idx == 0:
                        target = target.cuda()
                        cache_values.append(target)
                cache_keys.append(torch.cat(train_features, dim=0).unsqueeze(0))
            
        cache_keys = torch.cat(cache_keys, dim=0).mean(dim=0)
        cache_keys /= cache_keys.norm(dim=-1, keepdim=True)
        cache_keys = cache_keys.permute(1, 0)
        cache_values = F.one_hot(torch.cat(cache_values, dim=0)).half()

        torch.save(cache_keys, cfg['cache_dir'] + '/keys_' + str(cfg['shots']) + "shots.pt")
        torch.save(cache_values, cfg['cache_dir'] + '/values_' + str(cfg['shots']) + "shots.pt")

    else:
        cache_keys = torch.load(cfg['cache_dir'] + '/keys_' + str(cfg['shots']) + "shots.pt")
        cache_values = torch.load(cfg['cache_dir'] + '/values_' + str(cfg['shots']) + "shots.pt")

    return cache_keys, cache_values


def pre_load_features(model, loader, device, model_type='clip'):
    features, labels = [], []

    with torch.no_grad():
        for i, (images, target) in enumerate(tqdm(loader)):
            images, target = images.to(device), target.to(device)
            
            image_features = model.get_image_features(pixel_values=images)
            
            image_features /= image_features.norm(dim=-1, keepdim=True)
            features.append(image_features)
            labels.append(target)

    features, labels = torch.cat(features), torch.cat(labels)
    
    return features, labels


def search_hp(cfg, cache_keys, cache_values, features, labels, clip_weights, adapter=None):

    if cfg['search_hp'] == True:
    
        beta_list = [i * (cfg['search_scale'][0] - 0.1) / cfg['search_step'][0] + 0.1 for i in range(cfg['search_step'][0])]
        alpha_list = [i * (cfg['search_scale'][1] - 0.1) / cfg['search_step'][1] + 0.1 for i in range(cfg['search_step'][1])]

        best_acc = 0
        best_beta, best_alpha = 0, 0

        for beta in beta_list:
            for alpha in alpha_list:
                if adapter:
                    affinity = adapter(features)
                else:
                    affinity = features @ cache_keys

                cache_logits = ((-1) * (beta - beta * affinity)).exp() @ cache_values
                clip_logits = 100. * features @ clip_weights
                tip_logits = clip_logits + cache_logits * alpha
                acc = cls_acc(tip_logits, labels)
            
                if acc > best_acc:
                    print("New best setting, beta: {:.2f}, alpha: {:.2f}; accuracy: {:.2f}".format(beta, alpha, acc))
                    best_acc = acc
                    best_beta = beta
                    best_alpha = alpha

        print("\nAfter searching, the best accuarcy: {:.2f}.\n".format(best_acc))

    return best_beta, best_alpha

def seed_everything(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def build_model(model_id, model_type, device, use_fast=False):
    if model_type == 'siglip':
        from transformers import SiglipModel, SiglipProcessor
        model = SiglipModel.from_pretrained(model_id)
        processor = SiglipProcessor.from_pretrained(model_id, use_fast=use_fast)
    else:  # clip
        from transformers import CLIPModel, CLIPProcessor
        model = CLIPModel.from_pretrained(model_id)
        processor = CLIPProcessor.from_pretrained(model_id, use_fast=use_fast)
    
    model.eval()
    model.to(device)
    return model, processor


def get_preprocess(model_type, input_size=224):
    if model_type == 'clip':
        mean = (0.48145466, 0.4578275, 0.40821073)
        std = (0.26862954, 0.26130258, 0.27577711)
    else:  # siglip
        mean = (0.5, 0.5, 0.5)
        std = (0.5, 0.5, 0.5)
    
    return transforms.Compose([
        transforms.Resize((input_size, input_size), interpolation=Image.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])


def get_calibration_data(args, preprocess, device, input_size=224, model=None, model_type=None):
    calib_dataset = args.calib_dataset
    
    if args.calib_seed is not None:
        torch.manual_seed(args.calib_seed)
        random.seed(args.calib_seed)
        np.random.seed(args.calib_seed)
    
    if calib_dataset == 'imagenet':
        dataset = ImageNet(args.root_path, args.calib_datasize, preprocess, input_size=input_size)
        calib_loader = torch.utils.data.DataLoader(
            dataset.train, 
            batch_size=args.calib_datasize,  
            num_workers=args.num_workers, 
            shuffle=True
        )
    
    elif calib_dataset == 'vle_calib':
        from data.vle_calib import get_mixed_vle_calib_data
        train_data = get_mixed_vle_calib_data(
            args.root_path,
            n_samples=args.calib_datasize,
            preprocess=preprocess,
            input_size=input_size,
            model=model,
            model_type=model_type,
            device=device,
            seed=args.calib_seed,
            include_imagenet=True
        )
        
        calib_loader = build_data_loader(
            data_source=train_data,
            batch_size=args.calib_datasize,
            input_size=input_size,
            tfm=preprocess,
            is_train=False,
            shuffle=False
        )
    else:
        dataset = build_dataset(calib_dataset, args.root_path, shots=-1) 
        train_data = dataset.train_x
        
        if len(train_data) > args.calib_datasize:
            train_data = random.sample(train_data, args.calib_datasize)
        
        calib_loader = build_data_loader(
            data_source=train_data,
            batch_size=args.calib_datasize, 
            input_size=input_size,
            tfm=preprocess,
            is_train=False,
            shuffle=False
        )
    
    calib_classnames = []
    calib_datasets = []
    for data, target in calib_loader:
        calib_data = data.to(device)
        
        if calib_dataset == 'imagenet':
            from data.imagenet import imagenet_classes
            calib_classnames = [imagenet_classes[t.item()] for t in target]
            calib_datasets = ['imagenet'] * len(target)
        else:
            batch_size = calib_data.shape[0]
            if hasattr(train_data, '__iter__') and len(train_data) >= batch_size:
                if hasattr(train_data[0], 'classname'):
                    calib_classnames = [d.classname.replace('_', ' ') for d in train_data[:batch_size]]
                if hasattr(train_data[0], 'dataset_name'):
                    calib_datasets = [d.dataset_name for d in train_data[:batch_size]]
        break
    
    seed_everything(args.seed)
    
    return calib_data, calib_classnames, calib_datasets


def save_results_to_csv(model_type, backbone, w_bits, a_bits, calib_dataset, seed, accs, avg_acc, 
                        csv_path='results.csv', quant_method=None, timings=None, vle_quant_params=None, 
                        vle_final_losses=None, calib_batchsize=None, calib_datasize=None):
    """Append experiment results to CSV file."""
    if w_bits >= 16 and a_bits >= 16:
        quant_str = 'FP32'
    else:
        quant_str = f'W{w_bits}A{a_bits}'
    
    model_name = f"{model_type.upper()}/{backbone}"
    
    expected_datasets = ['oxford_pets', 'eurosat', 'ucf101', 'caltech101', 'dtd', 
                         'fgvc', 'food101', 'oxford_flowers', 'stanford_cars', 'imagenet']
    
    row = {
        'model': model_name,
        'quant': quant_str,
        'quant_method': quant_method if quant_method else '-',
        'calib_data': calib_dataset.capitalize() if calib_dataset != '-' else '-',
        'seed': str(seed) if seed is not None else '-'
    }
    
    for ds in expected_datasets:
        row[ds] = f"{accs.get(ds, 0.0):.2f}" if ds in accs else ''
    
    row['Average'] = f"{avg_acc:.2f}"
    
    timing_fields = ['t_preprocess', 't_calib_data', 't_quant', 't_vle_quant', 't_eval', 't_total']
    if timings:
        row['t_preprocess'] = f"{timings.get('preprocess', 0):.2f}"
        row['t_calib_data'] = f"{timings.get('calib_data', 0):.2f}"
        row['t_quant'] = f"{timings.get('quant', 0):.2f}"
        row['t_vle_quant'] = f"{timings.get('vle_quant', 0):.2f}"
        row['t_eval'] = f"{timings.get('eval', 0):.2f}"
        row['t_total'] = f"{sum(timings.values()):.2f}"
    else:
        for tf in timing_fields:
            row[tf] = '-'
    
    vle_fields = ['vle_epochs', 'vle_lr', 'vle_wd', 'vle_alpha', 'vle_beta', 'vle_temperature', 'vle_gamma']
    if vle_quant_params:
        row['vle_epochs'] = str(vle_quant_params.get('epochs', 'N/A'))
        row['vle_lr'] = str(vle_quant_params.get('lr', 'N/A'))
        row['vle_wd'] = str(vle_quant_params.get('wd', 'N/A'))
        row['vle_alpha'] = str(vle_quant_params.get('alpha', 'N/A'))
        row['vle_beta'] = str(vle_quant_params.get('beta', 'N/A'))
        row['vle_temperature'] = str(vle_quant_params.get('temperature', 'N/A'))
        row['vle_gamma'] = str(vle_quant_params.get('gamma', 'N/A'))
    else:
        for vf in vle_fields:
            row[vf] = 'N/A'
    
    loss_fields = ['alpha_loss_align', 'beta_loss_kd', 'gamma_loss_reg']
    if vle_final_losses:
        row['alpha_loss_align'] = f"{vle_final_losses.get('alpha_loss_align', 0):.4f}"
        row['beta_loss_kd'] = f"{vle_final_losses.get('beta_loss_kd', 0):.4f}"
        row['gamma_loss_reg'] = f"{vle_final_losses.get('gamma_loss_reg', 0):.4f}"
    else:
        for lf in loss_fields:
            row[lf] = 'N/A'
    
    calib_fields = ['calib_datasize', 'calib_batchsize']
    row['calib_datasize'] = str(calib_datasize) if calib_datasize is not None else 'N/A'
    row['calib_batchsize'] = str(calib_batchsize) if calib_batchsize is not None else 'N/A'
    
    file_exists = os.path.exists(csv_path)
    
    fieldnames = ['model', 'quant', 'quant_method', 'calib_data', 'seed'] + expected_datasets + ['Average'] + timing_fields + vle_fields + loss_fields + calib_fields
    
    with open(csv_path, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)
    
    print(f"\n[INFO] Results saved to {csv_path}")

