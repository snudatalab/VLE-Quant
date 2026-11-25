import torch

from data import build_dataset
from data.utils import build_data_loader
from data.imagenet import ImageNet
from utils import clip_classifier, pre_load_features, cls_acc

def eval(model, processor, preprocess, datasets, root_path, device, model_type='clip'):
    accs = {}
    
    for cur_dataset_name in datasets:
        print(f"Preparing dataset: {cur_dataset_name}.")
        if cur_dataset_name == "imagenet":
            dataset = ImageNet(root_path, 16, preprocess)
            test_loader = torch.utils.data.DataLoader(dataset.test, batch_size=64, num_workers=8, shuffle=False)
        else:
            dataset = build_dataset(cur_dataset_name, root_path, 16)
            test_loader = build_data_loader(data_source=dataset.test, batch_size=64, is_train=False, tfm=preprocess, shuffle=False)

        clip_weights = clip_classifier(dataset.classnames, dataset.template, model, processor, device, model_type)
        test_features, test_labels = pre_load_features(model, test_loader, device, model_type)

        clip_logits = 100. * test_features @ clip_weights
        acc = cls_acc(clip_logits, test_labels)
        print(f"\n**** {cur_dataset_name} accuracy: {acc:.2f} ****\n")
        accs[cur_dataset_name] = acc
    
    return accs

